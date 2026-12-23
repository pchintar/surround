"""Visibility-aware conflict quarantine. No branch overwrites an observed anchor."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter
from scipy.spatial import cKDTree
from .geometry import backproject, project


@dataclass
class View:
    depth: np.ndarray  # z-depth, metres; invalid = nan
    rgb: np.ndarray
    k: np.ndarray
    pose: np.ndarray
    frame: int       # faces of the same panorama share one frame ID

    def __post_init__(self):
        d = self.depth
        valid = np.isfinite(d) & (d > 0)
        lo = minimum_filter(np.where(valid, d, np.inf), size=3)
        hi = maximum_filter(np.where(valid, d, -np.inf), size=3)
        # Avoid voting at depth boundaries or beside missing pixels.
        complete = minimum_filter(valid.astype(np.uint8), size=3).astype(bool)
        self.reliable = valid & complete & ((hi-lo) <= .05 + .04*np.where(valid,d,0))

    def points(self, stride):
        y,x = np.indices(self.depth.shape)
        keep = (y % stride == 0) & (x % stride == 0) & self.reliable
        return backproject(x[keep], y[keep], self.depth[keep], self.k, self.pose).astype(np.float32), self.rgb[keep]


def votes(points, rgb, views, *, source_frame=None, abs_tol=.05, rel_tol=.03, color_tol=45):
    """One vote per distinct frame; occluded or unobserved points are neutral.
    Front-of-surface evidence contradicts a point; a surface behind a visible
    nearer surface is NOT a contradiction. Color disagreement is only tested
    at matched depth. All tolerances are hypotheses, not calibrated guarantees.
    """
    n = len(points)
    support = np.zeros(n, np.int32)
    conflict = np.zeros(n, np.int32)
    for frame in sorted({v.frame for v in views}):
        s = np.zeros(n, bool)
        c = np.zeros(n, bool)
        for view in (v for v in views if v.frame == frame):
            uv,z = project(points,view.k,view.pose)
            h,w = view.depth.shape
            valid = (z>0) & np.isfinite(uv).all(1) & (uv[:,0]>=1) & (uv[:,0]<w-2) & (uv[:,1]>=1) & (uv[:,1]<h-2)
            if source_frame is not None:
                valid &= source_frame != frame
            ids = np.flatnonzero(valid)
            x,y = np.rint(uv[ids]).astype(int).T
            good = view.reliable[y,x]
            ids,x,y = ids[good],x[good],y[good]
            depth = view.depth[y,x]
            delta = z[ids]-depth
            tol = abs_tol + rel_tol*depth
            same = np.abs(delta) <= tol
            color = np.abs(rgb[ids].astype(np.float32)-view.rgb[y,x]).mean(1)
            s[ids] |= same & (color<=color_tol)
            c[ids] |= (delta < -tol) | (same & (color>color_tol))
        # Multiple faces cannot provide independent evidence. Ambiguous votes abstain.
        support += s & ~c
        conflict += c & ~s
    return support, conflict


def candidates(views, stride=3, min_support=1, **kwargs):
    pts, cols, ids = [], [], []
    for v in views:
        p,c = v.points(stride)
        pts.append(p); cols.append(c); ids.append(np.full(len(p),v.frame))
    p,c,f = np.concatenate(pts),np.concatenate(cols),np.concatenate(ids)
    s,b = votes(p,c,views,source_frame=f,**kwargs)
    keep = (s>=min_support) & (s>b)
    return p[keep],c[keep],{"raw":len(p),"supported":int(keep.sum())}


def voxel_unique(p,c,source,voxel):
    if not len(p): return p,c,source
    cells = np.floor(p/voxel).astype(np.int64)
    # Sort by voxel then coordinates/colors; independent of branch input order.
    order = np.lexsort((source,c[:,2],c[:,1],c[:,0],p[:,2],p[:,1],p[:,0],cells[:,2],cells[:,1],cells[:,0]))
    keep = np.r_[True,np.any(np.diff(cells[order],axis=0)!=0,axis=1)]
    idx = order[keep]
    return p[idx],c[idx],source[idx]


def merge(anchor_p,anchor_c,anchor_views,a,b,*,stride=3,voxel=.025,anchor_radius=.035,min_support=1,min_conflict=1,**kwargs):
    if voxel<=0 or anchor_radius<0 or stride<1 or min_support<1 or min_conflict<1:
        raise ValueError("invalid merge settings")
    pa,ca,stats_a = candidates(a,stride,min_support,**kwargs)
    pb,cb,stats_b = candidates(b,stride,min_support,**kwargs)
    tree = cKDTree(anchor_p) if len(anchor_p) else None
    raw = []
    clean = []
    for label,p,c,other,stats in ((1,pa,ca,b,stats_a),(2,pb,cb,a,stats_b)):
        near = tree.query(p,k=1,workers=1)[0]<=anchor_radius if tree is not None else np.zeros(len(p),bool)
        s,conflict = votes(p,c,other,**kwargs)
        _,anchor_conflict = votes(p,c,anchor_views,**kwargs)
        veto = (conflict>=min_conflict)&(conflict>s)
        keep = ~near & ~veto & (anchor_conflict==0)
        src = np.full(len(p),label,np.uint8)
        raw.append((p[~near],c[~near],src[~near]))
        clean.append((p[keep],c[keep],src[keep]))
        stats.update(near_anchor=int(near.sum()),cross_conflict=int(veto.sum()),anchor_conflict=int((anchor_conflict>0).sum()),retained=int(keep.sum()))

    def pack(parts):
        p,c,src = (np.concatenate([t[i] for t in parts]) for i in range(3))
        p,c,src = voxel_unique(p,c,src,voxel)
        return {"points":np.concatenate((anchor_p,p)), "colors":np.concatenate((anchor_c,c)),
                "source":np.concatenate((np.zeros(len(anchor_p),np.uint8),src))}
    return pack(clean),pack(raw),{"anchor":len(anchor_p),"a":stats_a,"b":stats_b}
