"""Prepare a genuine leave-one-image-out target with pose-only alignment."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def align(full, subset):
    """Fit subset-frame similarity using only common input camera poses."""
    if len(full)<3 or full.shape!=subset.shape: raise ValueError("need >=3 common poses")
    rotations=subset[:,:3,:3]@np.swapaxes(full[:,:3,:3],1,2)
    u,_,vh=np.linalg.svd(rotations.mean(0))
    fix=np.eye(3); fix[-1,-1]=np.linalg.det(u@vh)
    r=u@fix@vh
    x=full[:,:3,3]@r.T; y=subset[:,:3,3]
    xc,yc=x-x.mean(0),y-y.mean(0)
    scale=(xc*yc).sum()/(xc*xc).sum()
    if not np.isfinite(scale) or scale<=0: raise ValueError("invalid alignment scale")
    t=y.mean(0)-scale*x.mean(0)
    err=np.linalg.norm(scale*x+t-y,axis=1)
    return scale,r,t,err


def prepare(a):
    a.output.mkdir(parents=True,exist_ok=True)
    dest=a.output/"images"; dest.mkdir(exist_ok=True)
    with np.load(a.full_anchor/"cloud.npz",allow_pickle=False) as full:
        names=full["images"].tolist()
    if a.holdout not in names: raise ValueError(f"holdout not found in {names}")
    wanted=set(names)-{a.holdout}
    if any(p.name not in wanted for p in dest.iterdir()): raise ValueError("unexpected files in subset image folder")
    for name in wanted: shutil.copy2(a.images/name,dest/name)
    print("Reconstruct ONLY the images in",dest,flush=True)


def make_path(a):
    from surround.worldmerge.reconstruct import load_views
    with np.load(a.full_anchor/"cloud.npz",allow_pickle=False) as full, np.load(a.output/"anchor/cloud.npz",allow_pickle=False) as sub:
        names=full["images"].tolist(); subnames=sub["images"].tolist()
        if set(subnames)!=set(names)-{a.holdout}: raise ValueError("subset must exclude exactly the holdout")
        f=full["camera_to_world"].astype(float); s=sub["camera_to_world"].astype(float)
        scale,r,t,err=align(f[[names.index(i) for i in subnames]],s)
        target=f[names.index(a.holdout)].copy()
        target[:3,:3]=r@target[:3,:3]
        target[:3,3]=scale*(r@target[:3,3])+t
        start=s[np.argmin(np.linalg.norm(s[:,:3,3]-target[:3,3],axis=1))]
    # Pose is estimated using the full reconstruction, but only the camera pose
    # enters the trajectory. All render points and prefixes come from the subset.
    ts=np.linspace(0,1,25)
    poses=np.tile(np.eye(4),(25,1,1))
    poses[:,:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([start[:3,:3],target[:3,:3]])))(ts).as_matrix()
    poses[:,:3,3]=(1-ts[:,None])*start[:3,3]+ts[:,None]*target[:3,3]
    (a.output/"path.json").write_text(json.dumps({"fps":15,"camera_to_world":poses.tolist()}))
    ref=load_views(a.full_anchor/"views.npz")[names.index(a.holdout)]
    np.savez_compressed(a.output/"reference.npz",rgb=ref.rgb,intrinsics=ref.k)
    report={"heldout":a.holdout,"scale":float(scale),"alignment_median_m":float(np.median(err)),
            "alignment_max_m":float(err.max()),"note":"Pose-only calibration from all images; held-out RGB excluded from prefix and cloud."}
    (a.output/"alignment.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["select","path"])
    p.add_argument("--images",type=Path,default=Path("demo/nyc_living/images"))
    p.add_argument("--full-anchor",type=Path,default=Path("outputs/worldmerge/anchor"))
    p.add_argument("--output",type=Path,default=Path("outputs/worldgauge_holdout"))
    p.add_argument("--holdout",default="view_3.png")
    a=p.parse_args()
    (prepare if a.stage=="select" else make_path)(a)

if __name__=="__main__":
    main()
