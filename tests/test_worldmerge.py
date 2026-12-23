import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from surround.worldmerge.geometry import *
from surround.worldmerge.merge import View, votes, merge, candidates
from surround.worldmerge.experiment import make_paths, psnr
from surround.worldmerge.reconstruct import save_views, load_views

class WorldMergeTests(unittest.TestCase):
    def test_cube_axes_and_roundtrip(self):
        rng=np.random.default_rng(2)
        for yaw,pitch in FACES:
            r=face_rotation(yaw,pitch)
            np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r),1)
            pose=face_pose(np.eye(4),r)
            pose[:3,3]=[.4,-.2,.7]
            k=cube_intrinsics(64)
            xy=rng.uniform(2,61,(50,2)); d=rng.uniform(.5,5,50)
            pts=backproject(*xy.T,d,k,pose)
            uv,z=project(pts,k,pose)
            np.testing.assert_allclose(uv,xy,atol=1e-12)
            np.testing.assert_allclose(z,d,atol=1e-12)

    def test_erp_seam_and_orientation(self):
        # Periodic direction-coded panorama with analytic RGB at cardinal rays.
        h,w=128,256
        yaw=(np.arange(w)+.5)/w*2*np.pi-np.pi
        pitch=(.5-(np.arange(h)+.5)/h)*np.pi
        x=np.cos(pitch)[:,None]*np.sin(yaw)[None]
        y=-np.sin(pitch)[:,None]*np.ones((1,w))
        z=np.cos(pitch)[:,None]*np.cos(yaw)[None]
        erp=np.rint((np.stack([x,y,z],-1)+1)*127.5).astype(np.uint8)
        for yaw,pitch in FACES:
            r=face_rotation(yaw,pitch)
            rgb,_=perspective(erp,r,size=33)
            np.testing.assert_allclose(rgb[16,16],(r[:,2]+1)*127.5,atol=1.5)
        rear,_=perspective(erp,face_rotation(180,0),size=33)
        self.assertLess(np.abs(rear[16,15].astype(int)-rear[16,17]).max(),20)

    def view(self,frame,z=2,color=(100,100,100),offset=0):
        pose=np.eye(4); pose[0,3]=offset
        return View(np.full((31,31),z,dtype=np.float32),
                    np.broadcast_to(np.array(color,np.uint8),(31,31,3)).copy(),cube_intrinsics(31),pose,frame)

    def test_visibility(self):
        p=np.array([[0,0,2],[0,0,1],[0,0,3],[0,0,2],[20,0,2],[0,0,-1]],float)
        c=np.full((6,3),100,np.uint8); c[3]=255
        s,b=votes(p,c,[self.view(0)])
        np.testing.assert_array_equal(s,[1,0,0,0,0,0])
        np.testing.assert_array_equal(b,[0,1,0,1,0,0])

    def test_no_double_vote_or_self_support(self):
        p=np.array([[0,0,2]],float); c=np.full((1,3),100,np.uint8)
        v=self.view(0)
        self.assertEqual(votes(p,c,[v,v])[0][0],1)
        self.assertEqual(votes(p,c,[v,v],source_frame=np.array([0]))[0][0],0)

    def test_invalid_depth_and_edges_abstain(self):
        v=self.view(0); v.depth[15,15]=np.nan
        v=View(v.depth,v.rgb,v.k,v.pose,v.frame)
        s,b=votes(np.array([[0,0,1.]]),np.full((1,3),100,np.uint8),[v])
        self.assertEqual(int(s[0]+b[0]),0)

    def test_merge_conflicts_and_anchors(self):
        a=[self.view(0,z=1),self.view(1,z=1,offset=.04)]
        b=[self.view(0,z=2),self.view(1,z=2,offset=.04)]
        ap=np.array([[0.,0.,2.],[.01,0.,2.]],np.float32); ac=np.array([[9,8,7],[6,5,4]],np.uint8)
        merged,naive,stats=merge(ap,ac,[],a,b,stride=2)
        self.assertGreater(stats["a"]["cross_conflict"],0)
        self.assertGreater(stats["b"]["retained"],0)
        self.assertLess(len(merged["points"]),len(naive["points"]))
        np.testing.assert_array_equal(merged["points"][:2],ap)
        np.testing.assert_array_equal(merged["colors"][:2],ac)
        # Central contradictory foreground should be removed, while geometrically
        # occluded farther evidence remains eligible.
        central=np.abs(merged["points"][:,0])<.1
        self.assertFalse(np.any(central & (merged["points"][:,2]<1.5)))
        reverse,_,_=merge(ap,ac,[],b,a,stride=2)
        np.testing.assert_array_equal(merged["points"],reverse["points"])
        np.testing.assert_array_equal(merged["colors"],reverse["colors"])

    def test_anchor_free_space_veto(self):
        a=[self.view(0,z=1),self.view(1,z=1,offset=.04)]
        b=[self.view(0,z=1),self.view(1,z=1,offset=.04)]
        ap=np.empty((0,3),np.float32); ac=np.empty((0,3),np.uint8)
        merged,naive,stats=merge(ap,ac,[self.view(10,z=2)],a,b,stride=2)
        self.assertGreater(stats["a"]["anchor_conflict"],0)
        self.assertLess(len(merged["points"]),len(naive["points"]))

    def test_compatible_survives(self):
        a=[self.view(0),self.view(1,offset=.04)]
        b=[self.view(0),self.view(1,offset=-.04)]
        ap=np.empty((0,3),np.float32); ac=np.empty((0,3),np.uint8)
        merged,naive,stats=merge(ap,ac,[],a,b,stride=2)
        self.assertGreater(len(merged["points"]),0)
        np.testing.assert_array_equal(merged["points"],naive["points"])

    def test_storage_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp); v=self.view(5)
            save_views(path/"v.npz",[v])
            got=load_views(path/"v.npz")[0]
            np.testing.assert_array_equal(got.depth,v.depth)
            self.assertEqual(got.frame,5)
            poses=np.tile(np.eye(4),(81,1,1))
            poses[:,2,3]=np.linspace(0,2,81)
            (path/"input.json").write_text(json.dumps({"fps":15,"camera_to_world":poses.tolist()}))
            make_paths(path/"input.json",path)
            a,b,q=[np.array(json.loads((path/f"{i}.json").read_text())["camera_to_world"]) for i in ("a","b","query")]
            self.assertEqual(a.shape,(25,4,4))
            np.testing.assert_array_equal(a[[0,-1]],b[[0,-1]])
            np.testing.assert_array_equal(a[-1],q[0])
            self.assertGreater(np.linalg.norm(a[12]-b[12]),.2)

    def test_psnr(self):
        a=np.zeros((10,20,3),np.uint8)
        b=np.full_like(a,10)
        self.assertAlmostEqual(psnr(a,b),20*np.log10(25.5))

if __name__=="__main__": unittest.main()
