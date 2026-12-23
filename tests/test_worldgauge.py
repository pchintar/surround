import os
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from surround.worldgauge.noise import yaw_shift, couple_noise, ENV
from surround.worldgauge.audit import psnr, prediction_scores, project_reference
from surround.worldgauge.holdout import align

class GaugeTests(unittest.TestCase):
    def test_shift(self):
        self.assertEqual(yaw_shift(120,1),-30)
        self.assertEqual(yaw_shift(1920,1),-480)
        self.assertEqual(yaw_shift(121,0),0)
        with self.assertRaises(ValueError): yaw_shift(121,1)
        x=np.arange(120)
        np.testing.assert_array_equal(np.roll(np.roll(x,yaw_shift(120,1)), -yaw_shift(120,1)),x)

    def test_noise_permutation(self):
        class Tensor:
            def __init__(self,x): self.x=x; self.shape=x.shape
            def roll(self,shifts,dims): return Tensor(np.roll(self.x,shifts,axis=dims))
        t=Tensor(np.arange(120).reshape(1,1,1,1,120))
        with patch.dict(os.environ,{ENV:"0"}): self.assertIs(couple_noise(t),t)
        with patch.dict(os.environ,{ENV:"1"}): np.testing.assert_array_equal(couple_noise(t).x,np.roll(t.x,-30,axis=-1))

    def test_scores(self):
        x=np.arange(100,dtype=float)
        good=prediction_scores(x,x)
        self.assertAlmostEqual(good["spearman"],1)
        self.assertAlmostEqual(good["auroc_top_quartile_error"],1)
        self.assertLess(good["retained_patch_mae"]["0.5"],good["retained_patch_mae"]["1.0"])
        self.assertAlmostEqual(prediction_scores(-x,x)["auroc_top_quartile_error"],0)

    def test_alignment(self):
        p=np.tile(np.eye(4),(5,1,1))
        p[:,:3,3]=np.random.default_rng(7).normal(size=(5,3))
        p[:,:3,:3]=Rotation.from_euler("y",(np.arange(5)*.15)[:,None]).as_matrix()
        r=Rotation.from_euler("xyz",[.2,.4,.6]).as_matrix()
        s=p.copy(); s[:,:3,:3]=r@p[:,:3,:3]; s[:,:3,3]=2.3*p[:,:3,3]@r.T+[1,2,3]
        scale,rot,t,e=align(p,s)
        self.assertAlmostEqual(scale,2.3); np.testing.assert_allclose(rot,r)
        np.testing.assert_allclose(t,[1,2,3]); self.assertLess(e.max(),1e-9)

    def test_projection_center(self):
        h,w=64,128
        a=np.zeros((h,w,3),np.uint8)
        a[:,w//2-1:w//2+1]=100
        k=np.array([[100,0,0],[0,100,0],[0,0,1]])
        np.testing.assert_allclose(project_reference(a,k,1,1),100)
        self.assertGreater(psnr(a,a),100)

if __name__=="__main__": unittest.main()
