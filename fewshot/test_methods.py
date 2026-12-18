import unittest
import torch
from experiment import ResNet12,maml,calibration,proto,Data

class Tests(unittest.TestCase):
    def setUp(self):torch.manual_seed(12);torch.set_num_threads(2)
    def test_maml_outer_gradient(self):
        model=ResNet12(3,4);sx=torch.randn(3,3,32,32);sy=torch.arange(3);qx=torch.randn(3,3,32,32)
        output=maml(model,sx,sy,qx,1,.01,True)
        torch.nn.functional.cross_entropy(output,sy).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()for p in model.parameters()))
        self.assertGreater(sum(p.grad.abs().sum().item()for p in model.parameters()),0)
    def test_calibration_support_only(self):
        support=torch.randn(6,8);query=torch.randn(6,8);reference=(torch.zeros(8),torch.ones(8))
        a,_=calibration(support,query,reference,.5);b,_=calibration(support,query+100,reference,.5)
        self.assertTrue(torch.equal(a,b))
    def test_one_shot_update_identity(self):
        s=torch.randn(3,8);q=torch.randn(5,8);y=torch.arange(3)
        self.assertTrue(torch.allclose(proto(s,y,q,3),proto(s,y,q,3,True)))
    def test_five_shot_finite(self):
        s=torch.ones(15,8);q=torch.randn(5,8);y=torch.arange(3).repeat_interleave(5)
        a,b=calibration(s,q,(torch.zeros(8),torch.ones(8)),0)
        self.assertTrue(torch.isfinite(proto(a,y,b,3,True)).all())
    def test_episode_shape(self):
        sx,sy,qx,qy=Data('',True,32).episode('test',3,5,2,42,'cpu')
        self.assertEqual(sx.shape,(15,3,32,32));self.assertEqual(qx.shape,(6,3,32,32))
        self.assertEqual(sy.tolist(),[0]*5+[1]*5+[2]*5)

if __name__=='__main__':unittest.main()
