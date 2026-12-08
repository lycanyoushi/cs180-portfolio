"""Analytic checks for sign conventions, shortened steps, masks, and architecture."""
import unittest
import torch
from flow_ops import (interpolate, one_step_denoise, euler_sample, cfg_velocity,
                      rotate180, velocity_diagnostics, visual_anagrams, make_hybrids)
from models import UnconditionalUNet, TimeConditionalUNet, ClassConditionalUNet


class Numerics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.clean = torch.randn(2,3,16,16)
        self.epsilon = torch.randn_like(self.clean)

    def test_exact_path_and_diagnostics(self):
        clean, eps = self.clean, self.epsilon
        field = lambda x,t,c: clean-eps
        self.assertTrue(torch.equal(interpolate(clean,eps,0),eps))
        self.assertTrue(torch.equal(interpolate(clean,eps,1),clean))
        for t in [.25,.5,.75]:
            x=interpolate(clean,eps,t)
            torch.testing.assert_close(one_step_denoise(x,t,'',field),clean)
            pred,target,error=velocity_diagnostics(x,t,clean,eps,'',field)
            torch.testing.assert_close(pred,target)
            self.assertEqual(error.shape,(2,16,16))
            self.assertEqual(error.max().item(),0.)

    def test_shortened_euler_and_no_step_at_endpoint(self):
        for start,h,n in [(0,.02,50),(.5,.02,25),(.93,.02,4),(1,.02,0)]:
            calls=[]
            def velocity(x,t): calls.append(t); return torch.full_like(x,2.)
            end,states=euler_sample(torch.zeros(1,3,4,4),start,h,velocity)
            self.assertEqual(len(calls),n)
            torch.testing.assert_close(end,torch.full_like(end,2*(1-start)))
            self.assertEqual(states[-1][0],1.)
        with self.assertRaises(ValueError): euler_sample(self.clean,0,0,lambda x,t:x)

    def test_guidance_weights(self):
        field=lambda x,t,c:torch.full_like(x,c)
        torch.testing.assert_close(cfg_velocity(self.clean,.5,3,0,field,1),torch.full_like(self.clean,3))
        torch.testing.assert_close(cfg_velocity(self.clean,.5,3,7,field,1),torch.full_like(self.clean,17))

    def test_pixelwise_rgb_rms(self):
        eps=torch.zeros(1,3,2,2); clean=torch.zeros_like(eps)
        v=torch.zeros_like(eps); v[:,0]=3;v[:,1]=4
        _,_,e=velocity_diagnostics(eps,0,clean,eps,'',lambda x,t,c:v)
        torch.testing.assert_close(e,torch.full((1,2,2),(25/3)**.5))

    def test_two_axis_rotation(self):
        x=torch.arange(12).reshape(1,1,3,4)
        self.assertTrue(torch.equal(rotate180(x),torch.rot90(x,2,(-2,-1))))
        self.assertTrue(torch.equal(rotate180(rotate180(x)),x))

    def test_composite_fields(self):
        x=torch.zeros(1,3,32,32)
        field=lambda x,t,c:torch.full_like(x,float(c))
        torch.testing.assert_close(visual_anagrams(x,2,4,field,w=0),torch.full_like(x,3))
        # Constant fields have no high frequencies; only low-prompt velocity remains.
        torch.testing.assert_close(make_hybrids(x,2,4,field,w=0),torch.full_like(x,2),atol=1e-4,rtol=1e-4)

    def test_unets_and_class_masks(self):
        x=torch.randn(2,1,28,28); t=torch.tensor([.2,.8]); c=torch.tensor([2,7])
        for cls in [UnconditionalUNet,TimeConditionalUNet,ClassConditionalUNet]:
            m=cls(num_hiddens=8).eval()
            out=m(x) if cls==UnconditionalUNet else (m(x,t) if cls==TimeConditionalUNet else m(x,c,t))
            self.assertEqual(out.shape,x.shape); self.assertTrue(torch.isfinite(out).all())
            if cls==ClassConditionalUNet:
                torch.testing.assert_close(m(x,c,t,torch.zeros(2)),m(x,c.flip(0),t,torch.zeros(2)))
            out.square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in m.parameters()))


if __name__=='__main__': unittest.main(verbosity=2)
