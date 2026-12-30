"""Pose evidence of 4.1: two channels, own uncertainty, honest limits."""
import sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parent)]
from test_hybrid import A,B,alerts,look,off,scene
from dotmoss_verify.hybrid import evidence,incidents
from dotmoss_verify.hybrid.convention import CONVENTIONS
BP=(-.5,0.)
class Evidence(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name)
    def bp(self,frames,**k):return look(*scene(self.tmp,frames,rule=BP),'blenderproc-pyrender',**k)
    def noisy(self,frames,sigma):
        s,m=scene(self.tmp,frames);p=s/'depth/000000.png';d=np.array(Image.open(p)).astype(float);Image.fromarray(np.rint(d+np.random.default_rng(1).normal(0,sigma*10,d.shape)).astype(np.uint16)).save(p);return look(s,m)
    def test_one_mm_is_found_with_an_uncertain_mask(self):
        """4.0 allowed 0.91 mm + 0.4 px here and passed it."""
        r=self.bp([[(A,off(A,1),None),(B,B,None)]]);self.assertEqual(r['decisions'],{(0,0):'REJECT',(0,1):'PASS'});self.assertGreater(r['measurements'][0,0]['depth_score'],incidents.LIMITS['depth_score'])
    def test_correct_scene_passes_with_an_uncertain_mask(self):self.assertEqual(self.bp([[(A,A,None),(B,B,None)]])['status'],'PASS')
    def test_mask_sample_position_does_not_reach_the_depth_channel(self):
        """The same scene with masks a quarter pixel off: depth evidence is identical and nothing is reported."""
        r=look(*scene(self.tmp,[[(A,A,None)]],rule=BP,name='a'),'blenderproc-pyrender');s,m=scene(self.tmp,[[(A,A,None)]],rule=(-.25,0.),name='b')
        d,_=scene(self.tmp,[[(A,A,None)]],rule=BP,name='c');(s/'depth/000000.png').write_bytes((d/'depth/000000.png').read_bytes());q=look(s,m,'blenderproc-pyrender')
        self.assertEqual(r['measurements'][0,0]['depth_score'],q['measurements'][0,0]['depth_score']);self.assertEqual(q['status'],'PASS')
    def test_channel_values_do_not_replace_the_direct_ones(self):
        """The motion of the depth channel is not the median depth error. Both were called depth_mm once."""
        m=look(*scene(self.tmp,[[(A,A,None)]]))['measurements'][0,0];self.assertIn('depth_pose_mm',m);self.assertLess(m['depth_mm'],.06)
        self.assertFalse(set(incidents.METRICS)-{'depth_score','both_score'}&{k for k in m if k.endswith('_pose_mm')})
    def test_noise_raises_the_uncertainty_not_the_score(self):
        a=look(*scene(self.tmp,[[(A,A,None)]],name='a'))['measurements'][0,0];b=self.noisy([[(A,A,None)]],4)['measurements'][0,0]
        self.assertLess(b['depth_score'],2);self.assertGreater(b['depth_noise_mm'],3);self.assertGreater(b['along_view'],a['along_view'])
    def test_smallest_found_error_grows_with_distance(self):
        near,far=(look(*scene(self.tmp,[[((0,0,z),(0,0,z),None)]],name=str(z)))['measurements'][0,0]['finds_sideways_mm'] for z in(400.,1500.));self.assertGreater(far,near);self.assertLess(near,1)
    def test_an_error_above_the_stated_limit_is_found(self):
        r=look(*scene(self.tmp,[[(A,A,None)]],name='a'));x=1.2*r['measurements'][0,0]['finds_sideways_mm'];self.assertEqual(look(*scene(self.tmp,[[(A,off(A,x),None)]],name='b'))['status'],'FAIL')
    def test_score_needs_a_fixed_direction(self):
        cov=np.eye(6)*.01;cov[3,3]=1e4;a=np.zeros(6);a[3]=5;b=np.zeros(6);b[4]=5;self.assertLess(evidence.score(a,cov),.1);self.assertGreater(evidence.score(b,cov),20)
    def test_unreadable_depth_leaves_the_old_limit(self):
        """Without scores the limit in mm of 4.0 still applies."""
        names=[n for n,_,_ in incidents.measured(dict(pose_mm=2.,iou=1.),CONVENTIONS['minus-half-5mm'],1.)];self.assertEqual(names,['pose_mm','iou'])
class WrongDeclaration(unittest.TestCase):
    setUp=Evidence.setUp
    def test_blenderproc_data_declared_otherwise_is_review(self):
        for c in('minus-half-5mm','integer-5mm'):r=look(*scene(self.tmp,[[(A,A,None),(B,B,None)]],rule=BP,name=c),c);self.assertNotEqual(r['status'],'FAIL',c)
    def test_wrong_label_under_a_wrong_declaration_stays_a_defect(self):
        """One wrong object must not hide the declaration, and the declaration must not hide the object."""
        C,D=(-123.,57.,1450.),(150.,-70.,1450.);r=look(*scene(self.tmp,[[(A,off(A,6),None),(C,C,None),(D,D,None)]],rule=(0.,0.)));self.assertEqual(r['decisions'][0,0],'REJECT');self.assertEqual((r['decisions'][0,1],r['decisions'][0,2]),('REVIEW','REVIEW'))
    def test_a_wrong_declaration_that_the_pixels_hide_is_never_a_defect(self):
        """Straight edges along the pixel grid can hide half a pixel. Then the scene passes, it must not fail."""
        for z in(800.,1100.):t=(-60.,41.,z);self.assertNotEqual(look(*scene(self.tmp,[[(t,t,None),(A,A,None)]],rule=(0.,0.),name=str(z)))['status'],'FAIL')
if __name__=='__main__':unittest.main()
