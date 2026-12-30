"""4.2: re-render test, no verdict without evidence, noise-aware depth limits, and the cases that 4.1 lost."""
import json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in('src','demo','tests')]
import quickstart as q
from test_hybrid import A,B,look,off,scene
from dotmoss_verify.hybrid import backends,engine,incidents,refit
from dotmoss_verify.hybrid.convention import CONVENTIONS
BP=(-.5,0.)
class Refit(unittest.TestCase):
    def setUp(self):d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name)
    def test_gain_ignores_differences_that_stay(self):
        """A mask that no pose explains better gives no gain, a mask that another pose explains fully gives a large one."""
        self.assertEqual(refit.gain(.3,.3),0);self.assertLess(refit.gain(.32,.30),.1);self.assertGreater(refit.gain(.3,.01),4);self.assertEqual(refit.gain(.1,.2),0)
    def test_correct_scene_has_no_gain(self):
        for rule,name in(((-.5,-.5),'minus-half-5mm'),(BP,'blenderproc-pyrender')):
            r=look(*scene(self.tmp,[[(A,A,None),(B,B,None)]],rule=rule,name=name),name);self.assertEqual(r['status'],'PASS');self.assertEqual([m['refit_gain'] for m in r['measurements'].values()],[0,0])
    def test_backends_give_the_same_gain(self):
        try:import embreex
        except ImportError:self.skipTest('optional embreex not installed')
        s,m=scene(self.tmp,[[(A,off(A,1),None)]]);a,b=(engine.inspect(s,m,'minus-half-5mm',n)[0]['measurements'][0,0]['refit_gain'] for n in('cpu','embree'));self.assertAlmostEqual(a,b,delta=.05*max(a,b))
    def test_half_a_pixel_on_the_demo_block(self):
        """Original fourth demo case of 4.0. 4.1 passed it because straight edges hide the shift from averaged offsets."""
        c=CONVENTIONS[q.PLAIN];be=backends.select('auto')[0];v,f=q.bracket();p=self.tmp/'m.ply'
        p.write_text(f"ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n"+''.join('%g %g %g\n'%x for x in v)+''.join('3 %d %d %d\n'%x for x in f));mesh=q.load_ply(p)
        for z in(1150.,2000.):
            for shift in(0,.5):
                t=np.array([-.08*z,.026*z,z]);k=q.K.copy();k[:2,2]-=.5;D=be.depth(mesh,k,q.R,t,(q.W,q.H))[0];m=D>0;raw=np.rint(np.where(m,D,z+250)*10).astype(np.int64)
                M=engine.look(be,mesh,c,q.K,q.R,t-np.array([shift*z/700]*2+[0]),(q.W,q.H),m,m,raw,.1)[0];self.assertEqual(bool(incidents.exceeded(M,c,M['px_mm'])),shift>0,(z,shift))
    def test_integer_masks_declared_as_blenderproc(self):
        """Same depth rule, masks 0.71 px apart. The documented sample position error is 0.4 px, so this can be told apart."""
        r=look(*scene(self.tmp,[[(A,A,None),(B,B,None)]],rule=(0.,0.)),'blenderproc-pyrender');self.assertEqual(r['status'],'REVIEW');self.assertIn('integer pixel centres',r['incidents'][0]['fits'])
# Everything a judged object needs, all of it inside the limits (4.3: a value that is absent no longer counts as good).
FULL=dict(px_mm=1.,depth_px=500,depth_mm=.1,depth_p90_mm=.2,grain_mm=.1,iou=.99,contour_px=.1,depth_score=.5,mask_score=.5,both_score=.5,refit_gain=0.,sideways_worst=.2,depth_sideways_reach=.3,finds_sideways_mm=1.,finds_along_view_mm=.5,finds_turn_deg=1.)
class Evidence(unittest.TestCase):
    setUp=Refit.setUp
    def test_mm_limit_is_gone_where_a_score_exists(self):
        """4.1 fell back to one limit in mm for objects without depth evidence and reported a hidden correct one."""
        c=CONVENTIONS['blenderproc-pyrender'];m=dict(pose_mm=3.24,mask_score=1.57,refit_gain=.6,iou=.95,px_mm=.8,outline_share=.1);self.assertEqual(incidents.exceeded(m,c,.8),[])
        self.assertEqual([e['check'] for e in incidents.exceeded(dict(m,refit_gain=5.,refit_mm=9.),c,.8)],['refit_gain'])
    def judge(self,m,reasons=None,rows=()):return engine.judge({(0,0):dict(m=m,reasons=reasons or {},metadata=[],rules=None)},list(rows),[],CONVENTIONS['minus-half-5mm'])
    def test_an_object_that_could_hide_large_errors_is_not_judged(self):
        self.assertEqual(self.judge(dict(FULL,finds_sideways_mm=5.5))['status'],'INSUFFICIENT');self.assertEqual(self.judge(dict(FULL,finds_sideways_mm=4.5))['status'],'PASS')
    def test_a_clear_error_is_a_defect_even_then(self):
        self.assertEqual(self.judge(dict(finds_sideways_mm=5.5,refit_gain=9.,refit_mm=20.))['status'],'FAIL')
    def row(self,a,b):return dict(im_id=0,gt_index=0,check_id='C4',field='px_count_visib',measured=a,expected=b,severity='error')
    def test_one_or_two_edge_pixels_are_a_notice(self):
        r=self.judge(FULL,rows=[self.row(164471,164472)]);self.assertEqual(r['status'],'PASS');self.assertEqual([i['cause'] for i in r['incidents']],['rounding'])
        for a,b in((164469,164472),(48,50),(0,3)):self.assertEqual(self.judge(FULL,rows=[self.row(a,b)])['status'],'FAIL',(a,b))
    def test_strong_depth_noise_is_not_a_wrong_pose(self):
        for sigma in(4,8):
            for shift,want in((0,'PASS'),(6,'FAIL')):
                s,m=scene(self.tmp,[[(A,off(A,shift),None)]],name=f'{sigma}_{shift}');p=s/'depth/000000.png';d=np.array(Image.open(p)).astype(float);Image.fromarray(np.rint(np.clip(d+np.random.default_rng(1).normal(0,sigma*10,d.shape),1,65534)).astype(np.uint16)).save(p);self.assertEqual(look(s,m)['status'],want,(sigma,shift))
if __name__=='__main__':unittest.main()
