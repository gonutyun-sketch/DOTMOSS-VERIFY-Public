"""5.0: noise that cannot be measured is unknown. It is not zero, and it is not a reason to pass or to reject."""
import json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import numpy as np
from PIL import Image
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in('src','demo','tests')]
from test_hybrid import R,command,look
from test_missing import EDGE,box,codes,judge
from test_refit import FULL
from dotmoss_verify.hybrid import geometry as G
NONE={k:v for k,v in FULL.items() if k!='grain_mm'}
def strip(h,w,noise,seed=0,size=80):
    """Error image with noise on a strip of h x w pixels, and the strip."""
    e=np.random.default_rng(seed).normal(0,noise,(size,size)) if noise else np.zeros((size,size));m=np.zeros((size,size),bool);m[5:5+h,5:5+w]=True;return e,m
class Noise(unittest.TestCase):
    def test_unknown_is_not_zero(self):
        self.assertIsNone(G.grain(*strip(4,4,3.)));self.assertIsNone(G.grain(*strip(0,0,3.)));self.assertEqual(G.grain(*strip(20,20,0)),0.);self.assertEqual(G.grain(*strip(40,3,0)),0.)
    def test_narrow_strips_are_measured_in_another_direction(self):
        for h,w in((60,1),(60,3),(1,60),(3,60)):v=[G.grain(*strip(h,w,3.,s)) for s in range(20)];self.assertAlmostEqual(float(np.median(v)),3.,delta=.6,msg=(h,w))
        e,_=strip(0,0,3.);self.assertAlmostEqual(G.grain(e,np.eye(80,dtype=bool)),3.,delta=1.2);self.assertAlmostEqual(G.grain(e,np.eye(80,dtype=bool)[::-1]),3.,delta=1.2)
    def test_wide_objects_keep_their_value(self):
        for s in range(5):
            e,m=strip(30,30,2.,s);d=(e[:,4:]-e[:,:-4])[m[:,4:]&m[:,:-4]];self.assertEqual(G.grain(e,m),1.4826*float(np.median(abs(d-np.median(d))))/2**.5)
    def test_pairs_needed(self):
        e,m=strip(4,8,3.);self.assertIsNotNone(G.grain(e,m));m[5,5]=False;self.assertIsNone(G.grain(e,m))
    def test_neighbours_count_once_when_that_is_unknown(self):
        self.assertEqual(G.shared_noise(*strip(5,5,3.)),25.);self.assertEqual(G.shared_noise(*strip(5,5,0)),25.);self.assertEqual(G.shared_noise(*strip(60,3,0)),1.);self.assertEqual(G.shared_noise(*strip(5,6,0)),25.);self.assertEqual(G.shared_noise(*strip(6,6,0)),1.);self.assertEqual(G.shared_noise(*strip(30,30,0)),1.);self.assertLess(G.shared_noise(*strip(60,60,3.)),4)
    def test_visible_mask_is_not_judged_without_noise(self):
        z=np.zeros((40,40));z[5:35,5:35]=500.;scene=np.zeros((40,40));scene[::7,::7]=520.;k=np.array([[400.,0,20],[0,400.,20],[0,0,1]]);self.assertEqual(G.visibility(z,k,z>0,scene,5,0.),{})
        scene=np.where(z>0,z,900.);v=G.visibility(z,k,(z>0)&(np.arange(40)<20),scene,5,0.);self.assertLess(v['visible_iou'],.6)
class Judge(unittest.TestCase):
    def test_no_pass_and_no_reject(self):
        for m in(NONE,dict(NONE,grain_mm=None)):
            r=judge(m);self.assertEqual((r['decisions'][0,0],codes(r)),('HOLD',['no_noise_level']));self.assertEqual(judge(dict(m,depth_mm=9.,depth_p90_mm=20.))['decisions'][0,0],'HOLD')
    def test_zero_noise_is_a_value(self):self.assertEqual(judge(dict(FULL,grain_mm=0.))['decisions'][0,0],'PASS');self.assertEqual(judge(dict(FULL,grain_mm=0.,depth_mm=9.))['decisions'][0,0],'REJECT')
    def test_an_error_far_beyond_its_own_spread_is_a_defect(self):
        self.assertEqual(judge(dict(NONE,depth_mm=30.,depth_p90_mm=33.,depth_spread_mm=2.))['decisions'][0,0],'REJECT');self.assertEqual(judge(dict(NONE,depth_mm=5.,depth_p90_mm=12.,depth_spread_mm=6.))['decisions'][0,0],'HOLD')
    def test_other_evidence_still_rejects(self):
        for n,v in(('refit_gain',9.),('iou',.2),('contour_px',9.),('depth_score',9.)):self.assertEqual(judge(dict(NONE,refit_mm=5.,**{n:v}))['decisions'][0,0],'REJECT',n)
class Scenes(unittest.TestCase):
    def setUp(self):d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name)
    def plate(self,name,turned,noise,seed,shift=(0,0,0)):
        (self.tmp/name).mkdir();T=np.array([[0.,-1,0],[1,0,0],[0,0,1]])@EDGE if turned else EDGE;s,m,n=box(self.tmp/name,(110,56,2),T,(0,0,600),shift);p=s/'depth/000000.png';d=np.array(Image.open(p)).astype(float);g=np.random.default_rng(seed).normal(size=(d.shape[0]+2,d.shape[1]+2));g=sum(g[i:i+d.shape[0],j:j+d.shape[1]] for i in range(3) for j in range(3))/3;Image.fromarray(np.rint(d+10*noise*g).astype(np.uint16)).save(p);return s,m
    def test_noise_on_a_narrow_plate_is_no_defect(self):
        """4.3 rejected correct labels of upright plates with 3 mm of shared noise."""
        for turned in(0,1):
            for seed in range(4):r=look(*self.plate(f'{turned}{seed}',turned,3.,seed));self.assertEqual(r['decisions'][0,0],'HOLD',(turned,seed,r['incidents']));self.assertIn('no_pose_score',codes(r));self.assertGreater(r['measurements'][0,0]['grain_mm'],1.)
    def test_a_real_error_on_it_is_found(self):
        for turned in(0,1):self.assertEqual(look(*self.plate(f'e{turned}',turned,3.,1,(0,0,30)))['decisions'][0,0],'REJECT')
    def test_report_says_null(self):
        s,m=self.plate('n',1,0,0);real=G.grain
        with mock.patch.object(G,'grain',lambda *a,**k:None):self.assertEqual(command('inspect',s,'--models',m,'--convention','minus-half-5mm','--backend','cpu','--out',self.tmp/'o'),3)
        o=json.loads((self.tmp/'o/report.json').read_text())['objects'][0];self.assertIsNone(o['measurements']['grain_mm']);self.assertIn('no_noise_level',[i['code'] for i in o['missing_evidence']])
if __name__=='__main__':unittest.main()
