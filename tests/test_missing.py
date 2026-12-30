"""4.3: a value that is absent or not a finite number is no evidence. It cannot give a PASS, and it cannot give a REJECT."""
import json,math,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import numpy as np
from PIL import Image
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in('src','demo','tests')]
from test_hybrid import A,B,H,K,R,W,command,look,off,ply,scene
from test_refit import FULL
from dotmoss_verify.hybrid import backends,engine,incidents
from dotmoss_verify.hybrid.command import document,summary
from dotmoss_verify.hybrid.convention import CONVENTIONS
C=CONVENTIONS['minus-half-5mm'];BAD=(math.nan,math.inf,-math.inf,np.float64('nan'));NEEDED=[n for _,names in incidents.NEEDED for n in names]
codes=lambda r,k=(0,0):[i['code'] for i in r['missing_evidence'][k]]
def judge(m,reasons=None):return engine.judge({(0,0):dict(m=m,reasons=reasons or {},metadata=[],rules=None)},[],[],C)
class Judge(unittest.TestCase):
    def test_complete_values_pass(self):r=judge(FULL);self.assertEqual((r['status'],r['decisions'][0,0],r['missing_evidence'][0,0]),('PASS','PASS',[]))
    def test_every_needed_value_is_needed(self):
        for n in NEEDED:
            for m in({k:v for k,v in FULL.items() if k!=n},dict(FULL,**{n:None})):r=judge(m);self.assertEqual((r['status'],r['decisions'][0,0]),('INSUFFICIENT','HOLD'),n);self.assertEqual(codes(r),['no_pose_score' if n=='depth_score' else 'missing_value'],n)
    def test_no_values_at_all(self):self.assertEqual(judge({})['decisions'][0,0],'HOLD')
    def test_abnormal_numbers_neither_pass_nor_reject(self):
        for n in FULL:
            for v in BAD:r=judge(dict(FULL,**{n:v}));self.assertEqual(r['decisions'][0,0],'HOLD',(n,v));self.assertEqual(codes(r),['not_finite']);self.assertIn(n,r['missing_evidence'][0,0][0]['reason'])
    def test_other_valid_evidence_still_rejects(self):
        for broken in({},{'depth_score':math.nan},{'depth_score':None},{'both_score':math.inf},{'grain_mm':math.nan},{'finds_sideways_mm':math.nan},{'depth_mm':math.nan,'depth_p90_mm':math.nan}):
            for name,v in(('refit_gain',9.),('iou',.2),('contour_px',9.)):r=judge(dict(FULL,refit_mm=5.,**{**broken,name:v}));self.assertEqual((r['status'],r['decisions'][0,0]),('FAIL','REJECT'),(broken,name));self.assertTrue(all(np.isfinite(e['value']) for i in r['incidents'] for e in i['evidence']))
        self.assertEqual(judge(dict(FULL,mask_score=math.nan,depth_score=9.))['decisions'][0,0],'REJECT')
    def test_a_rejected_object_still_lists_what_was_missing(self):self.assertEqual(codes(judge(dict(FULL,depth_score=math.nan,refit_gain=9.,refit_mm=5.))),['not_finite'])
    def test_depth_error_without_a_noise_level_proves_nothing(self):self.assertEqual(judge(dict(FULL,depth_mm=9.,grain_mm=math.nan))['decisions'][0,0],'HOLD');self.assertEqual(judge(dict(FULL,depth_mm=9.))['decisions'][0,0],'REJECT')
    def test_outline_cut_by_the_border_is_no_obstacle(self):
        m={k:v for k,v in FULL.items() if k not in('mask_score','both_score','refit_gain')};self.assertEqual(judge(m)['decisions'][0,0],'HOLD');self.assertEqual(judge(m,dict(outline_fit='outline mostly cut by the image border'))['decisions'][0,0],'PASS')
        del m['depth_score'];self.assertEqual(codes(judge(m,dict(outline_fit='x'))),['no_pose_score'])
    def test_report_can_be_written_and_names_the_cause(self):
        r=judge(dict(FULL,depth_score=math.nan));r.update(measurements={(0,0):dict(FULL,depth_score=math.nan)},convention=vars(C),backend=dict(name='cpu',note=''));o=json.loads(json.dumps(document(r),allow_nan=False))['objects'][0]
        self.assertIsNone(o['measurements']['depth_score']);self.assertEqual(o['missing_evidence'][0]['code'],'not_finite');self.assertIn('image 0 object 0: not a finite number: depth_score',summary(r))
    def test_another_rule_does_not_explain_what_it_cannot_measure(self):
        bad=[dict(check='contour_px',value=9.,limit=1.)];good=dict(FULL,px_mm=1.)
        for m,want in((good,True),(dict(good,contour_px=math.nan),False),({k:v for k,v in good.items() if k!='contour_px'},False)):
            with mock.patch.object(engine,'under',lambda *a,**k:(C,m)):self.assertEqual(bool(engine.other_rules(None,None,C,(),1.,None,bad)),want)
def box(tmp,size,Rm,t,shift=(0,0,0)):
    """One box, written by hand: any size, pose and label error, corner rule, no noise."""
    s,m=scene(tmp,[[(A,A,None)]]);x,y,z=np.array(size)/2;v=np.array([(a*x,b*y,c*z) for a in(-1,1) for b in(-1,1) for c in(-1,1)]);f=np.array([(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)]);ply(m/'obj_000001.ply',v,f)
    k=K.copy();k[:2,2]-=.5;t=np.array(t,float);D=backends.Cpu().depth(engine.load_ply(m/'obj_000001.ply'),k,Rm,t,(W,H))[0];on=D>0;yy,xx=np.nonzero(on);bb=[int(xx.min()),int(yy.min()),int(np.ptp(xx)),int(np.ptp(yy))];n=int(on.sum())
    Image.fromarray(np.rint(np.where(on,D,t[2]+400)*10).astype(np.uint16)).save(s/'depth/000000.png')
    for q in('mask','mask_visib'):Image.fromarray(on.astype(np.uint8)*255).save(s/q/'000000_000000.png')
    (s/'scene_gt.json').write_text(json.dumps({'0':[dict(cam_R_m2c=Rm.ravel().tolist(),cam_t_m2c=(t+shift).tolist(),obj_id=1)]}));(s/'scene_gt_info.json').write_text(json.dumps({'0':[dict(bbox_obj=bb,bbox_visib=bb,px_count_all=n,px_count_valid=n,px_count_visib=n,visib_fract=1.)]}));return s,m,n
EDGE=np.array([[1.,0,0],[0,0,-1],[0,1,0]])   # looks along the plane of a plate that lies in x and y
class Scenes(unittest.TestCase):
    def setUp(self):d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name)
    def test_plate_seen_on_its_edge(self):
        """The fault of 4.2: visible, no depth score, PASS."""
        s,m,n=box(self.tmp,(130,56,2),EDGE,(0,0,600));r=look(s,m);self.assertGreater(n,60);self.assertNotIn('depth_score',r['measurements'][0,0]);self.assertEqual((r['status'],r['decisions'][0,0],codes(r)),('INSUFFICIENT','HOLD',['no_pose_score']))
    def test_plate_on_its_edge_with_a_large_error_is_still_reported(self):
        """A single object moved sideways may be called another pixel rule (REVIEW), as before. An error along the view is a defect."""
        for i,q in enumerate(((9,0,0),(0,0,30))):s,m,_=box(self.tmp/str(i) if not (self.tmp/str(i)).mkdir() else None,(130,56,2),EDGE,(0,0,600),q);r=look(s,m);self.assertIn(r['decisions'][0,0],('REJECT','REVIEW') if i==0 else ('REJECT',),q);self.assertEqual(codes(r),['no_pose_score'])
    def test_plate_seen_flat_is_judged(self):s,m,_=box(self.tmp,(130,56,3),R,(0,0,600));self.assertEqual(look(s,m)['status'],'PASS')
    def test_tiny_object(self):
        s,m,n=box(self.tmp,(5,5,5),R,(0,0,600));r=look(s,m);self.assertLess(n,60);self.assertEqual(r['decisions'][0,0],'HOLD');self.assertTrue(codes(r))
    def test_hidden_object(self):
        s,m=scene(self.tmp,[[(A,A,None),(B,B,None)]]);p=s/'mask_visib/000000_000000.png';Image.fromarray(np.array(Image.open(p))*0).save(p);p=s/'depth/000000.png';d=np.array(Image.open(p));on=np.array(Image.open(s/'mask/000000_000000.png'))>0;d[on]=3000;Image.fromarray(d).save(p)
        p=s/'scene_gt_info.json';d=json.loads(p.read_text());d['0'][0].update(bbox_obj=[-1]*4,bbox_visib=[-1]*4,px_count_visib=0,visib_fract=0.);p.write_text(json.dumps(d));r=look(s,m);self.assertEqual(r['decisions'],{(0,0):'HOLD',(0,1):'PASS'});self.assertEqual(codes(r),['no_depth'])
    def edit(self,name,f):
        s,m=scene(self.tmp,[[(A,A,None),(B,B,None)]]);p=s/f'scene_{name}.json';d=json.loads(p.read_text());f(d['0']);p.write_text(json.dumps(d));return s,m
    def test_missing_files(self):
        for i,(kind,code) in enumerate((('mask','no_outline'),('mask_visib','no_depth'))):s,m=scene(self.tmp,[[(A,A,None),(B,B,None)]],name=str(i));(s/kind/'000000_000000.png').unlink();r=look(s,m);self.assertEqual((r['decisions'][0,0],codes(r)),('HOLD',[code]));self.assertEqual(r['decisions'][0,1],'PASS')
    def test_abnormal_numbers_in_the_files_never_pass(self):
        """NaN and Infinity make a file unreadable (FAIL). Finite but absurd numbers cannot be judged."""
        for i,(name,f) in enumerate((('camera',lambda d:d['cam_K'].__setitem__(0,math.nan)),('camera',lambda d:d.__setitem__('depth_scale',math.inf)),('camera',lambda d:d['cam_K'].__setitem__(0,1e300)),('camera',lambda d:d['cam_K'].__setitem__(2,1e12)),('camera',lambda d:d.__setitem__('depth_scale',1e300)),('gt',lambda d:d[0]['cam_t_m2c'].__setitem__(2,math.nan)),('gt',lambda d:d[0]['cam_t_m2c'].__setitem__(2,1e300)),('gt',lambda d:d[0]['cam_R_m2c'].__setitem__(0,1e200)))):
            with self.subTest(i):
                t=self.tmp;self.tmp=t/str(i);self.tmp.mkdir()
                try:s,m=self.edit(name,f);r=look(s,m);self.assertIn(r['status'],('FAIL','INSUFFICIENT'));self.assertNotEqual(r['decisions'].get((0,0)),'PASS');self.assertIn(command('inspect',s,'--models',m,'--convention','minus-half-5mm','--backend','cpu','--out',self.tmp/'o'),(1,3))
                finally:self.tmp=t
    def test_object_that_reaches_the_camera(self):
        s,m=self.edit('gt',lambda d:d[0]['cam_t_m2c'].__setitem__(2,20.));r=look(s,m);self.assertNotEqual(r['decisions'][0,0],'PASS');self.assertTrue(codes(r))
    def test_solver_that_returns_nan(self):
        """Whatever goes wrong inside the measurement, the answer stays HOLD and the report is written."""
        real=engine.geometry.measure
        def broken(*a,**k):m,why=real(*a,**k);m.update(depth_score=math.nan,both_score=math.nan,sideways_worst=math.nan);return m,why
        s,m=scene(self.tmp,[[(A,A,None)]])
        with mock.patch.object(engine.geometry,'measure',broken):
            r=look(s,m);self.assertEqual((r['status'],codes(r)),('INSUFFICIENT',['not_finite','missing_value'])) ;self.assertEqual(command('inspect',s,'--models',m,'--convention','minus-half-5mm','--backend','cpu','--out',self.tmp/'o'),3)
        t=(self.tmp/'o/report.json').read_text();self.assertNotIn('NaN',t);self.assertIn('not a finite number',t)
if __name__=='__main__':unittest.main()
