"""Phase 8.1-A: what can be said about an object that others hide, and what cannot."""
import json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parent)]
from test_hybrid import A,B,H,K,R,W,alerts,bb,look,scene
from dotmoss_verify.hybrid import engine,occlusion
from dotmoss_verify.hybrid.geometry import shift_or
from dotmoss_verify.mesh import load_ply
from dotmoss_verify.raster import render
codes=lambda r,k=(0,0):[i['code'] for i in r['missing_evidence'][k]]
FRONT=(-30.,5.,420.)
def cad(models,t,room=0):
    k=K.copy();k[:2,2]+=room*np.array([W,H])-.5;s=2*room+1;return render(load_ply(models/'obj_000001.ply'),k,R,np.array(t,float),(s*W,s*H))
class Occlusion(unittest.TestCase):
    def setUp(self):d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name);self.n=0
    def make(self,objs,wrong=None,edit=None,noise=0,drop=(),info=None):
        """Correct scene. wrong: pose of object 0 in the label AND in its exported masks, visible by depth with 15 mm tolerance."""
        self.n+=1;s,m=scene(self.tmp,[[(t,t,None) for t in objs if abs(t[0])<200]],name=f's{self.n}')  # nothing to draw of an object outside the picture
        p=s/'depth/000000.png';d=np.array(Image.open(p)).astype(float)*.1
        if edit:d=edit(d)
        if noise:d=d+np.random.default_rng(self.n).normal(0,noise,d.shape)
        Image.fromarray(np.rint(np.clip(d,0,6000)*10).astype(np.uint16)).save(p);J=lambda n:json.loads((s/f'scene_{n}.json').read_text());g,i=J('gt'),J('gt_info');g['0']=[dict(g['0'][0]) for _ in objs];i['0']=[{} for _ in objs]
        for n in range(len(objs)):
            t=wrong if n==0 and wrong else objs[n];z=cad(m,t);mask=z>0;v=mask&(z<=d+15)
            for k,x in(('mask',mask),('mask_visib',v)):Image.fromarray(x.astype(np.uint8)*255).save(s/k/f'000000_{n:06d}.png')
            g['0'][n]['cam_t_m2c']=list(t);big=cad(m,t,1);a=int((big>0).sum());y,x=np.nonzero(big);i['0'][n]=dict(bbox_obj=[int(x.min())-W,int(y.min())-H,int(np.ptp(x)),int(np.ptp(y))] if v.any() else [-1]*4,bbox_visib=bb(v) if v.any() else [-1]*4,px_count_all=a,px_count_valid=int(mask.sum()),px_count_visib=int(v.sum()),visib_fract=int(v.sum())/a)
        if info:info(i['0'])
        for n in sorted(drop,reverse=True):del g['0'][n],i['0'][n]
        for n,x in(('gt',g),('gt_info',i)):(s/f'scene_{n}.json').write_text(json.dumps(x))
        for n in drop:
            for k in('mask','mask_visib'):(s/k/f'000000_{n:06d}.png').unlink()
        return s,m
    def test_hidden_object_stays_hold(self):
        cover=lambda d:np.where(shift_or(cad(self.tmp/'models',A)>0,9),400.,d)
        for wrong in(None,(-27.,5.,500.)):
            r=look(*self.make([A,B],wrong,cover));self.assertEqual(r['decisions'],{(0,0):'HOLD',(0,1):'PASS'});self.assertFalse(alerts(r))   # nothing shows this error, so nothing is claimed
    def test_solid_objects_are_not_seen_through(self):
        r=look(*self.make([A,B],(-30.,45.,500.)));self.assertEqual(r['decisions'],{(0,0):'REJECT',(0,1):'PASS'});self.assertGreater(r['measurements'][0,0]['through_share'],.1);self.assertEqual(r['measurements'][0,1]['through_share'],0)
    def test_label_behind_its_own_surface(self):
        for noise in(0,1.):
            far=tuple(np.array(A)*1.06);r=look(*self.make([A,B],far,noise=noise));m=r['measurements'][0,0];self.assertEqual(r['decisions'][0,0],'REJECT',m);self.assertGreater(m['ghost_share'],.7);self.assertEqual(m['depth_px'],0)
    def test_unlabelled_thing_in_front_is_no_ghost(self):
        """Another part without a label, close in front, in both depth and visible masks."""
        plate=lambda d:np.where(np.indices(d.shape)[1]<150,np.minimum(d,455.),d);turned=(-34.,12.,470.)
        for r in(look(*self.make([A,B],edit=plate)),look(*self.make([A,B,turned],drop=(2,)))):self.assertFalse(alerts(r),r['incidents']);self.assertLess(r['measurements'][0,0].get('ghost_share',0),.35)
    def test_unknown_masks_of_others_stop_the_ghost_test(self):
        s,m=self.make([A,B],tuple(np.array(A)*1.06));(s/'mask_visib/000000_000001.png').unlink();self.assertNotIn('ghost_share',look(s,m)['measurements'][0,0])
        self.assertIsNone(engine.claimed({0:None,1:np.ones((2,2),bool),2:None},1,(2,2)));self.assertTrue(engine.claimed({0:None,1:np.ones((2,2),bool)},0,(2,2)).all());self.assertFalse(engine.claimed({0:None},0,(2,2)).any())
    def spot(self,d,keep=12):
        z=cad(self.tmp/'models',A);y,x=np.nonzero(z>0);o=np.argsort((y-np.median(y))**2+(x-np.median(x))**2)[:keep];h=np.where(z>0,380.,d);h[y[o],x[o]]=d[y[o],x[o]];return h
    def test_few_visible_pixels(self):
        for noise in(0,1.5):
            r=look(*self.make([A,B],None,self.spot,noise));m=r['measurements'][0,0];self.assertEqual((r['decisions'][0,0],m['depth_px']),('HOLD',12));self.assertLess(m['few_z'],3)
            r=look(*self.make([A,B],(-30.,5.,512.) if noise else (-30.,5.,506.),self.spot,noise));self.assertEqual(r['decisions'][0,0],'REJECT',r['measurements'][0,0])
    def test_mask_alone_is_no_proof(self):
        """A flat strip shows no sideways error. The full mask has the label as its source, so it does not count as a witness."""
        def strip(d):
            z=cad(self.tmp/'models',A);gy,gx=np.gradient(np.where(z>0,1e6/np.where(z>0,z,1),np.nan));flat=np.nan_to_num(np.round(gx,2)+100*np.round(gy,2),nan=1e6)  # 1/z is linear on a plane
            v,n=np.unique(flat[flat<1e6],return_counts=True);face=abs(flat-v[n.argmax()])<1e-6;k=1
            while (~shift_or(~face,k+1)).any():k+=1
            y,x=np.argwhere(~shift_or(~face,k))[0];o=np.zeros_like(face);o[y-min(k,7):y+min(k,7)+1,x-min(k,7):x+min(k,7)+1]=True;return np.where((z>0)&~o,380.,d)
        r=look(*self.make([A,B],None,strip));m=r['measurements'][0,0];self.assertEqual((r['decisions'][0,0],codes(r)),('HOLD',['mask_only']),m);self.assertGreater(m['depth_finds_sideways_mm'],engine.BLIND_MM);self.assertLess(m['finds_sideways_mm'],engine.BLIND_MM);self.assertEqual(r['decisions'][0,1],'PASS')
    def test_noise_is_not_taken_from_edges_of_other_things(self):
        z=np.zeros((60,60));z[10:50,10:50]=500.;d=np.random.default_rng(0).normal(900,2.,(60,60));self.assertAlmostEqual(occlusion.picture_noise(d)[0],2.,delta=.3);self.assertAlmostEqual(occlusion.picture_noise(d)[1],1.,delta=.5)
        self.assertAlmostEqual(occlusion.picture_noise(np.kron(np.random.default_rng(0).normal(900,2.,(40,40)),np.ones((3,3))))[0],2.,delta=.4);self.assertGreater(occlusion.picture_noise(np.kron(np.random.default_rng(0).normal(900,2.,(40,40)),np.ones((3,3))))[1],4);self.assertIsNone(occlusion.picture_noise(np.zeros((60,60))))
    def test_noise_of_a_near_occluder_does_not_promise_too_much(self):
        d=np.random.default_rng(0).normal(800,2.,(60,60));z=np.zeros((60,60));z[20:40,20:40]=1600.;self.assertAlmostEqual(occlusion.noise_around(z,d,None)[0],8.,delta=1.2)
        d[:,30:]=np.random.default_rng(1).normal(1650,5.,(60,30));self.assertAlmostEqual(occlusion.noise_around(z,d,None)[0],5.,delta=1.)   # enough pixels at its own distance
    def test_background_without_a_measurement_is_not_noise_free(self):
        """BlenderProc writes 65535 where nothing is, other exporters one far value. Neither says how noisy the object is."""
        for name,value in(('largest',6553.5),('far',4000.)):
            s,m=self.make([A,B],noise=3.);p=s/'depth/000000.png';d=np.array(Image.open(p)).astype(float)*.1;z=np.maximum(cad(m,A),cad(m,B));rng=np.random.default_rng(5);o=np.where(z>0,d,value);Image.fromarray(np.rint(np.clip(o,0,6553.5)*10).astype(np.uint16)).save(p)
            r=look(s,m);self.assertFalse(alerts(r),(name,r['incidents']));self.assertNotIn('jumps_mm',r['measurements'][0,0]);self.assertGreater(r['measurements'][0,0]['picture_noise_mm'],1.)
    def test_mask_of_a_visible_object_may_be_an_observation(self):
        """The new HOLD needs hidden mask pixels. With nothing hidden the decision is that of 8.0, however little depth says."""
        s,m=self.make([A,B]);p=s/'depth/000000.png';d=np.array(Image.open(p)).astype(float);Image.fromarray(np.rint(d+np.random.default_rng(3).normal(0,140,d.shape)).astype(np.uint16)).save(p);r=look(s,m);q=r['measurements'][0,0];self.assertLess(q['mask_hidden_share'],.1);self.assertNotIn('mask_only',codes(r));self.assertFalse(alerts(r))
    def test_count_of_an_object_outside_the_picture(self):
        gone,near=(-270.,5.,500.),(-262.,5.,500.)
        r=look(*self.make([gone,B]));self.assertEqual((r['decisions'][0,0],alerts(r)),('HOLD',[]))
        def other(i):i[0]['px_count_all']+=40;i[0]['visib_fract']=0.
        r=look(*self.make([gone,B],info=other));self.assertEqual(r['decisions'],{(0,0):'REJECT',(0,1):'PASS'});self.assertIn('px_count_all',[e['check'] for i in alerts(r) for e in i['evidence']])
        def small(i):i[0]['px_count_all']+=4
        def inside(i):i[0].update(px_count_all=0)
        for f in(small,inside):self.assertFalse(alerts(look(*self.make([gone,B],info=f))),f.__name__)
        self.assertFalse(alerts(look(*self.make([gone,B],info=other,drop=(1,)))))   # no other object shows how exact this exporter counts
if __name__=='__main__':unittest.main()
