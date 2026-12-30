"""Version 0.8: exact masks, rules of a whole scene, one read per file, reusable workers."""
import contextlib,hashlib,io,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_hybrid import observe_workers,A,B,CONVENTIONS,alerts,engine,incidents,load_ply,look,off,scene,solid
from dotmoss_verify import cli,mesh,model
from dotmoss_verify.hybrid import batch,evidence
BP='blenderproc-pyrender';BASE=CONVENTIONS[BP]
class Base(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.tmp=Path(t.name)
class Sampling(Base):
    def driver(self,frames,at=(2,-6),name='s'):
        """Masks as a multisample renderer writes them: samples at a fixed place inside the pixel."""
        return scene(self.tmp,frames,(np.array([-.5+at[0]/16,-.5+at[1]/16]),0.),name)
    def test_position_is_found_and_masks_are_then_exact(self):
        for at in((2,-6),(6,2),(4,4),(-7,-1)):
            r=look(*self.driver([[(A,A,None),(B,B,None)]],at,f'{at}'),BP);self.assertEqual((r['status'],tuple(r['convention']['sample']),r['convention']['sample_seen']),('PASS',at,True));self.assertTrue(all(m['mask_differs']<.02 for m in r['measurements'].values()))
    def test_half_a_mm_is_found_beside_a_correct_object(self):
        r=look(*self.driver([[(A,off(A,.6),None),(B,B,None)]]),BP);self.assertEqual(r['decisions'],{(0,0):'REJECT',(0,1):'PASS'})
    def test_unknown_position_is_a_question_not_a_defect(self):
        """1/16 px beside every known position: no object confirms it and a shift explains it."""
        r=look(*self.driver([[(A,A,None)]],(-3,0)),BP);self.assertFalse(alerts(r));self.assertIn(r['status'],('PASS','REVIEW'))
    def test_two_objects_confirm_an_unlisted_position(self):
        for at in((3,3),(-3,0)):r=look(*self.driver([[(A,A,None),(B,B,None)]],at,f'{at}'),BP);self.assertEqual((r['status'],r['convention']['sample_seen']),('PASS',True),at)
    def test_sampled_convention_keeps_its_declared_rule(self):
        c=engine.sampled(BASE,(2,-6));self.assertEqual(c.rule,BASE.rule);self.assertEqual(c.sampling_slack_px,0)
class DepthRule(Base):
    def test_corner_depth_declared_as_blenderproc(self):
        r=look(*scene(self.tmp,[[(A,A,None),(B,B,None)]]),BP);self.assertEqual(r['status'],'REVIEW');i=alerts(r,'convention')[0];self.assertEqual(i['fits'],['corner-based K']);self.assertAlmostEqual(i['evidence'][0]['value'],1,delta=.1)
    def test_right_declaration_is_silent(self):
        self.assertEqual(look(*scene(self.tmp,[[(A,A,None),(B,B,None)]]))['status'],'PASS');self.assertEqual(look(*scene(self.tmp,[[(A,A,None),(B,B,None)]],(-.5,0.),'b'),BP)['status'],'PASS')
    def test_one_wrong_pose_is_not_a_rule(self):
        r=look(*scene(self.tmp,[[(A,off(A,1),None),(B,B,None)]]));self.assertFalse(alerts(r,'convention'));self.assertEqual(r['decisions'][0,1],'PASS')
class Evidence(unittest.TestCase):
    def test_depth_and_mask_evidence_add(self):
        """Neither alone is enough. An unconfirmed sample position takes the mask out of the sum."""
        c=CONVENTIONS['minus-half-5mm'];m=dict(depth_score=2.7,refit_z=2.1,refit_gain=.25,joint_score=float(np.hypot(2.7,2.1)));self.assertEqual([e['check'] for e in incidents.exceeded(m,c,1)],['joint_score'])
        self.assertFalse(incidents.exceeded(m,engine.sampled(BASE,(2,-6),False),1));self.assertFalse(incidents.exceeded(dict(m,joint_score=3.2),c,1))
    def test_a_large_share_of_few_pixels_is_no_evidence(self):
        c=CONVENTIONS['minus-half-5mm'];self.assertFalse(incidents.exceeded(dict(refit_gain=.6,refit_z=1.),c,1));self.assertTrue(incidents.exceeded(dict(refit_gain=.6,refit_z=1.8),c,1))
    def test_half_float_steps_are_seen(self):
        z=np.random.default_rng(1).uniform(600,640,4000);self.assertEqual(evidence.depth_step(np.floor(z*2)/2,.1),.5);self.assertEqual(evidence.depth_step(np.rint(z*10)/10,.1),0)
    def test_an_error_along_the_view_needs_more_than_a_rounding(self):
        cov=np.eye(6)*1e-6;self.assertLess(evidence.score(np.array([0,0,0,0,0,.3]),cov),1.5);self.assertGreater(evidence.score(np.array([0,0,0,.3,0,0]),cov),2)
class Reading(Base):
    def test_broken_info_entry_costs_one_object(self):
        s,m=scene(self.tmp,[[(A,A,None),(B,B,None)]]);p=s/'scene_gt_info.json';d=json.loads(p.read_text());d['0'][0]['visib_fract']='x';p.write_text(json.dumps(d));r=look(s,m);self.assertEqual(r['decisions'],{(0,0):'REJECT',(0,1):'PASS'})
    def test_hash_belongs_to_the_decoded_bytes(self):
        s,m=scene(self.tmp,[[(A,A,None)]]);p=s/'mask/000000_000000.png';a=model.Audit(s,model.PROFILES['bop-pbr-2020']);data=a.fetch(p);self.assertEqual(a.hashes['mask/000000_000000.png'],hashlib.sha256(p.read_bytes()).hexdigest());self.assertEqual(data,p.read_bytes())
    def test_changed_cad_is_parsed_again(self):
        s,m=scene(self.tmp,[[(A,A,None)]]);p=m/'obj_000001.ply';a=model.Audit(s,model.PROFILES['bop-pbr-2020']);x=a.mesh(p);self.assertIs(a.mesh(p),x);p.write_bytes(p.read_bytes().replace(b'45.0',b'46.0'));y=a.mesh(p);self.assertIsNot(y,x);self.assertEqual(y.vertices.max(),46)
    def test_fast_and_slow_ply_reading_agree(self):
        """Same mesh or the same message, also for damaged files."""
        v,f=solid();head='ply\nformat ascii 1.0\nelement vertex 12\nproperty float x\nproperty float y\nproperty float z\nelement face 20\nproperty list uchar int vertex_indices\nend_header\n';rows=['%g %g %g'%tuple(q) for q in v]+['3 %d %d %d'%tuple(q) for q in f];p=self.tmp/'a.ply'
        def both(text):
            out=[]
            p.write_bytes(text)
            for fast in(True,False):
                with(contextlib.nullcontext() if fast else mock.patch.object(mesh,'at_once',lambda *a:None)):
                    try:m=load_ply(p);out.append((m.vertices.tolist(),m.faces.tolist(),m.vertices.dtype,m.faces.dtype))
                    except ValueError as e:out.append(str(e))
            self.assertEqual(*out);return out[0]
        self.assertEqual(len(both((head+'\n'.join(rows)+'\n').encode())[1]),20)
        for i,line in((0,'nan 0 0'),(3,'1 2'),(3,''),(5,'1 2 x'),(14,'4 0 1 2'),(15,'3 0 1 99'),(15,'3 0 1 -1'),(16,'3 0 1 1.5'),(16,'3 0 1'),(16,'3 0 1 2 3'),(2,'# 1 2')):
            q=list(rows);q[i]=line;self.assertIsInstance(both((head+'\n'.join(q)+'\n').encode()),str,(i,line))
        self.assertIsInstance(both((head+'\n'.join(rows[:-2])).encode()),str);both((head+'\r\n'.join(rows)+'\r\n').encode())
class Search(Base):
    def test_the_search_ends(self):
        """A mask no pose can explain: the number of renderings stays bounded."""
        s,m=scene(self.tmp,[[(A,A,lambda a,b:(a&(np.indices(a.shape).sum(0)%7>0),b))]]);n=[0];real=engine.backends.Cpu.at_pixels
        def count(*a):n[0]+=1;return real(*a)
        with mock.patch.object(engine.backends.Cpu,'at_pixels',count):look(s,m)
        self.assertLess(n[0],1000)
class Workers(Base):
    def run_batch(self,data,models,out,*more):
        b=io.StringIO()
        with mock.patch.object(sys,'argv',['dotmoss-verify','batch',str(data),'--models',str(models),'--out',str(out),'--convention','minus-half-5mm','--backend','cpu',*more]),contextlib.redirect_stdout(b),contextlib.redirect_stderr(b):
            try:code=cli.main()
            except SystemExit as e:code=e.code
        return code,b.getvalue()
    def make(self,n):
        for i in range(n):_,m=scene(self.tmp,[[(A,off(A,3*(i%2)),None)]],name=f'data/{i:06d}')
        return self.tmp/'data',m
    def test_reused_worker_gives_the_result_of_a_fresh_one(self):
        d,m=self.make(3);started=[]
        with observe_workers(batch, after=started.append):
            # Exercise an unrelated process even outside a checkout.
            subprocess.check_call([sys.executable, '-c', 'pass'])
            self.assertEqual(started, [])
            self.assertEqual(self.run_batch(d,m,self.tmp/'one','--jobs','1')[0], 1)
            n=len(started)
            with mock.patch.object(batch,'RENEW',1):
                self.assertEqual(self.run_batch(d,m,self.tmp/'many','--jobs','1')[0], 1)
        self.assertEqual((n,len(started)-n),(1,3))
        for i in range(3):self.assertEqual(*((self.tmp/o/f'scenes/{i:06d}/report.json').read_bytes() for o in('one','many')))
    def test_dead_worker_costs_one_scene(self):
        d,m=self.make(3);first=[True]
        def stop_first(p):
            if first[0]:first[0]=False;p.kill();p.wait()
        with observe_workers(batch, after=stop_first):
            code,text=self.run_batch(d,m,self.tmp/'o','--jobs','1')
        self.assertEqual(code,6,text);self.assertEqual(json.loads((self.tmp/'o/batch.json').read_text())['total']['scenes'],dict(ERROR=1,FAIL=1,PASS=1));self.assertEqual(self.run_batch(d,m,self.tmp/'o')[0],1)
    def test_changed_copy_of_the_cad_is_noticed(self):
        """The copy is private, but a result must never rest on trust in that."""
        d,m=self.make(1);out=self.tmp/'o'
        def change_copy():
            for p in(out/'unfinished').glob('*-cad/*.ply'):p.write_bytes(p.read_bytes().replace(b'45.0',b'46.0'))
        with observe_workers(batch, before=change_copy):code,text=self.run_batch(d,m,out)
        self.assertEqual(code,6,text);self.assertIn('private copy',text);self.assertFalse((out/'scenes/000000/done.json').exists())
if __name__=='__main__':unittest.main()
