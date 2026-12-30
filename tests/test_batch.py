"""Many scenes: overview, continuation, isolation of failures, and pages that are safe to open."""
import json,os,re,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'demo'),str(ROOT/'tests')]
from dotmoss_verify.hybrid import batch,view
from dotmoss_verify.mesh import load_ply
import quickstart as Q
ENV={**os.environ,'PYTHONUTF8':'1','PYTHONPATH':os.pathsep.join([str(ROOT/'src') if (ROOT/'src').is_dir() else '',os.environ.get('PYTHONPATH','')])}
class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.keep=tempfile.TemporaryDirectory();c.base=Path(c.keep.name);m=c.base/'models';m.mkdir();v,f=Q.bracket()
        (m/'obj_000001.ply').write_text(f'ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n'+''.join('%g %g %g\n'%q for q in v)+''.join('3 %d %d %d\n'%q for q in f))
        mesh=load_ply(m/'obj_000001.ply')
        for n,o in(('a/000000',None),('a/000001','pose_2mm_off'),('b & c/000000','stale_gt_info')):Q.write(c.base/'data'/n,mesh,(Q.BACK,Q.FRONT),o)
    @classmethod
    def tearDownClass(c):c.keep.cleanup()
    def setUp(self):self.t=tempfile.TemporaryDirectory(dir=self.base);self.addCleanup(self.t.cleanup);self.tmp=Path(self.t.name);self.data=self.tmp/'data';shutil.copytree(self.base/'data',self.data);self.out=self.tmp/'out'
    def args(self,*more,out=None):return [sys.executable,'-m','dotmoss_verify.cli','batch',str(self.data),'--models',str(self.base/'models'),'--convention','minus-half-5mm','--out',str(out or self.out),*more]
    def go(self,*more,out=None):r=subprocess.run(self.args(*more,out=out),env=ENV,capture_output=True,text=True,encoding='utf8');return r.returncode,r.stdout+r.stderr
    def total(self):return json.loads((self.out/'batch.json').read_text(encoding='utf8'))['total']
    def test_overview_names_every_scene_and_object(self):
        code,text=self.go();self.assertEqual(code,1,text);t=self.total();self.assertEqual((t['scenes'],t['objects'],t['complete']),(dict(FAIL=2,PASS=1),dict(PASS=4,REJECT=2),True))
        rows=(self.out/'objects.csv').read_text(encoding='utf8').splitlines();self.assertEqual(len(rows),3);self.assertTrue(rows[1].startswith('a/000001,0,1,REJECT,'));self.assertEqual(len((self.out/'scenes.csv').read_text().splitlines()),4)
        page=(self.out/'index.html').read_text(encoding='utf8');self.assertIn('b &amp; c/000000',page);self.assertIn('synthetic',page);self.assertFalse((self.out/'unfinished').exists())
        for n in re.findall(r'href="([^"]+)"',page):self.assertTrue((self.out/n.replace('&amp;','&')).exists(),n)
    def test_finished_scenes_are_kept_and_changed_ones_checked_again(self):
        self.go();stamp=lambda n:(self.out/'scenes'/n/'report.json').stat().st_mtime_ns;old={n:stamp(n) for n in('a/000000','a/000001')};p=self.data/'a/000001/scene_gt.json';d=json.loads(p.read_text());d['0'][1]['cam_t_m2c'][0]-=2;p.write_text(json.dumps(d))
        code,text=self.go();self.assertIn('2 finished before, 1 to check',text);self.assertEqual(stamp('a/000000'),old['a/000000']);self.assertNotEqual(stamp('a/000001'),old['a/000001']);self.assertEqual(self.total()['scenes'],dict(FAIL=1,PASS=2))
    def test_killed_run_continues_to_the_same_result(self):
        p=subprocess.Popen(self.args('--jobs','1'),env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
        for line in p.stdout:
            if line.startswith('[1/'):break
        p.kill();p.wait();p.stdout.close();code,text=self.go();self.assertEqual(code,1,text);self.assertRegex(text,r'[12] finished before');other=self.tmp/'other';self.go(out=other)
        for q in sorted(other.rglob('report.json')):self.assertEqual(q.read_bytes(),(self.out/q.relative_to(other)).read_bytes(),q)
    def test_failed_scene_is_an_error_and_is_tried_again(self):
        code,text=self.go('--timeout-min','0.0001');self.assertEqual(code,6,text);t=self.total();self.assertEqual((t['scenes'],t['objects'],t['complete']),(dict(ERROR=3),{},False));self.assertIn('stopped after',(self.out/'scenes.csv').read_text(encoding='utf8'))
        self.assertEqual(self.go()[0],1);self.assertEqual(self.total()['scenes'],dict(FAIL=2,PASS=1))
    def test_broken_files_cost_one_scene(self):
        (self.data/'a/000000/scene_gt.json').write_text('{"0": [');(self.data/'b & c/000000/depth/000000.png').write_bytes(b'\x89PNG broken');code,text=self.go();self.assertEqual(code,1,text);d=json.loads((self.out/'scenes/a/000000/report.json').read_text());self.assertEqual(d['status'],'FAIL');self.assertEqual(d['objects'],[])
        self.assertNotIn('PASS',self.total()['scenes']);self.assertEqual(self.total()['objects'].get('REJECT'),3)   # both objects of the picture whose depth file is broken
    def test_damaged_result_is_not_trusted(self):
        self.go();p=self.out/'scenes/a/000001/report.json';p.write_bytes(p.read_bytes().replace(b'REJECT',b'PASS'));_,text=self.go();self.assertIn('2 finished before',text);self.assertEqual(self.total()['objects'],dict(PASS=4,REJECT=2))
    def test_two_batches_do_not_share_a_folder(self):
        self.out.mkdir();(self.out/'settings.json').write_text('{}');held=batch.Lock(self.out/'batch.lock')
        try:code,text=self.go();self.assertEqual(code,2);self.assertIn('another batch',text)
        finally:held.release()
        code,text=self.go();self.assertEqual(code,2);self.assertIn('other settings',text)
    def test_wrong_folders_are_refused(self):
        self.assertEqual(self.go(out=self.data/'x')[0],2);full=self.tmp/'full';full.mkdir();(full/'mine.txt').write_text('x');code,text=self.go(out=full);self.assertEqual(code,2);self.assertEqual([p.name for p in full.iterdir()],['mine.txt'])
        shutil.rmtree(self.data);self.data.mkdir();code,text=self.go();self.assertEqual(code,2);self.assertIn('no scene found',text)
    def test_pictures_only_on_request(self):
        two=self.tmp/'two'
        for dest,flags in [(self.out,()),(two,('--pictures',))]:
            code,text=self.go(*flags,out=dest)
            self.assertEqual(code,1,text)
            total=json.loads((dest/'batch.json').read_bytes())['total']
            self.assertTrue(total['complete'],text)
            self.assertEqual(total['scenes'],{'FAIL':2,'PASS':1},text)
            page=dest/'scenes/a/000001/report.html'
            self.assertTrue(page.is_file(),text)
            if flags:self.assertIn('data:image/png',page.read_text(encoding='utf8'))
            else:self.assertNotIn('data:image',page.read_text(encoding='utf8'))
        self.assertEqual((two/'scenes/a/000001/report.json').read_bytes(),(self.out/'scenes/a/000001/report.json').read_bytes())
    def test_no_folder_of_this_computer_in_any_output(self):
        (self.data/'a/000000/rgb/000000.png').unlink();(self.data/'a/000001/depth/000000.png').unlink();code,text=self.go();self.assertEqual(code,1,text);mine=self.tmp.name.lower();home=Path.home().name.lower()
        for p in self.out.rglob('*'):
            if p.is_file() and p.name!='batch.lock':t=p.read_text(encoding='utf8').lower();self.assertNotIn(mine,t,p.name);self.assertNotRegex(t,r'users[\\\\/]+'+re.escape(home),p.name)
        self.assertNotIn(mine,text.lower());self.assertIn('000000.png',(self.out/'scenes/a/000000/summary.txt').read_text(encoding='utf8'))
        r=subprocess.run([sys.executable,'-m','dotmoss_verify.cli','check',str(self.data/'a/000000'),'--profile','minus-half-5mm','--out',str(self.tmp/'old')],env=ENV,capture_output=True,text=True,encoding='utf8');self.assertNotIn(mine,(self.tmp/'old/findings.jsonl').read_text(encoding='utf8').lower()+r.stdout+r.stderr)
    def test_pages_escape_names_and_load_nothing(self):
        r=dict(scene='<script>x</script>',status='ERROR',error='"<b>',seconds=1.,objects={},causes={},listed=[]);t=view.batch_page('<i>',[r],0,dict(convention='integer-5mm'));self.assertNotIn('<script',t);self.assertNotIn('<b>"',t);self.assertNotRegex(t,r'(src|href)="http');self.assertEqual(batch.cell('=1+1'),"'=1+1")
if __name__=='__main__':unittest.main()
