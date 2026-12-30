"""The statements of docs/USER_GUIDE.md that a reader will try out."""
import json,shutil,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from test_hybrid import A,command,scene
class Guide(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name);front=(12.,22.,440.);self.s,self.m=scene(self.tmp,[[(A,A,None),(front,front,None)]])
    def go(self,s,name):return command('inspect',s,'--models',self.m,'--convention','minus-half-5mm','--backend','cpu','--out',self.tmp/name)
    def copy(self,name):return Path(shutil.copytree(self.s,self.tmp/name))
    def edit(self,s,file,f):p=s/file;d=json.loads(p.read_text());f(d);p.write_text(json.dumps(d))
    def test_section_7(self):
        self.assertEqual(self.go(self.s,'o0'),0)
        s=self.copy('a');self.edit(s,'scene_gt.json',lambda d:d['0'][0]['cam_t_m2c'].__setitem__(0,d['0'][0]['cam_t_m2c'][0]+3));self.assertEqual(self.go(s,'o1'),1);self.assertEqual(json.loads((self.tmp/'o1/report.json').read_text())['objects'][0]['decision'],'REJECT')
        s=self.copy('b');self.edit(s,'scene_gt_info.json',lambda d:d['0'][1].__setitem__('px_count_visib',d['0'][1]['px_count_visib']+5));self.assertEqual(self.go(s,'o2'),1)
        s=self.copy('c');n='000000_000000.png';self.assertNotEqual((s/'mask'/n).read_bytes(),(s/'mask_visib'/n).read_bytes());shutil.copy(s/'mask'/n,s/'mask_visib'/n);self.assertEqual(self.go(s,'o3'),1)
    def test_input_is_not_changed_and_report_names_no_folder(self):
        state=lambda:{p.name:p.read_bytes() for p in self.s.rglob('*') if p.is_file()};a=state();self.go(self.s,'o');self.assertEqual(a,state())
        for p in (self.tmp/'o').iterdir():
            t=p.read_text(encoding='utf8')
            for x in (str(self.tmp),self.tmp.as_posix(),json.dumps(str(self.tmp))[1:-1]):self.assertNotIn(x,t)
    def test_wrong_argument_is_exit_code_2(self):
        with self.assertRaises(SystemExit) as e:command('inspect',self.s,'--convention','nonsense','--out',self.tmp/'x')
        self.assertEqual(e.exception.code,2)
    def test_named_conventions_exist(self):
        import re
        from dotmoss_verify.hybrid.convention import CONVENTIONS
        for f in ('README.md','docs/USER_GUIDE.md','docs/USER_GUIDE_KO.md'):
            for n in re.findall(r'`((?:minus-half|integer|blenderproc|exclusive)-[a-z0-9-]+)`',(ROOT/f).read_text(encoding='utf8')):self.assertIn(n,CONVENTIONS,f)
    def test_restriction_to_rendered_data_is_shown_everywhere(self):
        import contextlib,io
        from unittest import mock
        from dotmoss_verify import cli
        from dotmoss_verify.hybrid.view import WARNING
        self.assertIn('synthetic',WARNING);self.assertIn('real depth sensor',WARNING);self.go(self.s,'o');b=io.StringIO()
        with mock.patch.object(sys,'argv',['dotmoss-verify','--help']),contextlib.redirect_stdout(b),self.assertRaises(SystemExit):cli.main()
        self.assertIn(' '.join(WARNING.split()),' '.join(b.getvalue().split()))
        for n in('summary.txt','report.html'):self.assertIn(WARNING,(self.tmp/'o'/n).read_text(encoding='utf8'),n)
        for f,w in(('README.md','real camera data'),('docs/USER_GUIDE.md','real depth sensor'),('docs/USER_GUIDE_KO.md','실제 센서로 찍은 데이터에는 쓰지 않는다')):self.assertIn(w,(ROOT/f).read_text(encoding='utf8'),f)
if __name__=='__main__':unittest.main()
