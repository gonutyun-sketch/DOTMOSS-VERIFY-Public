"""The distributable part must stay free of GPL-bound imports, research data and personal paths."""
import ast,re,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ALLOWED={'numpy','PIL','embreex','dotmoss_verify','bench','test_hybrid','test_refit','test_missing','quickstart','msvcrt','fcntl','shutil'}|set(sys.stdlib_module_names)
def sources():
    # In the wheel-only test directory there is deliberately no src tree.
    if (ROOT/'src').is_dir():
        return sorted((ROOT/'src').rglob('*.py'))
    import dotmoss_verify
    return sorted(Path(dotmoss_verify.__file__).parent.rglob('*.py'))
def files():return [*sources(),ROOT/'demo/quickstart.py',*sorted((ROOT/'examples').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]
OWN={'README.md','README_KO.md','LICENSE','LICENSE-PENDING.md','NOTICE','THIRD_PARTY_NOTICES.md','CONTRIBUTING.md','SECURITY.md','CHANGELOG.md','pyproject.toml','requirements.lock','SHA256SUMS.txt','.gitignore'}
class Boundary(unittest.TestCase):
    def test_only_known_imports(self):
        for p in files():
            for n in ast.walk(ast.parse(p.read_text(encoding='utf8'))):
                names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module] if isinstance(n,ast.ImportFrom) and not n.level else []
                for m in names:self.assertIn(m.split('.')[0],ALLOWED,f'{p.name}: {m}')
    def test_embreex_is_imported_in_one_place_and_optional(self):
        import dotmoss_verify
        root = ROOT/'src' if (ROOT/'src').is_dir() else Path(dotmoss_verify.__file__).parent.parent
        users=['src/'+p.relative_to(root).as_posix() for p in sources() if re.search(r'^\s*(from|import) embreex',p.read_text(encoding='utf8'),re.M)];self.assertEqual(users,['src/dotmoss_verify/hybrid/backends.py'])
        t=(ROOT/'pyproject.toml').read_text(encoding='utf8') if (ROOT/'pyproject.toml').exists() else '';deps=re.search(r'^dependencies = (.*)$',t,re.M)
        if deps:self.assertNotIn('embreex',deps[1]);self.assertIn('embree = ["embreex',t)
    def test_no_personal_paths(self):
        bad=re.compile(r'[A-Za-z]:[\\/]+Users[\\/]|/home/[a-z]|/Users/[a-z]|@gmail|@naver')
        for p in [*files(),*(ROOT/'docs').glob('*.md'),*(ROOT/f for f in sorted(OWN)),*(ROOT/'.github').rglob('*.*'),*(ROOT/'examples').glob('*.md')]:
            if p.is_file() and p.name!='test_boundary.py':self.assertIsNone(bad.search(p.read_text(encoding='utf8')),p.name)
    def test_no_foreign_data(self):
        """No CAD, photo, archive or binary: every shipped file is text that somebody can read."""
        for p in ROOT.rglob('*'):
            parts=set(p.relative_to(ROOT).parts)
            if not p.is_file() or parts&{'.venv','build','__pycache__','.git'} or any(x.endswith('.egg-info') for x in parts):continue
            if p.parent==ROOT and p.name not in OWN:continue   # the tester's own files
            if p.relative_to(ROOT).parts[0] in {'src','tests','docs','demo','bench','examples','LICENSES','.github'} or p.name in OWN:self.assertIn(p.suffix,{'.py','.md','.json','.jsonl','.toml','.yml','.txt','.lock',''},p.name);p.read_bytes().decode('utf8')
if __name__=='__main__':unittest.main()
