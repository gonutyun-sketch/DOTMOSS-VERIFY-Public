"""Hybrid engine: layers stay separate, one error gives one incident, nothing unchecked is silent."""
import builtins,contextlib,importlib.util,io,json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dotmoss_verify import cli
from dotmoss_verify.hybrid import backends,engine,geometry,incidents
from dotmoss_verify.hybrid.convention import CONVENTIONS
from dotmoss_verify.mesh import Mesh,load_ply
from dotmoss_verify.raster import render
K=np.array([[420.,0,160.3],[0,420.,119.6],[0,0,1]]);W,H=320,240
R=np.array([[.8,-.36,.48],[.6,.48,-.64],[0,.8,.6]])
embree=unittest.skipUnless(importlib.util.find_spec('embreex'),'optional embreex not installed')
def solid():
    """An L-shaped block without symmetry, mm."""
    p=[(-40,-25),(45,-25),(45,0),(5,0),(5,30),(-40,30)];v=[(x,y,z) for z in (-12,14) for x,y in p]
    f=[(0,2,1),(0,3,2),(0,4,3),(0,5,4),(6,7,8),(6,8,9),(6,9,10),(6,10,11)]
    for i in range(6):j=(i+1)%6;f+=[(i,j,6+j),(i,6+j,6+i)]
    return np.array(v,float),np.array(f)
def ply(path,v,f):
    path.write_text(f'ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n'+''.join('%r %r %r\n'%tuple(map(float,q)) for q in v)+''.join('3 %d %d %d\n'%tuple(q) for q in f))
def bb(m,add=0):
    y,x=np.nonzero(m);return [int(x.min()),int(y.min()),int(np.ptp(x))+add,int(np.ptp(y))+add]
def scene(tmp,frames,rule=(-.5,-.5),name='s'):
    """frames: list of object lists, each object = (t true, t written, edit(mask, visible) or None)."""
    models=tmp/'models';models.mkdir(exist_ok=True);v,f=solid();ply(models/'obj_000001.ply',v,f);mesh=load_ply(models/'obj_000001.ply')
    s=tmp/name
    for n in ('rgb','depth','mask','mask_visib'):(s/n).mkdir(parents=True)
    cam,gt,info={},{},{}
    for im,objs in enumerate(frames):
        km,kd=K.copy(),K.copy();km[:2,2]+=rule[0];kd[:2,2]+=rule[1]
        zm=[render(mesh,km,R,np.array(t,float),(W,H)) for t,_,_ in objs];zd=[render(mesh,kd,R,np.array(t,float),(W,H)) for t,_,_ in objs]
        near=np.min([np.where(z>0,z,np.inf) for z in zd],0);nearm=np.min([np.where(z>0,z,np.inf) for z in zm],0);depth=np.where(np.isfinite(near),near,max(900,max(q[0][2] for q in objs)+400))  # the wall is behind every object
        Image.fromarray(np.rint(depth*10).astype(np.uint16)).save(s/f'depth/{im:06d}.png');Image.fromarray(np.random.default_rng(im).integers(0,255,(H,W,3),dtype=np.uint8)).save(s/f'rgb/{im:06d}.png')
        cam[im]=dict(cam_K=K.ravel().tolist(),depth_scale=.1);gt[im],info[im]=[],[]
        for i,((t,written,edit),z) in enumerate(zip(objs,zm)):
            m=z>0;q=m&(z<=nearm+1e-6)
            if edit:m,q=edit(m,q)
            for d,x in (('mask',m),('mask_visib',q)):Image.fromarray(x.astype(np.uint8)*255).save(s/d/f'{im:06d}_{i:06d}.png')
            gt[im].append(dict(cam_R_m2c=R.ravel().tolist(),cam_t_m2c=list(map(float,written)),obj_id=1))
            info[im].append(dict(bbox_obj=bb(m),bbox_visib=bb(q),px_count_all=int(m.sum()),px_count_valid=int(m.sum()),px_count_visib=int(q.sum()),visib_fract=int(q.sum())/int(m.sum())))
    for n,x in (('camera',cam),('gt',gt),('gt_info',info)):(s/f'scene_{n}.json').write_text(json.dumps(x))
    return s,models
A,B=(-30.,5.,500.),(60.,-20.,560.)
off=lambda t,dx:(t[0]+dx,t[1],t[2])
alerts=lambda r,level='defect':[i for i in r['incidents'] if i['level']==level]
def look(s,m,c='minus-half-5mm',**k):return engine.inspect(s,m,c,k.pop('backend','cpu'),**k)[0]

def command(*a):
    with mock.patch.object(sys,'argv',['dotmoss-verify',*map(str,a)]),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):return cli.main()


def observe_workers(batch, *, before=None, after=None):
    """Intercept batch's worker launch only. Git revision lookup keeps real Popen."""
    import subprocess
    from types import SimpleNamespace

    def launch(cmd, **options):
        if cmd != [sys.executable, "-m", "dotmoss_verify.hybrid.worker"]:
            return subprocess.Popen(cmd, **options)
        if before:
            before()
        proc = subprocess.Popen(cmd, **options)
        try:
            if after:
                after(proc)
        except BaseException:
            # batch has not received the child yet. Release its log handle on Windows.
            proc.kill()
            proc.wait()
            proc.stdin.close()
            raise
        return proc

    local = SimpleNamespace(**(vars(subprocess) | {"Popen": launch}))
    return mock.patch.object(batch, "subprocess", local)


class Hybrid(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name)
    def test_limits_file_is_calibrated(self):
        assert set(incidents.LIMITS)==set(incidents.METRICS)
    def test_correct_scene_passes(self):
        r=look(*scene(self.tmp,[[(A,A,None),(B,B,None)]]));assert r['status']=='PASS' and not alerts(r) and set(r['decisions'].values())=={'PASS'}
    def test_pose_shift_is_one_incident_with_size(self):
        r=look(*scene(self.tmp,[[(A,off(A,4),None),(B,B,None)]]));a=alerts(r)
        assert r['status']=='FAIL' and len(a)==1 and a[0]['cause']=='pose' and a[0]['objects']==[(0,0)] and r['decisions'][0,1]=='PASS'
        assert 3.6<r['measurements'][0,0]['pose_mm']<4.4 and a[0]['findings_merged']==len(a[0]['evidence'])>=2
    def test_same_error_everywhere_is_one_scene_incident(self):
        r=look(*scene(self.tmp,[[(A,off(A,5),None),(B,off(B,5),None)],[(A,off(A,5),None),(B,off(B,5),None)]]))
        a=alerts(r);assert len(a)==1 and a[0]['scope']=='scene' and len(a[0]['objects'])==4
    def test_single_object_frames_merge_with_full_frames(self):
        r=look(*scene(self.tmp,[[(A,off(A,5),None),(B,off(B,5),None)],[(A,off(A,5),None)]]));a=alerts(r)
        assert len(a)==1 and a[0]['scope']=='scene' and len(a[0]['objects'])==3
    def test_other_pixel_rule_is_review_not_defect(self):
        s=scene(self.tmp,[[(A,A,None),(B,B,None)]],rule=(-.5,0.));r=look(*s)
        good=look(*s,c='blenderproc-pyrender-5mm');assert good['status']=='PASS'
        assert r['status'] in ('PASS','REVIEW') and not alerts(r)
    def test_wrong_rule_with_real_defect_stays_defect(self):
        r=look(*scene(self.tmp,[[(A,off(A,6),None),(B,B,None)]]),c='integer-5mm');assert r['decisions'][0,0]=='REJECT'
    def test_box_convention_is_review(self):
        s,m=scene(self.tmp,[[(A,A,None),(B,B,None)]]);p=s/'scene_gt_info.json';d=json.loads(p.read_text())
        for i in d['0']:
            for k in ('bbox_obj','bbox_visib'):i[k][2]+=1;i[k][3]+=1
        p.write_text(json.dumps(d));r=look(s,m);assert r['status']=='REVIEW' and [i['cause'] for i in r['incidents']]==['box_convention']
        assert look(s,m,'minus-half-5mm-pixel-count')['status']=='PASS'
        d['0'][0]['bbox_obj'][0]+=9;p.write_text(json.dumps(d));assert look(s,m)['status']=='FAIL'
    def test_mask_defect_and_label_defect_become_one_incident(self):
        def spill(m,q):q=q.copy();q[5:40,5:60]=True;return m,q
        s,m=scene(self.tmp,[[(A,A,spill)]]);r=look(s,m);a=alerts(r);assert r['status']=='FAIL' and len(a)==1 and {e['layer'] for e in a[0]['evidence']}>={'structure'}
    def test_missing_cad_is_said_and_never_pass(self):
        s,m=scene(self.tmp,[[(A,A,None)]]);(m/'obj_000001.ply').unlink();r=look(s,m)
        assert r['status']=='INSUFFICIENT' and r['decisions'][0,0]=='HOLD' and any('file missing' in n['reason'] for n in r['not_checked'])
        assert look(s,None)['status']=='INSUFFICIENT'
    def test_missing_depth_is_said(self):
        s,m=scene(self.tmp,[[(A,A,None)]]);d=json.loads((s/'scene_camera.json').read_text());del d['0']['depth_scale'];(s/'scene_camera.json').write_text(json.dumps(d))
        r=look(s,m);assert r['decisions'][0,0]!='PASS' and any(n['layer']=='geometry' and n['item']=='depth' for n in r['not_checked'])
    def test_shared_pixels_do_not_blame_the_pose(self):
        front=(-20.,5.,440.)
        def greedy(m,q):return m,m
        r=look(*scene(self.tmp,[[(A,A,greedy),(front,front,None)]]));assert r['measurements'][0,0]['pose_mm']<incidents.LIMITS['pose_mm'] and r['measurements'][0,0]['shared_px']>0
    def test_object_at_border(self):
        t=(-200.,120.,500.);s,m=scene(self.tmp,[[(t,t,None)]]);r=look(s,m);a=alerts(r)
        # The helper counts pixels inside the image only. BOP counts the whole object, and masks alone cannot show that.
        assert [i['cause'] for i in a]==['metadata'] and r['status']=='FAIL'
        k=K.copy();k[:2,2]-=.5;_,n,b=backends.Cpu().depth(load_ply(m/'obj_000001.ply'),k,R,np.array(t),(W,H));p=s/'scene_gt_info.json';d=json.loads(p.read_text())
        d['0'][0].update(px_count_all=n,bbox_obj=b,visib_fract=d['0'][0]['px_count_visib']/n);p.write_text(json.dumps(d));r=look(s,m);assert not alerts(r) and r['status']=='PASS'
    def test_visibility_causes_add_up(self):
        s,m=scene(self.tmp,[[(A,A,None),((-20.,5.,440.),(-20.,5.,440.),None)]]);r=look(s,m)
        for x in r['measurements'].values():assert sum(x['visible_causes'].values())==x['visible_diff_px']
    def test_auto_falls_back_without_embreex(self):
        real=builtins.__import__
        def fake(n,*a,**k):
            if n.startswith('embreex'):raise ImportError('blocked')
            return real(n,*a,**k)
        
        with mock.patch.object(builtins,'__import__',fake):
            be,note=backends.select('auto');assert be.name=='cpu' and 'not available' in note
            with self.assertRaisesRegex(ValueError,'embree is not available'):backends.select('embree')
    @embree
    def test_backends_agree(self):
        s,m=scene(self.tmp,[[(A,off(A,3),None),(B,B,None)]]);a,b=look(s,m),look(s,m,backend='embree');assert a['decisions']==b['decisions']
        for k in a['measurements']:assert abs(a['measurements'][k]['pose_mm']-b['measurements'][k]['pose_mm'])<.02 and a['measurements'][k]['iou']==b['measurements'][k]['iou']
    @embree
    def test_embree_near_plane_uses_exact_path(self):
        v,f=solid();mesh=Mesh(v,f);t=np.array([0,0,20.]);a=backends.Cpu().depth(mesh,K,R,t,(64,48))[0];b=backends.Embree().depth(mesh,K,R,t,(64,48))[0];assert np.array_equal(a,b)
    def test_cpu_backend_equals_core_rasterizer(self):
        v,f=solid();mesh=Mesh(v,f);z,n,box=backends.Cpu().depth(mesh,K,R,np.array(A),(W,H));ref=render(mesh,K,R,np.array(A),(W,H));assert np.array_equal(z>0,ref>0) and np.allclose(z,ref) and n==(ref>0).sum()
    def test_command_writes_report_and_exit_codes(self):
        s,m=scene(self.tmp,[[(A,off(A,5),None),(B,B,None)]])
        go=lambda *a:command('inspect',s,*a)
        assert go('--out',self.tmp/'o','--convention','minus-half-5mm','--models',m,'--backend','cpu')==1
        d=json.loads((self.tmp/'o/report.json').read_bytes());assert d['status']=='FAIL' and d['objects'][0]['decision']=='REJECT' and d['incidents'][0]['objects']==[dict(image=0,object=0)] and d['inputs_sha256'] and d['limits']==incidents.LIMITS
        text=(self.tmp/'o/summary.txt').read_text();assert '1 incidents from' in text and str(self.tmp) not in text
        assert go('--out',self.tmp/'p','--convention','minus-half-5mm')==3
        with self.assertRaises(SystemExit):go('--out',s/'x','--convention','minus-half-5mm')
        with self.assertRaises(SystemExit):go('--out',self.tmp/'q')
    def test_check_command_is_untouched(self):
        s,m=scene(self.tmp,[[(A,A,None)]]);assert command('check',s,'--out',self.tmp/'c','--profile','minus-half-5mm','--models',m)==3
        d=json.loads((self.tmp/'c/manifest.json').read_text());assert d['errors']==0 and 'hybrid' not in json.dumps(d['config'])
if __name__=='__main__':unittest.main()
