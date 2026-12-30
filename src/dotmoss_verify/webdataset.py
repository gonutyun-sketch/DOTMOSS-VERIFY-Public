"""Strict BOP WebDataset reader. No correction, no inferred annotations."""
import io
import json
import re
import tarfile
import numpy as np
from PIL import Image

MEMBERS=('camera.json','gt.json','gt_info.json','mask.json','mask_visib.json','depth.png','rgb.jpg')

def check(value,msg):
    if not value: raise ValueError(msg)

def unique(pairs):
    out=dict(pairs)
    check(len(out)==len(pairs),'duplicate JSON key')
    return out

def load(data):
    return json.loads(data,object_pairs_hook=unique)

def read_tar(stream,keys):
    """Read a complete TAR or a frame-aligned segment with two terminal zero blocks.
    Selected samples must be contiguous by key. Never extract filesystem paths.
    """
    want=set(keys)
    check(len(want)==len(keys) and all(re.fullmatch(r'[0-9]{6}_[0-9]{6}',k) for k in keys),'invalid key')
    records={k:{} for k in keys}
    with tarfile.open(fileobj=stream,mode='r:') as archive:
        for item in archive:
            key,sep,field=item.name.partition('.')
            if key not in want:continue
            check(sep and field in MEMBERS and item.isreg() and not item.issparse(),'unexpected TAR member')
            check(0<item.size<=16777216 and field not in records[key],'size or duplicate')
            records[key][field]=archive.extractfile(item).read()
    check(all(set(v)==set(MEMBERS) for v in records.values()),'incomplete sample')
    return records

def decode(entry):
    """Uncompressed alternating runs, zero first, column major."""
    h,w=entry['size']
    check(type(h)is int and type(w)is int and min(h,w)>0 and h*w<=16777216,'shape')
    counts=entry['counts']
    check(isinstance(counts,list) and all(type(n)is int and n>=0 for n in counts) and sum(counts)==h*w,'invalid runs')
    flat=np.empty(h*w,dtype=np.uint8)
    pos=0
    for i,n in enumerate(counts):
        flat[pos:pos+n]=i%2
        pos+=n
    return flat.reshape((h,w),order='F')

def convert(record,key,destination):
    """Materialize the supplied fields in a fresh single-frame BOP scene."""
    check(re.fullmatch(r'[0-9]{6}_[0-9]{6}',key),'key')
    scene,im=key.split('_')
    out=destination/scene
    out.mkdir(parents=True,exist_ok=False)
    fields={f[:-5]:load(record[f]) for f in MEMBERS if f.endswith('.json')}
    n=len(fields['gt'])
    check(len(fields['gt_info'])==n,'info alignment')
    for name in ('camera','gt','gt_info'):
        (out/('scene_'+name+'.json')).write_text(json.dumps({str(int(im)):fields[name]},allow_nan=False))
    size=None
    for name in ('depth.png','rgb.jpg'):
        with Image.open(io.BytesIO(record[name])) as photo:
            if size is None:size=photo.size
            check(photo.size==size,'resolution')
            photo.verify()
        (out/name.split('.')[0]).mkdir()
        (out/name.split('.')[0]/(im+'.'+name.split('.')[1])).write_bytes(record[name])
    for name in ('mask','mask_visib'):
        (out/name).mkdir()
        check(set(fields[name])=={str(i) for i in range(n)},'instance alignment')
        for i in range(n):
            a=decode(fields[name][str(i)])
            check(a.shape[::-1]==size,'mask resolution')
            Image.fromarray(a*255).save(out/name/f'{im}_{i:06}.png')
    return out
