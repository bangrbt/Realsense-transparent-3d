"""Allowlisted KeyPose ingest and immutable object-disjoint local manifests."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import argparse
import hashlib
from pathlib import Path,PurePosixPath
import re
import shutil
import zipfile
import cv2
import numpy as np
from transparent3d.scene import read_json,write_json
from transparent3d.real_protocol import ROOTS,files,sha as _sha


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

IDS=dict(train=['bottle_1','bottle_2','cup_0','mug_1','mug_2','mug_3','heart_0','tree_0'],
         val=['cup_1','mug_4'],blind=['ball_0','mug_0','mug_5','mug_6'])
EXPECTED={f'texture_{t}_pose_{p}' for t in range(10) for p in range(4)}
D455=Path('data/scans/scene_20261202_165314_333018')
LOCKED=['bottle_0','scene5','Canister','ClearGrasp cup']
SCHEMA='transparent3d-multi-id-v1'


def allowed(parts):
    if any(x in ('..','') for x in parts) or (parts and parts[0].startswith('/')):
        raise ValueError('Unsafe archive path')
    ids={i for group in IDS.values() for i in group}
    for j,part in enumerate(parts):
        if part in ids and len(parts)==j+3:
            seq,name=parts[j+1:]
            if seq in EXPECTED and re.fullmatch(r'\d{6}_(L\.png|Dt\.exr|mask\.png)',name):
                return (part,seq,name)
    return None


def ingest(out,sources=(),archives=()):
    out=Path(out)
    # Inspect declared members before creating the destination or extracting.
    estimate=0;planned=set()
    for archive in map(Path,archives):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if member.is_dir():continue
                parts=PurePosixPath(member.filename).parts
                if member.filename.startswith('/') or '..' in parts or (member.external_attr>>16)&0o170000==0o120000:
                    raise ValueError('Unsafe ZIP path/symlink')
                dest=allowed(parts)
                if dest:
                    if dest in planned:raise ValueError('Duplicate ingest member')
                    planned.add(dest);estimate+=member.file_size
    parent=out.resolve()
    while not parent.exists():parent=parent.parent
    stat=os.statvfs(parent);free=stat.f_bavail*stat.f_frsize
    estimate+=sum(p.stat().st_size for source in map(Path,sources) for p in source.rglob('*') if p.is_file())
    if free<estimate+2**30:raise ValueError(f'Extraction blocked: available={free} bytes, required={estimate+2**30} bytes including 1 GiB reserve; no extraction started')
    out.mkdir(parents=True,exist_ok=False)
    written=set();excluded=0
    def save(parts,stream):
        nonlocal excluded
        dest=allowed(parts)
        if dest is None:excluded+=1;return
        if dest in written:raise ValueError('Duplicate ingest member')
        written.add(dest);path=out.joinpath(*dest);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as handle:shutil.copyfileobj(stream,handle)
    for source in map(Path,sources):
        for path in source.rglob('*'):
            if path.is_file():
                if path.is_symlink():raise ValueError('Source symlinks are not imported')
                parts=((source.name,)+path.relative_to(source).parts) if source.name in {i for g in IDS.values() for i in g} else path.relative_to(source).parts
                if allowed(parts) is None:excluded+=1;continue
                with path.open('rb') as handle:save(parts,handle)
    for archive in map(Path,archives):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if member.is_dir():continue
                parts=PurePosixPath(member.filename).parts
                if member.filename.startswith('/') or '..' in parts:raise ValueError('Unsafe ZIP path')
                if (member.external_attr>>16)&0o170000==0o120000:raise ValueError('ZIP symlink')
                if allowed(parts) is None:excluded+=1;continue
                with z.open(member) as handle:save(parts,handle)
    write_json(out/'ingest.json',dict(kept=len(written),excluded=excluded,
        sources=list(map(str,sources)),archives={str(p):sha(p) for p in archives},
        kept_only=['RGB L','transparent Dt','mask'],external_weights=False))
    return dict(kept=len(written),excluded=excluded)


def sample(oid,role,group,rgb,mask,depth,kind):
    paths=dict(rgb=str(Path(rgb).resolve()),mask=str(Path(mask).resolve()),depth=str(Path(depth).resolve()))
    if any(not Path(p).is_file() for p in paths.values()):raise ValueError('Incomplete RGB/mask/raw depth triplet')
    image=cv2.imread(paths['rgb']);target=cv2.imread(paths['mask'],0);z=cv2.imread(paths['depth'],cv2.IMREAD_UNCHANGED)
    if image is None or target is None or z is None or image.shape[:2]!=target.shape or image.shape[:2]!=z.shape[:2]:
        raise ValueError('Raster decoding or coordinate mismatch')
    if not set(np.unique(target)).issubset({0,1,255}):raise ValueError('Mask is not binary')
    if image.ndim!=3 or np.array_equal(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),target):
        raise ValueError('Mask masquerading as RGB')
    return dict(object_ids=oid,role=role,group=group,kind=kind,paths=paths,
        hashes={k:sha(p) for k,p in paths.items()},rgb_pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),shape=list(image.shape[:2]),
        raw_depth_dtype=str(z.dtype),raw_depth_shape=list(z.shape),
        raw_depth_units='publisher native, unused by model' if kind=='KeyPose' else 'raw SDK units',
        depth_used_for_model=False,normal_supervision=False)


def prepare(keypose_root,out,*,persist=True):
    root=Path(keypose_root);rows={};missing={};split={k:[] for k in IDS}
    def add(row):
        key=hashlib.sha256(row['paths']['rgb'].encode()).hexdigest()[:24]
        if key in rows:raise ValueError('Duplicate source path')
        rows[key]=row;split[row['role']].append(key)
    for name,role in [('scene1','train'),('scene3','train'),('scene4','train'),('scene2','val')]:
        meta=read_json(ROOTS[name]/'transcg'/name/'metadata.json')
        for _,rgb,mask in files(name):
            add(sample(['TransCG/'+str(i) for i in sorted(meta['model_list'])],role,'TransCG/'+name,
                       rgb,mask,rgb.parent/'depth1.png','TransCG'))
    labels=read_json(D455/'labels.json')
    if len(labels)!=50 or not all(v.get('human_reviewed') and v.get('source')=='manual' for v in labels.values()):
        raise ValueError('Require exactly the 50 confirmed D455 targets')
    for name,label in labels.items():
        add(sample(['D455/confirmed_bottle_20261202'],'train','D455/confirmed_bottle_20261202',
                   D455/'color'/(name+'.png'),D455/label['path'],D455/'depth_raw'/(name+'.png'),'D455'))
    for role,ids in IDS.items():
        for oid in ids:
            base=root/oid
            present={p.name for p in base.iterdir() if p.is_dir() and p.name in EXPECTED} if base.exists() else set()
            reason=[]
            if present!=EXPECTED:reason.append('Missing sequences: '+','.join(sorted(EXPECTED-present)))
            for seq in sorted(present):
                rgb=sorted((base/seq).glob('*_L.png'))
                if not rgb:reason.append(seq+' has no RGB frames')
                for path in rgb:
                    stem=path.name[:-6]
                    mask=path.with_name(stem+'_mask.png');depth=path.with_name(stem+'_Dt.exr')
                    if not mask.exists() or not depth.exists():
                        reason.append(str(path)+' missing mask or Dt');continue
                    add(sample(['KeyPose/'+oid],role,'KeyPose/'+oid,path,mask,depth,'KeyPose'))
            if reason:missing[oid]=reason
    headers={str(D455/'labels.json'):sha(D455/'labels.json')}
    for name in ('scene1','scene2','scene3','scene4'):
        path=ROOTS[name]/'transcg'/name/'metadata.json';headers[str(path)]=sha(path)
    spec=dict(format=SCHEMA,provenance_headers=headers,keypose_root=str(root.resolve()),ready=not missing,missing=missing,samples=rows,split=split,
        required_ids=IDS,locked_roles_unchanged=LOCKED,
        excluded=['NeTO dog','scan_20261126_223319_787909','scene_20261219_181208_227203','scene_20261202_224853_465842'],
        validation_groups=['TransCG/scene2','KeyPose/cup_1','KeyPose/mug_4'],
        validation_weighting='Equal 1/3 per group; scene2 union mask is a multi-object group, not three instance scores',
        default_checkpoint_sha256=sha(Path('models/transparent3d_mask_multitask.pt')))
    validate(spec,require_ready=False)
    if not persist:return spec
    write_json(out,spec)
    return dict(ready=spec['ready'],missing_ids=list(missing),counts={k:len(v) for k,v in split.items()})


def validate(spec,require_ready=True):
    if spec.get('format')!=SCHEMA or spec.get('required_ids')!=IDS:raise ValueError('Invalid cohort schema or split')
    if require_ready and not spec.get('ready'):raise ValueError('Full KeyPose absent/incomplete; training prohibited')
    objects={};seen_rgb={};seen_pixels=set();assigned=set()
    for role,keys in spec['split'].items():
        if role not in IDS:raise ValueError('Unknown role')
        for key in keys:
            if key in assigned:raise ValueError('Sample crosses split')
            assigned.add(key);row=spec['samples'][key]
            if row['role']!=role:raise ValueError('Role mismatch')
            for oid in row['object_ids']:
                if oid in objects and objects[oid]!=role:raise ValueError('Physical object crosses splits')
                objects[oid]=role
                if oid.startswith('KeyPose/'):
                    if oid.split('/')[1] not in IDS[role]:raise ValueError('Forbidden or misassigned KeyPose ID')
                elif oid.startswith('TransCG/'):
                    allowed_ids={'train':{0,32,42,47,59,52,48,58,11,22},'val':{33,4,49},'blind':set()}[role]
                    if int(oid.split('/')[1]) not in allowed_ids:raise ValueError('Held-out TransCG object')
                elif oid!='D455/confirmed_bottle_20261202' or role!='train':raise ValueError('Unknown physical ID')
            if row['hashes']['rgb'] in seen_rgb:raise ValueError('Duplicate RGB, including cross-split duplicate')
            seen_rgb[row['hashes']['rgb']]=key
            pixels=row.get('rgb_pixel_sha256')
            if not pixels or pixels in seen_pixels:raise ValueError('Duplicate or missing RGB pixel identity')
            seen_pixels.add(pixels)
            if row['kind']=='KeyPose':
                rgb=Path(row['paths']['rgb']);depth=Path(row['paths']['depth']);mask=Path(row['paths']['mask'])
                oid=row['object_ids'][0].split('/')[-1]
                if len(row['object_ids'])!=1 or row['group']!='KeyPose/'+oid:raise ValueError('Object group mismatch')
                if rgb.parent.parent.name!=oid or rgb.parent.name not in EXPECTED:raise ValueError('Physical ID path mismatch')
                stem=rgb.name[:-6]
                if not rgb.name.endswith('_L.png'):raise ValueError('Only left RGB retained')
                if depth!=rgb.with_name(stem+'_Dt.exr') or mask!=rgb.with_name(stem+'_mask.png'):
                    raise ValueError('Only matched transparent Dt and mask are permitted')
            if row.get('depth_used_for_model') is not False:raise ValueError('Physical channels must be off')
    if assigned!=set(spec['samples']):raise ValueError('Unassigned samples')
    if require_ready:
        for path,expected in spec.get('provenance_headers',{}).items():
            if sha(path)!=expected:raise ValueError('Provenance metadata changed')
        for role,ids in IDS.items():
            for oid in ids:
                rows=[r for r in spec['samples'].values() if r['object_ids']==['KeyPose/'+oid] and r['role']==role]
                if {Path(r['paths']['rgb']).parent.name for r in rows}!=EXPECTED:raise ValueError('Incomplete sequence cohort')
        counts={'TransCG/scene1':20,'TransCG/scene3':20,'TransCG/scene4':30,'TransCG/scene2':20,
                'D455/confirmed_bottle_20261202':50}
        for group,count in counts.items():
            if len([r for r in spec['samples'].values() if r['group']==group])!=count:
                raise ValueError('Locked real base cohort changed')
        if spec['validation_groups']!=['TransCG/scene2','KeyPose/cup_1','KeyPose/mug_4']:
            raise ValueError('Validation weights/groups changed')


class Cohort:
    """Lazy targets, no eager loading of full KeyPose into RAM."""
    def __init__(self,manifest,role):
        if role not in ('train','val'):raise ValueError('Blind target loader blocked during training/selection')
        self.path=Path(manifest);self.spec=read_json(manifest);validate(self.spec)
        self.rows=[self.spec['samples'][k] for k in self.spec['split'][role]]
        self.groups={}
        for i,r in enumerate(self.rows):self.groups.setdefault(r['group'],[]).append(i)
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index]
        for k,p in r['paths'].items():
            if sha(p)!=r['hashes'][k]:raise ValueError('Hash changed')
        image=cv2.imread(r['paths']['rgb']);mask=cv2.imread(r['paths']['mask'],0)
        if image is None or mask is None or list(image.shape[:2])!=r['shape'] or mask.shape!=image.shape[:2]:
            raise ValueError('Input dimensions changed')
        if hashlib.sha256(image.tobytes()).hexdigest()!=r['rgb_pixel_sha256']:raise ValueError('Pixel identity changed')
        return image,np.uint8(mask>0)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('ingest');q.add_argument('--sources',nargs='*',type=Path,default=[])
    q.add_argument('--archives',nargs='*',type=Path,default=[]);q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('prepare');q.add_argument('--keypose-root',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    a=vars(p.parse_args());action=a.pop('action');cv2.setNumThreads(1)
    print((ingest if action=='ingest' else prepare)(**a))
