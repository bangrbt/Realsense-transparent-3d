"""Synthetic score artifacts and protected-file verification for the final pass."""
import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.engineering_fixtures import table_fixture
from transparent3d.table_dataset import evidence
from transparent3d.mask_benchmark import overlay

LOG=Path('outputs/diagnostics/engineering_pass_20261222')
ROOT=Path('outputs/experiments/engineering_pass_20261222')


def synthetic():
    rows=[];rejected=[]
    for seed in range(101,111):
        image,empty,roi,truth=table_fixture(seed);entry=dict(seed=seed);panels=[]
        try:
            for enabled in (False,True):
                cv2.setRNGSeed(seed)
                m,c,q=evidence(image,empty,roi,np.full(roi.shape,255,'uint8'),True,enabled)
                values={name:float((m[truth[name]]>0).mean()) for name in ('glass','base','shadow','caustic','bar')}
                values.update(unknown_fraction=float((c[roi>0]<.6).mean()),registration_rms_px=q['registration_rms_px'])
                entry['on' if enabled else 'off']=values
                panel=overlay(image,m,np.uint8(truth['glass']));panel=cv2.copyMakeBorder(panel,45,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
                cv2.putText(panel,'suppression '+('ON' if enabled else 'OFF')+' / GT green / pred red',(5,26),0,.43,(255,255,255),1);panels.append(panel)
            rows.append(entry);write_image(ROOT/'synthetic'/(str(seed)+'.png'),np.hstack(panels))
        except ValueError as exc:rejected.append(dict(seed=seed,reason=str(exc)))
    summary={mode:{key:float(np.mean([r[mode][key] for r in rows])) for key in rows[0][mode]} for mode in ('off','on')} if rows else {}
    write_json(ROOT/'synthetic_scores.json',dict(seeds=list(range(101,111)),accepted=len(rows),rejected=rejected,mean=summary,per_fixture=rows,
        scope='simulated negative-region FP / simulated glass+white-base recall; not physical D455 accuracy'))
    print(summary)


def verify():
    before=read_json(LOG/'before.json');changed=[];missing=[]
    for name,expected in before['protected'].items():
        p=Path(name)
        if not p.is_file():missing.append(name)
        elif [p.stat().st_size,p.stat().st_mtime_ns]!=expected:changed.append(name)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    modified=[];created=[]
    for base in ('transparent3d','tests','docs','configs'):
        for p in Path(base).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                if str(p) not in before['code']:created.append(str(p))
                elif sha(p)!=before['code'][str(p)]:modified.append(str(p))
    forbidden=[p for p in modified if any(x in p.lower() for x in ('hand_eye','hand-eye','ur3','studio.py'))]
    default=sha(Path('models/transparent3d_mask_multitask.pt'))
    assert not changed and not missing and not forbidden and default==before['default_sha256']
    result=dict(protected_files=len(before['protected']),changed_protected_files=changed,missing_protected_files=missing,
        forbidden_source_edits=forbidden,modified=sorted(modified),created=sorted(created),default_sha256=default,
        legacy_scan_and_report_verification='size+mtime_ns for every pre-existing data/output file; source content SHA-256 for Studio/UR3/hand-eye')
    write_json(LOG/'verification.json',result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['synthetic','verify']);a=p.parse_args();cv2.setNumThreads(1)
    (synthetic if a.action=='synthetic' else verify)()
