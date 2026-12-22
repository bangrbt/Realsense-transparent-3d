"""Read-only local discovery; no downloads or archive extraction."""
import argparse
import os
from pathlib import Path
from transparent3d.multi_id_data import IDS
from transparent3d.scene import write_json


def audit(roots,out):
    wanted={i for group in IDS.values() for i in group};folders=[];archives=[];errors=[]
    skip={'.git','.project_git','.aws','.codex','.venv','node_modules','.local','.npm',
          '.mozilla','.vscode','.rustup','.cargo'}
    for root in roots:
        for parent,dirs,files in os.walk(root,onerror=lambda exc:errors.append(str(exc))):
            dirs[:]=[d for d in dirs if d not in skip and not d.startswith('matplotlib-')]
            p=Path(parent)
            if p.name in wanted|{'bottle_0'}:
                folders.append(dict(path=str(p),id=p.name,rgb=len(list(p.glob('texture_*_pose_*/*_L.png'))),
                                    Dt=len(list(p.glob('texture_*_pose_*/*_Dt.exr')))))
            for name in files:
                low=name.lower()
                if low.endswith(('.zip','.tar','.tar.gz','.tgz','.7z')) and (
                    'keypose' in low or any(i in low for i in wanted|{'bottle_0'})):
                    archives.append(str(p/name))
    result=dict(searched_roots=list(map(str,roots)),excluded_system_or_secret_dirs=sorted(skip),
                folders=folders,archives=archives,read_errors=errors,required_ids=sorted(wanted),new_downloads=False)
    write_json(out,result)
    print(dict(folders=len(folders),archives=len(archives),read_errors=len(errors)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);audit(**vars(p.parse_args()))
