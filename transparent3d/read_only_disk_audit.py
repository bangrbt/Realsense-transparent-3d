"""Measure local storage without deleting, moving, mounting or cleaning anything."""
import argparse
from pathlib import Path
import subprocess
from transparent3d.scene import write_json


def audit(out):
    out.mkdir(parents=True,exist_ok=False)
    commands=dict(df=['df','-h'],df_bytes=['df','-B1','-P'],
        project=['du','-B1','--max-depth=1','outputs','data','.venv','models'],
        experiments=['du','-B1','--max-depth=1','outputs/experiments'],
        caches=['du','-B1','--max-depth=1','outputs/.cache',str(Path.home()/'.cache')],
        mounts=['findmnt','--json','--output','TARGET,SOURCE,FSTYPE,SIZE,AVAIL'],
        devices=['lsblk','--json','--output','NAME,SIZE,FSTYPE,MOUNTPOINT'])
    results={}
    for name,cmd in commands.items():
        r=subprocess.run(cmd,text=True,capture_output=True,check=False)
        results[name]=dict(command=cmd,exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
        (out/(name+'.txt')).write_text(r.stdout+r.stderr)
    write_json(out/'audit.json',dict(read_only=True,files_deleted=0,results=results))
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);audit(**vars(p.parse_args()))
