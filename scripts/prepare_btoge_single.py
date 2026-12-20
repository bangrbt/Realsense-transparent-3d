#!/usr/bin/env python3
"""Explicitly fetch/import one-object B-TOGE data for a fixed-model evaluation.

Network is used only with --download. Only source data, never model weights.
"""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from transparent3d.btoge import fetch_single,import_single


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--scene',default='j_002')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--radius',type=float,default=.06,help='Workspace radius in metres; fixed before inference.')
    parser.add_argument('--height',type=float,default=.20,help='Workspace height in metres; fixed before inference.')
    args=parser.parse_args()
    if args.download:
        fetch_single(args.source,args.scene,progress=lambda i,n,b:print('BLOCK',i,n,b,flush=True))
    result=import_single(args.source,args.session,args.radius,args.height)
    print({k:v for k,v in result.items() if k not in ('reference_ROI_audit','table')},flush=True)


if __name__=='__main__':main()
