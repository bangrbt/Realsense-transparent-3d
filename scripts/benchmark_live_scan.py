#!/usr/bin/env python3
"""Read-only saved-session benchmark; never reports replay rates as D455 live FPS."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys,time,json,hashlib,resource,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from PySide6.QtWidgets import QApplication
from transparent3d.config import load_config
from transparent3d.scene import write_json
from transparent3d.scan_runtime import ScanEngine
from transparent3d.live_scan import ReplaySource
from transparent3d.scan_widgets import Scan3DCanvas


def main():
    p=argparse.ArgumentParser();p.add_argument('session',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path);p.add_argument('--frames',type=int,default=50);p.add_argument('--screenshot',action='store_true')
    args=p.parse_args()
    if args.out.exists():raise ValueError('Use fresh benchmark output')
    if args.out.resolve()==args.session.resolve() or args.session.resolve() in args.out.resolve().parents:raise ValueError('Keep diagnostics outside raw session')
    source=ReplaySource(args.session);cfg=load_config(args.config);app=QApplication.instance() or QApplication([])
    engine=ScanEngine(cfg,args.session,replay=args.session);engine.replay=source;engine.intr=source.intr
    engine.radius=source.volume['radius_m'];engine.height=source.volume['height_m']
    from transparent3d.live_scan import Coverage
    engine.coverage=Coverage(engine.height,engine.options)
    widget=Scan3DCanvas();widget.resize(900,650);widget.show();app.processEvents()
    file_paths=[args.session/'frames.json',args.session/'intrinsics.json']
    count=min(args.frames,len(source.records));processing=[];rendering=[];valid=0;max_env=0;start=time.perf_counter()
    before={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in file_paths}
    for i in range(count):
        begin=time.perf_counter();engine.replay_step(i);processing.append(1000*(time.perf_counter()-begin))
        packet=engine.last_packet;valid+=packet['pose'] is not None;max_env=max(max_env,len(packet['environment'][0]))
        begin=time.perf_counter();widget.set_packet(packet);widget.raster_cache=None;widget.grab();rendering.append(1000*(time.perf_counter()-begin))
    elapsed=time.perf_counter()-start
    if count==0:raise ValueError('No saved frames')
    def stats(values):return dict(mean_ms=float(np.mean(values)),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)))
    result=dict(source=str(args.session.resolve()),scope='saved real-session replay; recorded poses, no online tracking/camera benchmark',
        frames=count,valid_recorded_poses=valid,resolution=[source.intr['width'],source.intr['height']],
        processing=stats(processing),render=stats(rendering),combined_replay_frames_per_s=count/elapsed,
        maximum_environment_points=max_env,preview_point_cap=engine.model.max_points,
        peak_process_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        D455_live_FPS=None,online_tracking_FPS=None,physical_camera_tested=False,
        Qt_platform=os.environ.get('QT_QPA_PLATFORM'),unchanged_metadata=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in before.items()))
    args.out.mkdir(parents=True);write_json(args.out/'benchmark.json',result)
    if args.screenshot:widget.grab().save(str(args.out/'viewer.png'))
    widget.close();print(json.dumps(result,indent=2))

if __name__=='__main__':main()
