#!/usr/bin/env python3
"""Read-only UR RTDE -> atomic pose packet for Studio. Optional: pip install ur_rtde.

Source API: https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/quick_start.html
No RTDE control interface is imported and no motion command is sent.
"""
import argparse
import json
import math
from pathlib import Path
import time


def packet_from_state(pose, speed, timestamp, tcp_frame, stopped_since, connected=True):
    if len(pose)!=6 or len(speed)!=6 or not all(math.isfinite(v) for v in [*pose,*speed]):
        raise ValueError('Robot state must contain finite pose and speed vectors of length 6.')
    slow = connected and math.dist(speed[:3],[0,0,0])<.001 and math.dist(speed[3:],[0,0,0])<.005
    since = (timestamp if stopped_since is None else stopped_since) if slow else None
    return {'timestamp_unix':timestamp,'tcp_frame':tcp_frame,'actual_TCP_pose':list(pose),
            'actual_TCP_speed':list(speed),'stationary':since is not None and timestamp-since>=.5,
            'source':'ur_rtde_receive_only'}, since


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',required=True); parser.add_argument('--tcp-frame',required=True)
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--hz',type=float,default=10)
    args = parser.parse_args()
    if not 1<=args.hz<=50: parser.error('--hz must be between 1 and 50')
    try:
        from rtde_receive import RTDEReceiveInterface
    except ImportError:
        parser.exit(1,'UR3 optional dependency missing: .venv/bin/python -m pip install ur_rtde\n')
    connection = RTDEReceiveInterface(args.host); since = None
    args.out.parent.mkdir(parents=True,exist_ok=True)
    try:
        while connection.isConnected():
            pose = connection.getActualTCPPose(); speed = connection.getActualTCPSpeed(); now = time.time()
            packet,since = packet_from_state(pose,speed,now,args.tcp_frame,since)
            temporary = args.out.with_suffix(args.out.suffix+'.pending')
            temporary.write_text(json.dumps(packet),encoding='utf-8'); temporary.replace(args.out)
            time.sleep(1/args.hz)
    except KeyboardInterrupt: pass
    finally:
        connection.disconnect()
        # Remove a stale stationary packet on graceful shutdown.
        args.out.unlink(missing_ok=True)


if __name__=='__main__': main()
