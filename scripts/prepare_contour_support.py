"""Create an isolated calibrated session with support from predicted masks."""
from pathlib import Path
import argparse
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transparent3d.contour_support import build


def prepare(source, destination):
    destination.mkdir(parents=True,exist_ok=False)
    for name in ('frames.json','frames_source_original.json','workspace.json','intrinsics.json',
                 'source_provenance.json','adaptation_provenance.json','segmentation_model.json'):
        shutil.copy2(source/name,destination/name)
    for name in ('segmentation_model','color','depth_raw','roi'):
        shutil.copytree(source/name,destination/name)
    build(source,destination)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    prepare(args.source,args.destination)
