#!/usr/bin/env python3
"""Launch this project's own capture, segmentation, training and reconstruction."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    python = ROOT/'.venv/bin/python'
    if python.exists() and Path(sys.prefix).resolve() != (ROOT/'.venv').resolve():
        os.execv(str(python), [str(python), str(__file__), *sys.argv[1:]])
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'outputs/.cache/matplotlib'))
    from transparent3d.cli import main
    raise SystemExit(main())
