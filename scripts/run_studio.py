"""Compatibility for existing desktop shortcuts; all code is the new project."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transparent3d.cli import main
if __name__ == '__main__':
    raise SystemExit(main(['studio', *sys.argv[1:]]))
