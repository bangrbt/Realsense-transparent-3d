"""Write a board layout that matches the sheet as it really came out of the printer.

A printer that shrinks the page gives a pure scale error that reprojection cannot
reveal, so the ruler reading has to enter through the layout. The nominal layout is
never modified.

  --bar-mm            length of the printed 100 mm check bar (quick, coarse)
  --span-x/--span-y   outer edge of the first marker to outer edge of the last one,
                      across and along the sheet (preferred: longer, both directions)
"""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('layout', type=Path)
parser.add_argument('--bar-mm', type=float)
parser.add_argument('--span-x', type=float)
parser.add_argument('--span-y', type=float)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()

if args.out.resolve() == args.layout.resolve():
    parser.error('--out must differ from the nominal layout')
layout = json.loads(args.layout.read_text())
if 'measurement' in layout:
    parser.error('start from the nominal layout, not from a measured one')
corners = [c for m in layout['markers'] for c in m['world_corners_mm']]
nominal = [max(c[i] for c in corners) - min(c[i] for c in corners) for i in (0, 1)]
if args.span_x and args.span_y:
    scale = [args.span_x / nominal[0], args.span_y / nominal[1]]
    source = dict(method='marker_span', span_x_mm=args.span_x, span_y_mm=args.span_y)
elif args.bar_mm and not (args.span_x or args.span_y):
    scale = [args.bar_mm / 100] * 2
    source = dict(method='check_bar', bar_mm=args.bar_mm, assumption='same scale along the sheet')
else:
    parser.error('give --bar-mm, or both --span-x and --span-y')
if any(not .9 < s < 1.1 for s in scale):
    parser.error(f'scale {scale} is far from 1: wrong paper size or wrong reading?')

for marker in layout['markers']:
    marker['world_corners_mm'] = [[x * scale[0], y * scale[1], z] for x, y, z in marker['world_corners_mm']]
    marker['marker_side_mm'] *= sum(scale) / 2
    marker.pop('sheet_corners_top_left_mm', None)  # nominal page position no longer holds
layout['object_circle_diameter_mm'] *= sum(scale) / 2
layout['print_scale_percent'] = 100 * sum(scale) / 2
layout['measurement'] = dict(source, scale_x=scale[0], scale_y=scale[1],
                             nominal_layout_sha256=hashlib.sha256(args.layout.read_bytes()).hexdigest())
args.out.write_text(json.dumps(layout, indent=2) + '\n')
print(f'scale x {scale[0]:.4f}, y {scale[1]:.4f}; marker {layout["markers"][0]["marker_side_mm"]:.2f} mm; '
      f'nominal span {nominal[0]:.0f} x {nominal[1]:.0f} mm -> {args.out}')
