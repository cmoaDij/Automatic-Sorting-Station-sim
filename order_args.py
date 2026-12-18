"""Translate one photographed pair into unambiguous calibrated D415 pixels."""
import argparse
from pathlib import Path

from handoff_v5.side_map import read,pixels
from handoff_v5.rgb import InvalidMarks

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('catalog',type=Path)
p.add_argument("pair",nargs=2)
args=p.parse_args()
pair=tuple(v.upper() for v in args.pair)
pair=tuple(n[0]+n[2:] if len(n)==4 and n[1]=="/" else n for n in pair)
try:
    uv=pixels(read(args.catalog),pair)
except InvalidMarks as exc:
    p.error(str(exc))
print(*pair,*[f"{v:.6f}" for v in uv.ravel()])
