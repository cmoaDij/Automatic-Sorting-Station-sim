"""One 1:1 DXF, eight closed pad contours, no process or kerf assumptions."""

from collections import Counter
import json

import ezdxf
from ezdxf import units
import numpy as np

from common import ROOT, sha

PATH = ROOT / "work/V9_pads_x8.dxf"


def build():
    spec = json.loads((ROOT / "check/cad.json").read_bytes())
    material = spec["pad_mm"]
    width = spec["pad_width_mm"]
    doc = ezdxf.new("R2010", units=units.MM)
    doc.header["$MEASUREMENT"] = 1
    sheet = doc.modelspace()
    dims = {}
    for (layer, y, c), height in zip(
        [("UPPER", 8.0, 30), ("LOWER", 0.0, 132)], spec["pad_lengths_mm"]
    ):
        doc.layers.add(layer, color=c)
        dims[layer] = [width, height]
        for j in range(4):
            x = 5.0 * j
            sheet.add_lwpolyline(
                [(x, y), (x + width, y), (x + width, y + height), (x, y + height)],
                close=True,
                dxfattribs={"layer": layer},
            )
    PATH.parent.mkdir(exist_ok=True, parents=True)
    doc.saveas(PATH)
    saved = ezdxf.readfile(PATH)
    audit = saved.audit()
    assert not audit.errors and not audit.fixes and saved.units == units.MM
    layers = Counter()
    boxes = []
    for line in saved.modelspace():
        assert line.dxftype() == "LWPOLYLINE" and line.closed and len(line) == 4
        p = np.array(line.get_points("xy"))
        delta = np.roll(p, -1, axis=0) - p
        assert np.allclose(np.min(abs(delta), axis=1), 0.0)
        assert np.allclose(np.ptp(p, axis=0), dims[line.dxf.layer])
        lo, hi = p.min(0), p.max(0)
        assert all(np.any((hi < a) | (lo > b)) for a, b in boxes)
        boxes.append((lo, hi))
        layers[line.dxf.layer] += 1
    assert layers == {"UPPER": 4, "LOWER": 4}
    info = dict(
        sha256=sha(PATH),
        dimensions_mm=dims,
        closed_polylines=layers,
        thickness_including_adhesive_mm=material,
        units="mm",
        kerf_compensation=False,
    )
    (ROOT / "work/cut.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(info)


if __name__ == "__main__":
    build()
