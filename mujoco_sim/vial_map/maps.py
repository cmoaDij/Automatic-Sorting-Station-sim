"""Draw the two physical rack maps from the complete v1 CSV using Pillow."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .sweep import ROWS, START, OFFSETS, cases

PALETTE = {
    "clear": ("#c8efe5", "#156759", "Normal"),
    "touch": ("#ffd479", "#693e05", "Light contact"),
    "collision": ("#ea6649", "#35120d", "Collision"),
    "failed": ("#754698", "#ffffff", "Failed"),
}
LABELS = {"n": "0", "xp": "+X", "xm": "−X", "yp": "+Y", "ym": "−Y"}
INK, MUTED, TEAL = "#112b40", "#486077", "#016c62"


@lru_cache(None)
def font(size, bold=False):
    for root, names in [
        ("C:/Windows/Fonts", ("segoeui.ttf", "segoeuib.ttf")),
        ("/usr/share/fonts/truetype/dejavu", ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")),
    ]:
        path = Path(root) / names[bold]
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def read_map(path):
    rows = {}
    expected = dict(cases())
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            name = row["case"]
            src, dst, x, y = expected.pop(name)
            if (row["source"], row["destination"], float(row["dx_mm"]), float(row["dy_mm"])) != (src, dst, x, y):
                raise ValueError(name)
            rows[name] = row
    if expected:
        raise ValueError(f"Incomplete matrix, missing {len(expected)} tests")
    return rows


def draw_rack(rows, rack, path):
    sheet = Image.new("RGB", (1160, 1320), "white")
    d = ImageDraw.Draw(sheet)

    def text(x, y, s, size, color=INK, bold=False, anchor="lm"):
        d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    data = [r for r in rows.values() if r["rack"] == rack]
    count = Counter(r["category"] for r in data)
    strict = sum(int(r["strict_pass"]) for r in data)
    touched = {r["slot"] for r in data if int(r["place_touch"])}
    src = START[rack]
    d.rectangle((0, 0, 1160, 172), fill=INK)
    text(54, 39, "M2     /     SLIM     /     v1                          PLACEMENT  MAP", 22, "#83dfcf", True)
    text(53, 109, f"Rack {rack}", 64, "white", True)
    text(304, 116, f"from {src[0]}/{src[1:]}", 34, "#deebf1")
    text(1106, 65, f"{strict} / {len(data)}", 50, "white", True, "rm")
    text(1106, 122, "STRICT PASSES", 20, "#83dfcf", True, "rm")
    text(54, 213, "100 slots    /    5 trials each    /    nominal and ±0.10 mm along X or Y", 26, INK, True)
    text(54, 255, "Each cell shows its worst placement. Labels identify the offset that triggered it.", 23, MUTED)
    x0, y0, w, h = 106, 352, 100, 74
    for i in range(10):
        text(x0+w*i+w//2, y0-31, str(i+1), 28, INK, True, "mm")
    for j, letter in enumerate(ROWS):
        text(67, y0+j*h+h//2, letter, 28, INK, True, "mm")
        for i in range(10):
            x, y = x0+i*w, y0+j*h
            cell = {k: rows[f"{rack}{letter}{i+1}_{k}"]["category"] for k in OFFSETS}
            worst = max(cell.values(), key=list(PALETTE).index)
            bg, fg, _ = PALETTE[worst]
            d.rounded_rectangle((x+3, y+3, x+w-3, y+h-3), radius=8, fill=bg)
            cx, cy = x+w//2, y+h//2
            if worst == "clear":
                d.ellipse((cx-4, cy-4, cx+4, cy+4), fill="#419686")
            else:
                labels = [LABELS[k] for k in cell if cell[k] == worst]
                if len(labels) <= 2:
                    text(cx, cy-1, " ".join(labels), 26 if len(labels)==1 else 20, fg, True, "mm")
                else:
                    text(cx, cy-13, " ".join(labels[:2]), 18, fg, True, "mm")
                    text(cx, cy+12, " ".join(labels[2:]), 16, fg, True, "mm")
    text(54, 1136, f"{len(touched)} slots with divider contact", 26, TEAL, True)
    text(1105, 1136, "+X right     /     +Y up", 23, MUTED, anchor="rm")
    d.line((54, 1176, 1106, 1176), fill="#d2dee7", width=2)
    for x, (key, (bg, _, legend)) in zip((54, 317, 648, 916), PALETTE.items()):
        d.rounded_rectangle((x, 1205, x+28, 1233), radius=6, fill=bg)
        text(x+41, 1218, f"{legend}  {count[key]}", 24, INK, True)
    text(54, 1272, "Legend counts trials. Pickup contacts are excluded.    /    MuJoCo 720 Hz", 22, MUTED)
    with path.open("xb") as f:
        sheet.save(f, format="PNG")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    data = read_map(folder/"v1.csv")
    for rack in START:
        draw_rack(data, rack, folder/f"rack_{rack}.png")


if __name__ == "__main__":
    main()
