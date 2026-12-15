"""Plot measured pickup slip and all sampled signed single-axis outcomes."""
import csv
from functools import lru_cache
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

from .design import AXES, SITES

ROWS = "ABCDEFGHJK"
INK, MUTED, ORANGE = "#102D42", "#456073", "#F6AB35"


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def page(width, height, heading, note):
    image = Image.new("RGB", (width, height), "#F6F9FB")
    d = ImageDraw.Draw(image)

    def text(x, y, line, size=20, color=INK, anchor="mm"):
        d.text((x, y), line, font=font(size), fill=color, anchor=anchor)

    d.rectangle((0, 0, width, 106), fill=INK)
    text(44, 36, heading, 34, "white", "lm")
    text(45, 78, note, 19, "#BADBE5", "lm")
    text(width-43, 37, "M2    /    PICKUP", 20, "#93E3D3", "rm")
    return image, d, text


def shade(f):
    return tuple(round(a+(b-a)*f) for a, b in zip((222, 246, 237), (11, 71, 105)))


def rack_map(root, rack, slow):
    groups = {}
    for row in slow:
        groups.setdefault(row["source"], []).append(row)
    peak = {k: max(float(s["hold_slip_mm"]) for s in trials) for k, trials in groups.items()}
    lo, hi = min(peak.values()), max(peak.values())
    trials = [s for s in slow if s["source"][0] == rack]
    touches = [s for s in trials if s["label"] == "touch"]
    if any(s["first_phase"] != "lift" or s["direction"] != "ym" for s in touches):
        raise ValueError("Check divider locations before using the -Y legend")
    if len(trials) != 500 or any(s["strict_pass"] != "1" for s in trials):
        raise ValueError("Expected a complete passed rack")
    image, d, text = page(1390, 1140, f"Rack {rack}    /    Maximum slip during the 0.5 s hold",
                          "Each slot shows the largest hold slip (mm) across nominal, X +/-0.10 mm and Y +/-0.10 mm trials.")
    text(45, 144, f"500 / 500 strict passes      {len(touches)} divider touches", 23, INK, "lm")
    text(1344, 144, "199 free vials    /    slim fingers    /    720 Hz physics", 19, MUTED, "rm")
    for i, letter in enumerate(ROWS):
        y = 245 + 79*i
        text(56, y, letter, 25)
        for col in range(1, 11):
            x = 156 + 125*(col-1)
            if i == 0:
                text(x, 193, str(col), 23)
            key = rack+letter+str(col)
            value = peak[key]
            f = (value-lo)/(hi-lo)
            touch = [s for s in groups[key] if s["label"] == "touch"]
            d.rounded_rectangle((x-60, y-37, x+60, y+37), 6, shade(f),
                                outline=ORANGE if touch else None, width=3)
            text(x, y-10 if touch else y, f"{value:.4f}", 25, INK if f < .51 else "white")
            if touch:
                d.rounded_rectangle((x-52, y+8, x+52, y+31), 4, ORANGE)
                text(x, y+19, f"-Y   {touch[0]['divider_ticks']} ticks", 16)
    text(46, 1038, "Hold slip (mm)", 19, INK, "lm")
    text(227, 1038, f"{lo:.4f}", 18)
    for j in range(320):
        d.line((275+j, 1028, 275+j, 1048), fill=shade(j/319))
    text(645, 1038, f"{hi:.4f}", 18)
    d.rounded_rectangle((758, 1025, 805, 1051), 4, ORANGE)
    text(823, 1038, "Divider contact during lift at -Y 0.10 mm", 20, INK, "lm")
    text(46, 1093, "Color scale shared by both racks. Orange labels count active physics ticks during lift, independently of the hold-slip maximum.", 18, MUTED, "lm")
    with (root/f"rack_{rack}.png").open("xb") as f:
        image.save(f, "PNG")


def boundary(root, slow, stress):
    cases = {(s["source"], s["direction"], 100): s for s in slow if s["source"] in SITES}
    for s in stress:
        src, dr, *parts = s["case"].split("_")
        if dr in AXES:
            cases[src, dr, int(parts[0])] = s
    levels = [0, *sorted({k[2] for k in cases})]
    colors = {"clear": "#A4E2D1", "touch": "#FFD38A", "fail": "#EFA99F"}
    rank = {status: i for i, status in enumerate(colors)}
    image, d, text = page(1790, 1118, "Pickup response to signed world-axis errors",
                          "Measured offsets in micrometres (100 = 0.10 mm). Each zero uses the same nominal trial for that site. Gaps are untested.")
    text(62, 149, "Source", 20)
    text(146, 149, "Bias", 20)
    for j, um in enumerate(levels):
        text(220+68*j, 149, str(um), 19)
    for i, src in enumerate(SITES):
        y = 201+i*199
        text(61, y+67, src[0]+"/"+src[1:], 24)
        d.line((35, y-28, 1750, y-28), fill="#CEDBE1", width=2)
        for k, dr in enumerate(AXES):
            cy = y+45*k
            text(146, cy, ("+" if dr[1]=="p" else "-")+dr[0].upper(), 21)
            previous = 0
            for j, um in enumerate(levels):
                x = 220+68*j
                s = cases.get((src, dr, um)) if um else cases[src, "n", 100]
                if not s:
                    d.ellipse((x-3, cy-3, x+3, cy+3), fill="#C6D4DE")
                    continue
                status = s["label"]
                better = rank[status] < previous
                previous = rank[status]
                d.rounded_rectangle((x-32, cy-20, x+32, cy+20), 5, colors[status],
                                    outline="#5435AA" if better else None, width=4)
                text(x, cy, {"clear":"OK", "touch":s["divider_ticks"], "fail":"Stop"}[status], 18)
    for x, key, caption in ((40, "clear", "Clear pass"), (265, "touch", "Pass with divider contact (active ticks)"),
                            (765, "fail", "Strict stop"), (1002, "better", "Improved vs previous measured point")):
        d.rounded_rectangle((x, 993, x+43, 1019), 4, colors.get(key), outline="#5435AA" if key=="better" else None, width=4)
        text(x+58, 1006, caption, 20, INK, "lm")
    text(41, 1064, "Outcomes can reverse. At B/E1, -Y 0.12 mm failed, 0.13 mm passed with 42 divider ticks, then 0.14 mm failed. One tick = 1/720 s.", 21, MUTED, "lm")
    with (root/"boundary.png").open("xb") as f:
        image.save(f, "PNG")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root/"slow.csv").open() as f, (root/"stress.csv").open() as g:
        slow, stress = list(csv.DictReader(f)), list(csv.DictReader(g))
    for rack in "AB":
        rack_map(root, rack, slow)
    boundary(root, slow, stress)
