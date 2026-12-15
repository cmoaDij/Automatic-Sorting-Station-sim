"""Render signed world-axis trials with their actual divider contact ticks."""
import csv
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

from .design import SITES


def draw(root):
    with (root/"cases.csv").open() as f:
        cases = {r["case"]: r for r in csv.DictReader(f)}
    levels = (50, 100, 106, 112, 118, 125, 137, 150, 162, 200, 250, 300)
    image = Image.new("RGB", (1260, 874), "#f5f7f9")
    ink = ImageDraw.Draw(image)
    dark = "#112940"

    def label(x, y, line, size=17, anchor="lm", color=dark):
        ink.text((x, y), line, font=ImageFont.load_default(size=size), fill=color, anchor=anchor)

    label(34, 40, "M2   /   Insertion tolerance", 32)
    label(34, 81, "World-axis estimate error (mm)     |     4 destinations     |     192 transfers     |     Registered slim fingers + refined motion", 18)
    colors = {"clear": "#c1e9dd", "touch": "#ffda90", "fail": "#f4beb8"}
    label(35, 132, "Slot")
    label(119, 132, "Bias")
    for j, um in enumerate(levels):
        label(220 + 88*j, 132, f"{um/1000:.3f}", anchor="mm")
    for i, dst in enumerate(SITES):
        y = 170 + 149*i
        label(34, y+51, dst[0]+"/"+dst[1:], 21)
        for k, sign in enumerate(("xp", "xm", "yp", "ym")):
            cy = y + k*34
            label(125, cy, ("+" if sign[1] == "p" else "-")+sign[0].upper(), 18)
            for j, um in enumerate(levels):
                x = 220 + 88*j
                r = cases[f"{dst}_{sign}{um:03}"]
                outcome = r["outcome"]
                ink.rounded_rectangle((x-42, cy-15, x+42, cy+15), radius=4, fill=colors[outcome])
                value = {"clear": "OK", "touch": r["divider_ticks"], "fail": "Stop"}[outcome]
                label(x, cy, value, 16, "mm")
    for x, key, desc in [(34, "clear", "Pass without side contact"),
                         (330, "touch", "Pass with divider contact (active ticks)"),
                         (740, "fail", "Strict stop")]:
        ink.rounded_rectangle((x, 765, x+27, 783), radius=3, fill=colors[key])
        label(x+37, 774, desc)
    label(34, 824, "One tick = 1/720 s. A supported placement may involve prolonged rubbing. No hardware load limit has been validated.", 17)
    with (root/"axis.png").open("xb") as f:
        image.save(f, "PNG")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
