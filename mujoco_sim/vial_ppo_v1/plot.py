"""Plot per-update Pick PPO metrics. Requires Pillow 10.1+ and no system fonts."""

import argparse
from itertools import cycle
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PANELS = [
    ("episode_reward", "Episode return"), ("strict_rate", "Strict success"),
    ("grasp_rate", "Bilateral grasp"), ("lift_rate", "Lift success"),
    ("peak_lift_mm", "Peak lift (mm)"), ("length", "Episode length (decisions)"),
    ("collision_rate", "Collision"), ("side_rate", "Side contact"),
    ("actor_loss", "Actor loss"), ("critic_loss", "Critic loss"),
    ("entropy", "Entropy"), ("explained_variance", "Explained variance"),
    ("approx_kl", "Approximate KL"), ("clip_fraction", "Clip fraction"),
    ("grad_norm", "Gradient norm"), ("sps", "Decisions per second"),
]
COLORS = ("#126962", "#D65922", "#6554BC", "#0868B2", "#B23269")
INK, MUTED = "#162C43", "#51677A"
WIDTH, ROW = 2048, 312


def plot(runs):
    img = Image.new("RGB", (WIDTH, 6*ROW + 260), "#F0F4F7")
    draw = ImageDraw.Draw(img)
    title, label, small = (ImageFont.load_default(size=s) for s in (37, 24, 19))
    draw.text((42, 23), "Pick PPO    /    Training by update", INK, title)
    draw.text((WIDTH-42, 35), "MuJoCo   /   slim   /   curriculum only", MUTED, label, "rt")
    x = 43
    for color, name, _ in runs:
        draw.line((x, 99, x+43, 99), color, 6)
        draw.text((x+55, 86), name, INK, label)
        x += 100 + draw.textlength(name, label)
    steps = [r["update"] for _, _, rows in runs for r in rows]
    first, last = min(steps), max(steps)

    def panel(index, cols, offset, key, heading):
        width = (WIDTH - 64) // cols
        left = 32 + (index % cols)*width
        top = offset + (index // cols)*ROW
        draw.rectangle((left+9, top+9, left+width-9, top+ROW-9), "#FFFFFF")
        draw.text((left+30, top+27), heading, INK, label)
        x0, x1, y0, y1 = left+126, left+width-42, top+83, top+ROW-60
        action = isinstance(key, int)
        percent = not action and (key.endswith("_rate") or key == "clip_fraction")

        def samples(rows):
            for row in rows:
                if action:
                    yield row["update"], row["mean_action"][key], row["std_action"][key]
                elif row[key] is not None:
                    yield row["update"], row[key]*(100 if percent else 1), 0

        series = [(color, list(samples(rows))) for color, _, rows in runs]
        limits = [v+sign*sd for _, points in series for _, v, sd in points for sign in (-1, 1)]
        if not limits:
            draw.text((x0, y0), "No completed episodes", MUTED, small)
            return
        lo, hi = min(limits), max(limits)
        if percent:
            lo, hi = 0, 10 if 0 < hi <= 10 else 100
        elif action:
            span = max(1, abs(lo), abs(hi))
            lo, hi = -span, span
        elif lo == hi:
            lo, hi = min(0., lo-1), max(0., hi+1)
        elif hi-lo < max(abs(lo), abs(hi))*.01:
            lo, hi = min(0., lo), max(0., hi)

        def px(step):
            return x0 + (x1-x0)*(step-first)/(last-first) if last != first else (x0+x1)/2

        def py(val):
            return y1 - (y1-y0)*(val-lo)/(hi-lo)

        for val in (lo, (lo+hi)/2, hi):
            text = f"{val:.0f}%" if percent else f"{val:.3g}"
            draw.line((x0, py(val), x1, py(val)), "#D9E1EA", 2)
            draw.text((x0-12, py(val)), text, MUTED, small, "rm")
        for step in sorted({first, (first+last)//2, last}):
            draw.text((px(step), y1+16), str(step), MUTED, small, "mt")
        for i, (color, points) in enumerate(series):
            # Nested markers keep coincident zero-rate runs visible.
            radius = 4 + 2*(len(series)-1-i)
            prev = None
            for step, val, sd in points:
                x, y = px(step), py(val)
                if prev and prev[0] == step-1:
                    draw.line((prev[1], prev[2], x, y), color, radius)
                if action:
                    draw.line((x, py(val-sd), x, py(val+sd)), color, 2)
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
                prev = (step, x, y)

    for i, (key, heading) in enumerate(PANELS):
        panel(i, 4, 130, key, heading)
    draw.text((43, 4*ROW+158), "Normalized actions    /    Mean and one standard deviation", INK, label)
    for i, name in enumerate(("Delta X", "Delta Y", "Delta Z", "Roll", "Pitch", "Total jaw width")):
        panel(i, 3, 4*ROW+204, i, name)
    draw.text((43, 6*ROW+222), "Horizontal axis in each chart shows the PPO update number. No smoothing.", MUTED, small)
    return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = []
    for color, path in zip(cycle(COLORS), args.runs):
        rows = [json.loads(line) for line in (path/"metrics.jsonl").read_text().splitlines()]
        data.append((color, path.name, rows))
    with args.out.open("xb") as f:
        plot(data).save(f, format="PNG")
