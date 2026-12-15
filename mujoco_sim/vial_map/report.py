"""Make the offline placement review and one-row-per-destination table."""
import argparse
import csv
from html import escape
from pathlib import Path

from .maps import PALETTE, LABELS, read_map
from .sweep import ROWS, OFFSETS, START


def subset(root, stem, manifest):
    with (root/f"{stem}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {r["case"]: r for r in rows}
    if len(index) != len(rows) or set(index) != set((root/manifest).read_text().split()):
        raise ValueError(f"Incomplete or duplicate {stem} results")
    return index


def short_result(r):
    if not r:
        return "—"
    return PALETTE[r["category"]][2]


def mm(r):
    return f"{float(r['rib_gap_mm']):.4f}" if r and r["rib_gap_mm"] else "—"


def slot_rows(data, motion, straight):
    for rack in START:
        for letter in ROWS:
            for col in range(1, 11):
                dst = f"{rack}{letter}{col}"
                trials = [data[f"{dst}_{k}"] for k in OFFSETS]
                row = dict(destination=dst, source=START[rack], strict_passes=sum(int(r["strict_pass"]) for r in trials),
                           pickup_touches=sum(int(r["pickup_touch"]) for r in trials),
                           placement_touches=sum(int(r["place_touch"]) for r in trials))
                row.update({r["offset"]: r["category"] for r in trials})
                for name, group in [("v1", data), ("motion", motion), ("straight", straight)]:
                    subset = [group[r["case"]] for r in trials if r["case"] in group]
                    gaps = [float(r["rib_gap_mm"]) for r in subset if r["rib_gap_mm"]]
                    row[name+"_min_rib_mm"] = min(gaps) if gaps else ""
                    if name != "v1":
                        row[name+"_retested"] = len(subset)
                        row[name+"_clear"] = sum(r["category"] == "clear" for r in subset)
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    data = read_map(root/"v1.csv")
    motion = subset(root, "candidate", "changed.txt")
    straight = subset(root, "straight", "edge.txt")
    slots = list(slot_rows(data, motion, straight))
    with (root/"slots.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=slots[0])
        writer.writeheader()
        writer.writerows(slots)

    def counts(index):
        return [sum(r["category"] == key for r in index.values()) for key in PALETTE]

    hits = [r for r in data.values() if int(r["place_touch"])]
    if any(r["case"] not in motion or r["case"] not in straight for r in hits):
        raise ValueError("Missing paired contact check")
    html = ['''<!DOCTYPE html><html lang="en"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>M2 · Two-rack placement review</title>
<style>
*{box-sizing:border-box}body{color:#132c40;background:#f2f6f8;font:16px/1.52 "Segoe UI",Arial,sans-serif;margin:0}
main{margin:auto;max-width:1280px;padding:4vw}header{background:#112b40;color:white;padding:26px 30px;border-radius:14px}
h1{font-size:clamp(24px,4.1vw,44px);line-height:1.1;margin:.25em 0}h2{margin:36px 0 8px;line-height:1.3}
.tag{font-size:14px;letter-spacing:2px;color:#81e4d0;font-weight:700}a{color:#036f67;text-underline-offset:3px}
nav{display:flex;gap:15px;flex-wrap:wrap;margin:18px 0}img,video{width:100%;display:block;border-radius:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.wrap{overflow:auto;max-height:68vh;border-radius:8px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white;font-size:15px}
th,td{text-align:right;padding:9px 12px;white-space:nowrap;border-bottom:1px solid #e1eaf1}
th{background:#173a50;color:white;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
tr:hover td{background:#e4f4f2}small{font-size:14px;color:#4b6476}strong{color:#045f56}
details{background:white;padding:10px 16px;margin:10px 0;border-radius:8px}summary{cursor:pointer;font-weight:600}
@media(max-width:740px){.grid{grid-template-columns:1fr}}
</style><main><header><div class=tag>M2 &nbsp; / &nbsp; SLIM &nbsp; / &nbsp; 720 Hz MUJOCO</div>
<h1>Placement across 200 slots</h1>''']
    passes = sum(int(r["strict_pass"]) for r in data.values())
    html.append(f'{passes:,} / {len(data):,} v1 strict passes · {len(hits)} divider contacts on '
                f'{len(set(r["destination"] for r in hits))} destinations</header>')
    html.append('''<nav><a href="slots.csv">200 slots</a><a href="v1.csv">All v1 tests</a>
<a href="candidate.csv">Motion retest</a><a href="straight.csv">Motion + rib retest</a>
<a href="#replay">Replays</a><a href="#events">Contact log</a><a href="RESULTS.md">Methods</a></nav>
<div class=grid><a href="rack_A.png"><img src="rack_A.png" alt="Rack A from B/F6"></a>
<a href="rack_B.png"><img src="rack_B.png" alt="Rack B from A/F5"></a></div>
<p>Open either image to enlarge. Each slot combines five independent dense resets. The ±0.10 mm
bias applies to the placement estimate on one world axis at a time. The judge uses the live rack.
A yellow cell passed with a logged tube–divider contact at positive signed separation.
The 120 separate source-lift touches are excluded from placement colors.</p>
<h2>Observed placements</h2><div class=wrap><table><thead><tr>
<th>Series</th><th>Tested</th><th>Strict pass</th><th>Normal</th><th>Light contact</th>
<th>Collision</th><th>Failed</th><th>Pickup touch</th></tr></thead><tbody>''')
    for name, index in [("v1 · "+LABELS[k] if k!="n" else "v1 · nominal",
                         {n:r for n,r in data.items() if r["offset"]==k}) for k in OFFSETS]+[
                       ("v1 total", data), ("Motion", motion), ("Motion + straight ribs", straight)]:
        values = [name, len(index), sum(int(r["strict_pass"]) for r in index.values()), *counts(index),
                  sum(int(r["pickup_touch"]) for r in index.values())]
        html.append("<tr>"+"".join(f"<td>{v}</td>" for v in values)+"</tr>")
    html.append('''</tbody></table></div><p>Motion retests include all 595 changed cases and two unchanged
controls. The straight-rib comparison covers all 360 perimeter trials, the 31 interior contacts and
two center controls. Both sets include all 48 original destination contacts. No missing retest
is counted as a pass. These are paired development checks on the same scene.</p>
<h2 id="replay">Matched replays</h2><small>Left or first is v1. Right or second uses the motion changes alone.
The overlay reports contacts for the trial. Playback uses sampled poses.</small>''')
    for key in ("BC5_xm","BE1_yp","BK5_yp","AK9_yp"):
        r = data[key]
        html.append(f'<details><summary>Rack {r["rack"]} / {r["slot"]} &nbsp; {LABELS[r["offset"]]}'
                    f' &nbsp; · &nbsp; {r["divider_ticks"]} contact ticks in v1</summary><div class=grid>')
        for series, caption in [("v1","v1"),("candidate","Motion")]:
            html.append(f'<div>{caption}<video controls preload="none" src="{series}_{key}.mp4"></video></div>')
        html.append('</div></details>')
    html.append('''<h2 id=events>Destination contact log</h2>
<p>Signed offsets are in world coordinates. Time sums contact ticks at 720 Hz.
The peak is a single-point normal force. The last two columns show the paired outcomes.</p>
<div class=wrap><table><thead><tr><th>Slot</th><th>Offset</th><th>Onset</th><th>Total ms</th>
<th>Peak N</th><th>Min separation µm</th><th>Motion</th><th>Motion + ribs</th></tr></thead><tbody>''')
    for r in sorted(hits, key=lambda row: (row["destination"][:2],int(row["slot"][1:]),row["offset"])):
        k = r["case"]
        values = [r["rack"]+"/"+r["slot"], LABELS[r["offset"]], r["first_divider"],
                  f'{int(r["divider_ticks"])/.72:.1f}', f'{float(r["peak_point_n"]):.3f}',
                  f'{float(r["deepest_um"]):.2f}',short_result(motion[k]),short_result(straight[k])]
        html.append("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in values)+"</tr>")
    html.append('''</tbody></table></div><h2>Outer wall clearance</h2>
<p>Minimum measured distance in mm between a finger rib and the relevant outer wall over
insertion, seating, release and withdrawal. A dash means there was no matched trial.</p>
<div class=wrap><table><thead><tr><th>v1 case</th><th>v1</th><th>Motion</th><th>Motion + ribs</th></tr>
</thead><tbody>''')
    perimeter = sorted([r for r in data.values() if r["rib_gap_mm"]],key=lambda r:float(r["rib_gap_mm"]))
    for r in perimeter[:12]:
        k = r["case"]
        html.append(f'<tr><td>{k}</td><td>{mm(r)}</td><td>{mm(motion.get(k))}</td><td>{mm(straight[k])}</td></tr>')
    html.append('''</tbody></table></div><p>Shown in ascending order for the twelve smallest v1 values.
The motion controller uses simulated in-hand measurements. Gripper strength, real feedback quality
and combined errors still require validation.</p></main></html>''')
    with (root/"index.html").open("x", encoding="utf-8") as f:
        f.write("".join(html))


if __name__ == "__main__":
    main()
