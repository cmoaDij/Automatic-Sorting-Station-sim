"""Plot measured transfer errors and single-device scaling from the exported CSV files."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

INK = "#142f45"
MUTED = "#496478"
GREEN = "#007c73"
BLUE = "#2b68a0"
AMBER = "#bd6126"
GRID = "#dce5e9"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "figure.facecolor": "white",
    }
)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def addresses(root):
    rows = table(root / "transfers.csv")
    mixed = [r for r in rows if r["group"] == "mixed"]
    paired = {r["source"]: r for r in rows if r["group"] == "matching"}
    if len(mixed) != 12 or len(paired) != 128:
        raise ValueError("Incomplete transfer records")
    fig = plt.figure(figsize=(14.6, 6.35))
    fig.text(0.045, 0.906, "Final XY error by source address", size=21, weight="bold")
    count = sum(r["success"] == "True" for r in rows)
    fig.text(
        0.045,
        0.85,
        f"Isaac Sim 5.1.0     /     Stock fingers     /     {count} of 140 strict transfers passed     /     All errors in µm",
        size=12,
        color=MUTED,
    )
    cmap = LinearSegmentedColormap.from_list("clearance", ["#ebf5f6", "#95d4cb", "#197f80", "#103e55"])
    norm = Normalize(0, max(float(r["destination_xy_error_mm"]) * 1000 for r in rows))
    letters = "BCDEFGHJ"
    for i, src in enumerate("AB"):
        ax = fig.add_axes([0.045 + 0.333 * i, 0.168, 0.292, 0.57])
        matrix = np.array(
            [
                [float(paired[f"{src}/{l}{j}"]["destination_xy_error_mm"]) * 1000 for j in range(2, 10)]
                for l in letters
            ]
        )
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(f"{src} → {'BA'[i]}    /    matching addresses", pad=11, loc="left", size=12)
        ax.set_xticks(np.arange(8), range(2, 10))
        ax.set_yticks(np.arange(8), list(letters))
        ax.set_xticks(np.arange(0.5, 7.5, 1), minor=True)
        ax.set_yticks(np.arange(0.5, 7.5, 1), minor=True)
        ax.tick_params(which="both", length=0, pad=6)
        ax.grid(which="minor", color="white", lw=1.1)
        for pos, value in np.ndenumerate(matrix):
            rgb = cmap(norm(value))[:3]
            luminance = np.dot(rgb, [0.21, 0.72, 0.07])
            ax.text(
                pos[1],
                pos[0],
                f"{value:.1f}",
                ha="center",
                va="center",
                color=INK if luminance > 0.59 else "white",
                size=9.3,
            )
    cbar = fig.colorbar(image, cax=fig.add_axes([0.045, 0.065, 0.625, 0.017]), orientation="horizontal")
    cbar.ax.tick_params(length=0, labelsize=9)
    ax = fig.add_axes([0.718, 0.105, 0.242, 0.633])
    ax.set_title("Mixed addresses", pad=11, loc="left", size=12)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(mixed) - 0.5)
    for i, row in enumerate(reversed(mixed)):
        value = float(row["destination_xy_error_mm"]) * 1000
        ax.text(0, i, row["source"] + "  →  " + row["destination"], va="center", size=10)
        ax.barh(
            i,
            0.35 * norm(value),
            left=0.445,
            height=0.43,
            color=cmap(norm(value)),
            edgecolor=MUTED,
            linewidth=0.35,
        )
        ax.text(0.985, i, f"{value:.2f}", ha="right", va="center", size=10)
    fig.savefig(root / "media/addresses.png", dpi=165)
    plt.close(fig)


def scaling(root, runs):
    measured = {r["run"]: r for r in table(root / "performance.csv")}
    rows = [measured[p.name] for p in runs]
    if any(r["envs"] != r["distinct_orders"] for r in rows):
        raise ValueError("Expected distinct orders")
    n = np.array([int(r["envs"]) for r in rows])

    def values(field):
        return np.array([float(r[field]) for r in rows])

    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.85), gridspec_kw={"width_ratios": [1.1, 1, 1.18]})
    fig.subplots_adjust(left=0.047, bottom=0.25, right=0.98, wspace=0.235, top=0.735)
    fig.text(0.047, 0.892, "Simulating full stations on a single GPU", weight="bold", size=21)
    fig.text(
        0.047,
        0.835,
        "RTX 5880 Ada     /     PhysX GPU at 480 Hz     /     Distinct transfers from the survey through 20 final inspections",
        size=12,
        color=MUTED,
    )
    for ax in axes:
        ax.set_xticks(x, [str(count) for count in n])
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Stations", labelpad=9)
        ax.set_xlim(-0.53, len(x) - 0.47)
    left, mid, right = axes
    t = values("throughput_per_hour")
    left.set_title("Completed transfers per hour", loc="left", pad=14)
    left.set_ylim(0, max(t) * 1.2)
    left.bar(x, t, width=0.63, color=[GREEN if y == max(t) else BLUE for y in t])
    for i, y in enumerate(t):
        left.text(i, y + max(t) * 0.028, f"{y:.1f}", ha="center", size=9.2, weight="bold")
    gb = values("device_peak_MiB") / 1024
    limit = values("device_total_MiB")[0] / 1024
    mid.set_title("Peak device memory, GiB", loc="left", pad=14)
    mid.bar(x, gb, width=0.63, color=GREEN)
    mid.set_ylim(0, limit * 1.15)
    mid.axhline(limit, ls="--", lw=1, color=AMBER)
    mid.text(-0.45, limit + 0.8, f"Capacity  {limit:.1f}", size=9.2, color=AMBER)
    for i, y in enumerate(gb):
        mid.text(i, y + 1, f"{y:.1f}", ha="center", size=9.2)
    right.set_title("Share of elapsed time, %", loc="left", pad=14)
    wall = values("wall_s") / n
    motion = values("motion_s") / n
    solve = values("world_step_s") / n
    for series, color, label, base in [
        (solve, BLUE, "World step", np.zeros_like(wall)),
        (motion - solve, GREEN, "Other motion", solve),
        (wall - motion, "#ecb883", "Startup and exit", motion),
    ]:
        right.bar(x, 100 * series / wall, bottom=100 * base / wall, width=0.63, label=label, color=color)
    right.set_ylim(0, 102)
    for i, y in enumerate(100 * solve / wall):
        right.text(i, y / 2, f"{y:.0f}%", ha="center", va="center", size=9.2, color="white", weight="bold")
    right.legend(
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.03, -0.225),
        fontsize=8.7,
        handlelength=1.2,
        columnspacing=1.1,
    )
    fig.text(
        0.047,
        0.081,
        "Each bar represents one full launch. The green bar at left marks the highest measured rate.",
        color=MUTED,
        size=10.6,
    )
    fig.text(
        0.047,
        0.038,
        "Batch latency includes setup, contacts, continuous checking, trace writing and teardown.",
        color=MUTED,
        size=10.6,
    )
    fig.savefig(root / "media/scaling.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("scaling_runs", type=Path, nargs="+")
    args = p.parse_args()
    addresses(args.root)
    scaling(args.root, args.scaling_runs)
