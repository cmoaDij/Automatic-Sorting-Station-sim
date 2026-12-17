"""Compare measured onset of lift from the full 6 N and 0.125 N controls."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from review import read, rows


def onset(folder):
    data = folder / "data"
    run = read(data / "result.json")
    last = run["events"]["close"]["step"]
    samples = [s for s in rows(data / "ticks.jsonl") if s["step"] >= last and s["phase"] in ("lift", "close")]
    time = np.array([s["step"] - last for s in samples]) * 1000 / run["physics_hz"]
    return time, np.array(
        [
            [
                min(s["pad_N"]),
                s["tilt_deg"],
                s["prism_mm"] * 1000,
                s["divider_N"] * 1000,
            ]
            for s in samples
            if s["prism_mm"] is not None
        ]
    )


def compare(failed, fixed, output):
    t, y = onset(failed)
    t1, y1 = onset(fixed)
    np.testing.assert_array_equal(t, t1[: len(t)])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.125, top=0.79, hspace=0.33, wspace=0.17)
    ink = "#172f42"
    fig.text(
        0.084,
        0.93,
        "A/F5   |   First 21 steps of extraction",
        fontsize=20,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.084,
        0.876,
        "Stock gripper   /   PhysX GPU PGS   /   480 Hz   /   Full survey starts   /   Same 199-vial inventory",
        fontsize=11,
        color=ink,
    )
    labels = (
        "Weaker pad load (N)",
        "Vial tilt (degrees)",
        "Prism clearance (µm)",
        "Divider normal load (mN)",
    )
    for j, ax in enumerate(axes.flat):
        ax.set_title(labels[j], loc="left", weight="bold", color=ink)
        ax.plot(t, y[:, j], "o-", color="#bf412b", label="6 N ceiling", lw=2, markersize=3.5)
        ax.plot(
            t,
            y1[: len(t), j],
            "o-",
            color="#00796c",
            label="0.125 N ceiling",
            lw=2,
            markersize=3.5,
        )
        ax.axhline(0, color="#5e7280", lw=0.7, zorder=0)
        ax.grid(axis="y", lw=0.6, alpha=0.25)
        ax.spines[["right", "left", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#a7b4bb")
        ax.tick_params(colors=ink, length=0, pad=7)
        ax.set_xlim(-0.5, t[-1] + 1)
        if j >= 2:
            ax.set_xlabel("Time since lift command (ms)", color=ink, labelpad=8)
    axes[0, 0].legend(loc="center left", frameon=False, ncol=2)
    axes[1, 0].annotate(
        f"{y[-1, 2]:.2f} µm",
        (t[-1], y[-1, 2]),
        (-88, 15),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#bf412b"},
        color="#bf412b",
        weight="bold",
    )
    fig.savefig(output, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("failed", "fixed", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.failed, args.fixed, args.output)
