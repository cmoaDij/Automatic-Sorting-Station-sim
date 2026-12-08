"""Compare paired hardware insertion observations with an Isaac Sim replay."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .insertion_pairs import InsertionPair, load_pairs
else:
    from insertion_pairs import InsertionPair, load_pairs

BASELINE_S = 0.5
NEAR_WHITE_THRESHOLD = 250
ROLES = ("blocked", "clear", "recovery")
COLORS = {"blocked": "#b02e2e", "clear": "#2c70ab", "recovery": "#258056"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_record(path):
    if not path.is_file():
        return None
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_trace(path, *, real):
    if path is None or not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    # The replay writes a baseline even if the planner rejects all motion.
    if len(rows) < 2:
        return None

    def column(name):
        return np.array([float(row[name]) if row.get(name) else np.nan for row in rows])

    clock = column("elapsed_s" if real else "simulation_s")
    if not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError(f"Expected increasing finite timestamps in {path}")
    t = clock - clock[0]
    signals = {}
    for joint in range(1, 7):
        prefix = f"joint{joint}_"
        values = column(prefix + ("current_a" if real else "effort_nm"))
        if real:
            values[column(prefix + "new_feedback") != 1] = np.nan
        signals[f"joint{joint}"] = values
    signals["grip"] = column("gripper_force_n" if real else "jaw_force_n")
    extra = {}
    if real:
        for joint in range(1, 7):
            current = signals[f"joint{joint}"]
            torque = column(f"joint{joint}_torque_nm")
            good = np.isfinite(current) & np.isfinite(torque) & (np.abs(current) > 1e-6)
            if np.any(good):
                extra[f"joint{joint}"] = float(np.median(torque[good] / current[good]))
    else:
        extra = {name: column(name) for name in ("flange_z_m", "contact_n")}
    return {"clock": clock, "t": t, "signals": signals, "extra": extra}


def baseline_delta(t, values):
    early = values[(t <= BASELINE_S) & np.isfinite(values)]
    if not len(early):
        return None, np.full(values.shape, np.nan)
    baseline = float(np.median(early))
    return baseline, values - baseline


def first_contact(trace):
    if trace is None:
        return None
    values = trace["extra"]["contact_n"]
    hits = np.flatnonzero(np.isfinite(values) & (values > 0))
    return float(trace["t"][hits[0]]) if hits.size else None


def trace_summary(trace, *, real, event_s=None):
    if trace is None:
        return None
    t, clock = trace["t"], trace["clock"]
    result = {
        "samples": len(t),
        "recorded_first_s": float(clock[0]),
        "recorded_last_s": float(clock[-1]),
        "recorded_duration_s": float(t[-1]),
        "median_sample_hz": float(1 / np.median(np.diff(t))) if len(t) > 1 else None,
        "baseline_duration_s": min(BASELINE_S, float(t[-1])),
        "event_since_first_sample_s": event_s,
        "joint_signal": "hardware motor current (A)"
        if real
        else "PhysX projected joint effort (N m)",
        "grip_signal": "reported hardware gripper force (N)"
        if real
        else "PhysX bilateral jaw force (N)",
        "signals": {},
    }

    def describe(values):
        baseline, delta = baseline_delta(t, values)
        valid = np.flatnonzero(np.isfinite(delta))
        if not valid.size:
            return None
        peak = valid[np.argmax(np.abs(delta[valid]))]
        end = float(t[-1]) if event_s is None else event_s
        pre_event = np.isfinite(delta) & (t >= end - 0.2) & (t <= end + 1e-9)
        return {
            "baseline": baseline,
            "valid_samples": len(valid),
            "raw_min": float(np.min(values[valid])),
            "raw_max": float(np.max(values[valid])),
            "peak_signed_delta": float(delta[peak]),
            "peak_abs_delta": float(abs(delta[peak])),
            "peak_time_since_first_sample_s": float(t[peak]),
            "median_delta_in_200ms_before_event_or_trace_end": (
                float(np.median(delta[pre_event])) if np.any(pre_event) else None
            ),
        }

    for name, values in trace["signals"].items():
        stats = describe(values)
        if stats is not None:
            result["signals"][name] = stats
    if real:
        result["reported_torque_per_current_nm_a"] = trace["extra"]
        result["current_derived_torque_nm"] = {
            joint: describe(trace["signals"][joint] * factor)
            for joint, factor in trace["extra"].items()
        }
    else:
        z = trace["extra"]["flange_z_m"]
        contact = trace["extra"]["contact_n"]
        finite_z = z[np.isfinite(z)]
        finite_contact = contact[np.isfinite(contact)]
        result.update(
            start_flange_z_m=float(finite_z[0]) if finite_z.size else None,
            min_flange_z_m=float(min(finite_z)) if finite_z.size else None,
            first_positive_contact_since_first_sample_s=first_contact(trace),
            peak_contact_n=float(max(finite_contact)) if finite_contact.size else None,
        )
    return result


def load_image(path):
    if not path.is_file():
        return None
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Could not decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def image_stats(image):
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return {
        "width_px": image.shape[1],
        "height_px": image.shape[0],
        "near_white_percentage": float(
            100 * np.mean(np.all(image > NEAR_WHITE_THRESHOLD, axis=2))
        ),
        "gray_percentiles_5_50_95": np.percentile(gray, [5, 50, 95]).tolist(),
    }


def background_shift(before, after):
    """Estimate within-camera image displacement outside the central foreground."""
    if before is None or after is None or before.shape != after.shape:
        return None
    first = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
    height, width = first.shape
    xs = (np.array([40, 290, 375, 600]) / 640 * width).astype(int)
    ys = (np.array([30, 218, 330]) / 480 * height).astype(int)
    mask = np.zeros_like(first)
    mask[ys[0] : ys[2], xs[0] : xs[3]] = 255
    mask[ys[1] : ys[2], xs[1] : xs[2]] = 0
    points = cv2.goodFeaturesToTrack(
        first, maxCorners=180, qualityLevel=0.015, minDistance=12, mask=mask
    )
    if points is None:
        return None
    options = {"winSize": (25, 25), "maxLevel": 3}
    forward, good_forward, _ = cv2.calcOpticalFlowPyrLK(
        first, second, points, None, **options
    )
    backward, good_backward, _ = cv2.calcOpticalFlowPyrLK(
        second, first, forward, None, **options
    )
    round_trip = np.linalg.norm(backward[:, 0] - points[:, 0], axis=1)
    good = (good_forward[:, 0] == 1) & (good_backward[:, 0] == 1) & (round_trip < 0.8)
    shifts = (forward[:, 0] - points[:, 0])[good]
    if len(shifts) < 8:
        return None
    center = np.median(shifts, axis=0)
    return {
        "median_du_dv_px": center.tolist(),
        "norm_px": float(np.linalg.norm(center)),
        "retained_tracks": len(shifts),
        "median_disagreement_px": float(
            np.median(np.linalg.norm(shifts - center, axis=1))
        ),
    }


def save_wrist_sheet(out, cases):
    levels = ("blocked", "retry", "clear")
    columns = [(domain, level) for level in levels for domain in ("real", "sim")]
    titles = ("Blocked precontact", "Blocked retreat", "Clear precontact")
    fig, axes = plt.subplots(
        len(cases), len(columns), figsize=(16, 2.15 * len(cases) + 0.5), squeeze=False
    )
    for row, (episode, target, images) in enumerate(cases):
        for idx, (domain, level) in enumerate(columns):
            axis = axes[row, idx]
            axis.set_axis_off()
            frame = images[domain][level]
            if frame is None:
                axis.text(
                    0.5,
                    0.5,
                    "No frame saved",
                    transform=axis.transAxes,
                    ha="center",
                    color=".45",
                )
            else:
                axis.imshow(frame)
            if row == 0:
                axis.set_title(
                    f"{titles[idx // 2]}\n{'Hardware' if domain == 'real' else 'Isaac Sim'}",
                    fontsize=10,
                )
            if idx == 0:
                axis.text(
                    -0.055,
                    0.52,
                    f"{episode}\n{target}",
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                )
    fig.subplots_adjust(
        left=0.065, right=0.997, bottom=0.008, top=0.960, wspace=0.017, hspace=0.04
    )
    fig.savefig(out / "wrist_comparison.png", dpi=135, facecolor="white")
    plt.close(fig)


def save_feedback_plot(out, episode, traces, real_alert_s):
    fig, axes = plt.subplots(7, 2, figsize=(12.2, 12.3), sharex="col", squeeze=False)
    for col, domain in enumerate(("real", "sim")):
        axes[0, col].set_title(
            "Hardware motor current"
            if domain == "real"
            else "Isaac Sim projected joint effort"
        )
        for row, name in enumerate([f"joint{i}" for i in range(1, 7)] + ["grip"]):
            axis = axes[row, col]
            if row == 6:
                axis.set_ylabel("Grip Δ [N]" if domain == "real" else "Jaw Δ [N]")
            else:
                unit = "A" if domain == "real" else "N m"
                axis.set_ylabel(f"J{row + 1} Δ [{unit}]")
            axis.axhline(0, color=".75", linewidth=0.6)
            if not any(trace is not None for trace in traces[domain].values()):
                axis.text(
                    0.5,
                    0.5,
                    "No trace saved",
                    transform=axis.transAxes,
                    ha="center",
                    color=".45",
                )
            for role, trace in traces[domain].items():
                if trace is None:
                    continue
                _, delta = baseline_delta(trace["t"], trace["signals"][name])
                axis.plot(
                    trace["t"], delta, color=COLORS[role], linewidth=1, label=role
                )
            event = (
                real_alert_s
                if domain == "real"
                else first_contact(traces[domain]["blocked"])
            )
            if event is not None:
                axis.axvline(
                    event,
                    color=".24",
                    linewidth=0.82,
                    linestyle="--",
                    label="Alert" if domain == "real" else "First divider contact",
                )
            axis.grid(alpha=0.2)
            if row == 0 and axis.get_legend_handles_labels()[0]:
                axis.legend(loc="upper left", fontsize=7, ncols=2)
        axes[-1, col].set_xlabel("Seconds since first saved sample")
    fig.suptitle(f"{episode}  |  Each trace centered by its first 0.5 s median")
    fig.tight_layout()
    fig.savefig(out / f"{episode}_feedback.png", dpi=120, facecolor="white")
    plt.close(fig)


def image_displacements(images):
    result = {}
    for level in ("blocked", "retry"):
        shifts = {
            domain: background_shift(images[domain][level], images[domain]["clear"])
            for domain in images
        }
        result[f"{level}_to_clear"] = shifts
    return result


def format_number(value, precision=2):
    return f"{value:.{precision}f}" if value is not None else "—"


def format_shift(value):
    if value is None:
        return "—"
    x, y = value["median_du_dv_px"]
    return f"({x:+.1f}, {y:+.1f})"


def sim_status(case):
    if not case:
        return "—"
    return str(case.get("status") or case.get("outcome") or "Recorded").replace(
        "|", "\\|"
    )


def write_readme(out, cases):
    recovery_saved = any(any(c["simulation"]["recovery"].values()) for c in cases)
    roles = ("clear", "blocked", "recovery") if recovery_saved else ("clear", "blocked")
    role_headers = " | ".join(f"Sim {role}" for role in roles)
    role_rules = " | ".join("---" for _ in roles)
    lines = [
        "# Hardware and simulator insertion comparison",
        "",
        (
            "Each row uses a valid pair from the hardware export. The blocked image was captured before descent. "
            "The retry image was captured after retreat. The hardware clear reference image is also precontact. "
            "All seven hardware clear references lack current traces and images after seating. "
            "A hardware `clear` outcome is a dataset label. See `summary.json` for physical and operator label fields."
        ),
        "",
        (
            "The simulator physically grasps and stages the vial at clearance. The blocked replay adds the hardware "
            "blocked-minus-clear XY offset at the registered simulated target. The aligned replay returns to the center "
            "registered from the measured grasp before the biased attempt. That re-centering provides a physical seating "
            "control. The hardware correction labels and learned policy performance require their own evaluation."
        ),
        "",
        "[Wrist RGB image pairs](wrist_comparison.png) · [Measurements and source files](summary.json)",
        "",
        f"| Episode | Slots | Real correction XY (mm) | {role_headers} | Feedback |",
        f"| --- | --- | ---: | {role_rules} | --- |",
    ]
    for c in cases:
        episode = c["episode"]
        dx, dy = c["real"]["correction_base_xy_mm"]
        status = [sim_status(c["simulation"][role]["result"]) for role in roles]
        lines.append(
            f"| {episode} | {c['source_slot']} → {c['target_slot']} | ({dx:+.2f}, {dy:+.2f}) | "
            f"{' | '.join(status)} | [Six joints and grip]({episode}_feedback.png) |"
        )
    if not any(
        (phase["feedback"] or {}).get("samples", 0) > 1
        for c in cases
        for phase in c["simulation"].values()
    ):
        lines += [
            "",
            "Physical simulation descent telemetry is pending for this study.",
        ]
    replay_errors = [
        (case["episode"], (case["simulation_report"] or {}).get("error"))
        for case in cases
    ]
    if any(error for _, error in replay_errors):
        lines += ["", "Simulator run errors", ""]
        lines += [f"- {episode} — {error}" for episode, error in replay_errors if error]
    lines += [
        "",
        "## Wrist image measurements",
        "",
        (
            "The median image shifts below are computed separately within each camera using tracked background features "
            "outside the central foreground. Positive u points right and positive v points down. The shifts depend on the "
            "viewpoint and scene content. Target surroundings, exposure and gripped-vial appearance can differ. "
            f"Near-white pixels have every RGB channel above {NEAR_WHITE_THRESHOLD} on the 8-bit scale."
        ),
        "",
        (
            "| Episode | Real blocked → clear (px) | Sim blocked → clear (px) | Real retreat → clear (px) | "
            "Sim retreat → clear (px) | Near-white real/sim clear (%) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cases:
        flows = c["image_displacements"]
        shifts = [
            format_shift(flows[comparison][domain])
            for comparison in ("blocked_to_clear", "retry_to_clear")
            for domain in ("real", "sim")
        ]
        whites = [
            format_number((stats or {}).get("near_white_percentage"), 1)
            for stats in (
                c["real"]["images"]["clear"]["statistics"],
                c["simulation_images"]["clear"]["statistics"],
            )
        ]
        lines.append(
            f"| {c['episode']} | {' | '.join(shifts)} | {' / '.join(whites)} |"
        )
    lines += [
        "",
        "## Joint and grip measurements",
        "",
        (
            "The hardware columns show signed measured motor current in amperes. Isaac Sim columns show projected "
            "articulation effort in newton metres. Each curve subtracts that signal's median over its first 0.5 seconds "
            "of retained data. The hardware export starts about two seconds into descent. Chart zero is the first saved "
            "sample on each side. The simulator records from its descent start. The hardware alert and the first "
            "positive simulated divider contact use distinct event definitions. "
            "Grip plots use each system's reported force convention. An amplitude or timing match would require a common "
            "motor, gripper and event calibration."
        ),
        "",
        (
            "| Episode | Hardware alert after first sample (s) | Sim first positive contact (s) | "
            "Hardware blocked J2 peak Δ (A) | Sim blocked J2 peak Δ (N m) | Sim clear J2 peak Δ (N m) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cases:
        real = c["real"]["blocked_feedback"]["statistics"] or {}
        blocked = c["simulation"]["blocked"]["feedback"] or {}
        clear = c["simulation"]["clear"]["feedback"] or {}
        peaks = [
            format_number(
                entry.get("signals", {}).get("joint2", {}).get("peak_signed_delta")
            )
            for entry in (real, blocked, clear)
        ]
        times = [
            format_number(real.get("event_since_first_sample_s")),
            format_number(blocked.get("first_positive_contact_since_first_sample_s")),
        ]
        lines.append(f"| {c['episode']} | {' | '.join([*times, *peaks])} |")
    lines += [
        "",
        "## J2 signed baseline torque",
        "",
        (
            "For a comparison in N m, multiply each hardware current sample by the median ratio of its logged "
            "torque and current. This reproduces the logged conversion convention. The simulator values are raw "
            "projected articulation efforts. Absolute agreement requires verified joint-sign, sensing and motion alignment. "
            "The signed first-0.5-s medians below use different descent segments because the hardware trace starts late. "
            "The JSON includes the ratios, baselines and deltas for all six joints."
        ),
        "",
        "| Episode | Hardware blocked (N m) | Sim blocked (N m) | Sim clear (N m) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for c in cases:
        torque = c["torque_comparison_nm"].get("joint2", {})
        medians = [
            format_number(torque.get(role, {}).get("baseline"))
            for role in ("hardware_blocked", "sim_blocked", "sim_clear")
        ]
        lines.append(f"| {c['episode']} | {' | '.join(medians)} |")
    lines += [
        "",
        (
            "Simulation is development evidence. Field values from each simulator replay and names of the original "
            "hardware traces are retained in [the machine-readable summary](summary.json)."
        ),
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def case_comparison(out, run, pair: InsertionPair):
    episode, directory, blocked, reference = (
        pair.name,
        pair.directory,
        pair.noise,
        pair.clear,
    )
    replay = run / episode
    real_observations = {
        "blocked": blocked["input"]["precontact"],
        "retry": blocked["input"]["retry_plane"],
        "clear": reference["input"]["precontact"],
    }
    real_paths = {
        level: directory / observation["image"]["path"]
        for level, observation in real_observations.items()
    }
    sim_paths = {
        "blocked": replay / "blocked_precontact.png",
        "retry": replay / "blocked_retry.png",
        "clear": replay / "clear_precontact.png",
        "recovery": replay / "recovery_precontact.png",
    }
    paths = {"real": real_paths, "sim": sim_paths}
    images = {
        domain: {level: load_image(path) for level, path in domain_paths.items()}
        for domain, domain_paths in paths.items()
    }
    evidence = {
        domain: {
            level: {
                "source": file_record(path),
                "statistics": image_stats(images[domain][level]),
            }
            for level, path in domain_paths.items()
        }
        for domain, domain_paths in paths.items()
    }
    for level, observation in real_observations.items():
        evidence["real"][level].update(
            flange_pose_m_rad=observation["flange_pose_m_rad"],
            jaw_width_m=observation["gripper_width_m"],
            image_clock=observation["image"],
        )

    real_path = directory / blocked["input"]["contact_feedback"]["path"]
    real_feedback = read_trace(real_path, real=True)
    alert_s = pair.alert_elapsed_s
    alert = (
        alert_s - float(real_feedback["clock"][0])
        if real_feedback is not None
        else None
    )
    real_summary = trace_summary(real_feedback, real=True, event_s=alert)
    sim_feedback = {
        role: read_trace(replay / f"{role}.csv", real=False) for role in ROLES
    }
    save_feedback_plot(
        out, episode, {"real": {"blocked": real_feedback}, "sim": sim_feedback}, alert
    )
    simulation = {}
    for role, trace in sim_feedback.items():
        result = replay / f"{role}.json"
        simulation[role] = {
            "result": read_json(result) if result.is_file() else None,
            "result_file": file_record(result),
            "feedback_file": file_record(replay / f"{role}.csv"),
            "feedback": trace_summary(trace, real=False, event_s=first_contact(trace)),
        }
    relevant_labels = (
        "sample_id",
        "trial_role",
        "sample_kind",
        "obstruction_outcome",
        "detector_result",
        "operator_result",
        "operator_label",
        "physical_success",
        "reference_basis",
    )
    torque = {
        "hardware_blocked": (real_summary or {}).get("current_derived_torque_nm", {})
    }
    torque.update(
        {
            f"sim_{role}": (trial["feedback"] or {}).get("signals", {})
            for role, trial in simulation.items()
        }
    )
    report = replay / "report.json"
    summary = {
        "episode": episode,
        "source_slot": pair.source_slot,
        "target_slot": pair.target_slot,
        "source_files": {
            Path(name).stem: file_record(directory / name)
            for name in ("manifest.json", "samples.jsonl", "pairs.jsonl")
        },
        "pair": {
            "pair_id": pair.pair_id,
            "group_id": pair.group_id,
            "noise_sample_id": blocked["sample_id"],
            "recovery_sample_id": reference["sample_id"],
        },
        "image_displacements": image_displacements(images),
        "torque_comparison_nm": {
            joint: {
                role: {
                    key: values[joint][key] for key in ("baseline", "peak_signed_delta")
                }
                for role, values in torque.items()
                if values.get(joint) is not None
            }
            for joint in (f"joint{i}" for i in range(1, 7))
        },
        "real": {
            "correction_base_xy_mm": [1000 * value for value in pair.delta_xy_m],
            "blocked_minus_clear_base_xyz_mm": [
                1000 * value for value in pair.blocked_minus_clear_xyz_m
            ],
            "images": evidence["real"],
            "labels": {
                name: {key: row.get(key) for key in relevant_labels}
                for name, row in (("blocked", blocked), ("clear", reference))
            },
            "blocked_feedback": {
                "source": file_record(real_path),
                "alert_elapsed_s": alert_s,
                "statistics": real_summary,
            },
        },
        "simulation_report_file": file_record(report),
        "simulation_report": read_json(report) if report.is_file() else None,
        "simulation_images": evidence["sim"],
        "simulation": simulation,
    }
    return summary, (episode, pair.target_slot, images)


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="Hardware insertion_training folder."
    )
    parser.add_argument(
        "--run", required=True, type=Path, help="Simulation replay directory."
    )
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"Replay directory does not exist: {run}")
    sources = load_pairs(args.data)
    out = run / "comparison"
    out.mkdir(exist_ok=True)
    cases, images = zip(*(case_comparison(out, run, source) for source in sources))
    save_wrist_sheet(out, images)
    write_readme(out, cases)
    document = {
        "schema_version": 1,
        "baseline_s": BASELINE_S,
        "baseline_clocks": {
            "hardware": "first saved sample during descent",
            "simulation": "first saved sample at the start of descent",
        },
        "near_white_rgb_channel_above": NEAR_WHITE_THRESHOLD,
        "replay_directory": str(run),
        "cases": cases,
    }
    (out / "summary.json").write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(out / "README.md")


if __name__ == "__main__":
    main()
