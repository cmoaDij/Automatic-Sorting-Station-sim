"""Build slot, working-area and one-factor RAPP tables from completed M2 simulator runs."""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from m2_layout import (
    GEOMETRY,
    INSTALLATIONS,
    LIGHTS,
    PROJECT,
    REGISTERED_FIXTURE,
    SCENE,
    SLOTS,
    fixture_directory,
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def csv_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )


def by_slot(rows):
    index = {(r["rack"], r["slot"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate slot in one operating condition")
    return index


def full_grid(rows):
    index = by_slot(rows)
    if set(index) != {(rack, slot) for rack, _, _, slot in SLOTS}:
        raise ValueError("Incomplete 200-address measurement")
    return index


def stable(rows, pose, light):
    frames = sorted(
        (r for r in rows if r["pose"] == pose and r["light"] == light),
        key=lambda r: r["time_from_first_s"],
    )
    return (
        len(frames) >= 3
        and frames[-1]["time_from_first_s"] - frames[0]["time_from_first_s"] >= 0.6
        and all(r["passed"] for r in frames)
    )


def area_plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fields = [
        ("low", "correct_address", "Order match\n0.85× lamp"),
        ("reference", "correct_address", "Order match\n1.00× lamp"),
        ("high", "correct_address", "Order match\n1.15× lamp"),
        ("reference", "pick_lift_path", "Pick + lift\nclearance"),
        ("reference", "place_descent", "Place\ndescent"),
        ("reference", "dense_release_ccd", "Dense release\nCPU CCD"),
        ("reference", "gpu_lift_return_endpoint", "Lift + return\nGPU endpoint"),
        ("reference", "jaw_cycle_ccd", "Grip cycle\nCPU CCD"),
        ("reference", "pick_scanner_path", "Pick to scan\npath"),
        ("reference", "place_scanner_path", "Scan to place\npath"),
        ("reference", "qualified", "Full task\nall checks"),
    ]
    fig, axes = plt.subplots(5, len(fields), figsize=(22, 7))
    colors = ["#cbd2d9", "#d78b66", "#257a66"]
    labels = [
        "Untested / preflight blocked",
        "Failed tested condition",
        "Passed this check",
    ]
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r["layout"], r["light"]][r["rack"], r["slot"]] = r
    for i, name in enumerate(INSTALLATIONS):
        for j, (light, field, title) in enumerate(fields):
            ax = axes[i, j]
            grid = np.zeros((10, 21), float)
            grid[:, 10] = np.nan
            for rack, rr, cc, slot in SLOTS:
                value = grouped[name, light][rack, slot][field]
                grid[rr, cc + (11 if rack == "B" else 0)] = (
                    0 if value is None else 1 + int(value)
                )
            ax.imshow(
                grid,
                cmap=ListedColormap(colors),
                vmin=0,
                vmax=2,
                interpolation="nearest",
            )
            ax.set_yticks([0, 4, 9], ["A", "E", "K"] if j == 0 else [])
            ax.set_xticks([4.5, 15.5], ["Red", "Yellow"] if i == 4 else [])
            ax.tick_params(length=0, labelsize=8)
            for edge in ax.spines.values():
                edge.set_visible(False)
            if j == 0:
                ax.set_ylabel(
                    name.replace("_", " "),
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=8,
                )
            if i == 0:
                ax.set_title(title, fontsize=10)
    fig.suptitle(
        "Sorting station  |  200 addresses per installation",
        fontsize=17,
        x=0.08,
        ha="left",
    )
    fig.legend(
        [Patch(color=c) for c in colors],
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.085, right=0.995, top=0.84, bottom=0.1, hspace=0.14, wspace=0.12
    )
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def wrist_examples(dev, output):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (700, 560), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    cols = [
        ("A_D8_rgb", "Red D8 RGB"),
        ("A_D8", "Red D8 + target"),
        ("B_F5_rgb", "Yellow F5 RGB"),
        ("B_F5", "Yellow F5 + target"),
    ]
    for c, (_, title) in enumerate(cols):
        draw.text((58 + c * 160, 8), title, fill="#17232e", font=font)
    for i, (light, gain) in enumerate(LIGHTS.items()):
        draw.text((3, 108 + i * 171), f"{gain:.2f}×", fill="#17232e", font=font)
        for c, (file, _) in enumerate(cols):
            with Image.open(
                dev / "vision_observed" / light / (file + ".png")
            ) as sample:
                canvas.paste(sample, (54 + c * 160, 36 + i * 171))
    canvas.save(output, quality=94)


def build_tables(dev, output):
    output.mkdir(parents=True, exist_ok=False)
    sources = set()

    def get(name):
        path = dev / name
        sources.add(path)
        return read(path)

    slots = []
    areas = []
    rapp = []
    bias = defaultdict(list)
    single = {}
    for slot in ("D8", "F5", "A1", "K10"):
        single.update(by_slot(get(f"impulse_{slot}/contact.json")))
    cycles = {}
    for filename in sorted(dev.glob("cycle_*/*contact.json")):
        parts = filename.parent.name.removeprefix("cycle_").rsplit("_", 2)
        name, rack, slot = parts if len(parts) == 3 else ("observed", *parts)
        [cycle] = get(filename.relative_to(dev))
        if (rack, slot) != (cycle["rack"], cycle["slot"]):
            raise ValueError("CCD cycle does not match the requested address")
        cycles[name, rack, slot] = cycle
    if any(
        ("observed", rack, slot) not in cycles for rack in "AB" for slot in ("D8", "F5")
    ):
        raise ValueError("The representative D8/F5 CCD jaw cycles are incomplete")
    parallel = get("parallel_measured/parallel.json")
    upper_parallel = get("parallel_256/parallel.json")
    releases = get("release_all/gpu_slots.json")
    release_endpoints = full_grid([r for r in releases if r["parameter"] == "nominal"])
    for name, xy in INSTALLATIONS.items():
        overview_file = f"overview_{name}/overview.json"
        overviews = get(overview_file) if (dev / overview_file).exists() else []
        original = get(f"optical_{name}/survey.json")
        recovery = get(f"wide_{name}/survey.json")
        routes = full_grid(get(f"exit_{name}/routes.json"))
        local_path = f"local_{name}/pick_paths.json"
        checked_pick = (
            full_grid(get(local_path)) if (dev / local_path).is_file() else None
        )
        exchange = get(f"exit_{name}/exchange.json")
        support = full_grid(get(f"support_{name}/contact.json"))
        gr = get(f"grasp_{name}/grip_slots.json")
        local = full_grid([r for r in gr if r["parameter"] == "nominal"])
        for address, row in local.items():
            if (
                row["grasp_trajectory_tested"]
                and row["cleared_mouth"]
                and row["endpoint_candidate"]
                and (name, *address) not in cycles
            ):
                raise ValueError(
                    f"Missing CPU CCD confirmation for GPU candidate {name}/{address}"
                )
        for light, scale in LIGHTS.items():
            root = f"vision_{name}/{light}/"
            reg = get(root + "registration.json")
            tiled = get(root + "heatmaps.json")
            visible = full_grid(tiled) if tiled else {}
            if not tiled and any(r["passed"] for r in reg):
                raise ValueError(
                    f"Missing slot renders for registered lanes at {name}/{light}"
                )
            for parent in ("optical_", "wide_"):
                sources.update((dev / (parent + name)).glob("*_" + light + ".png"))
            sources.update((dev / root).glob("*.png"))
            taught = stable(original, "taught_pair", light)
            left = stable(original, "taught_left", light)
            wide = stable(recovery, "recentered_pair", light)
            approved = {
                r["pose"]
                for r in overviews
                if r["light"] == light
                and r["passed"]
                and r.get("center_visible")
                and r["visible_slots"] == len(SLOTS)
            }
            center_overview = bool(reg) and all(
                r["passed"]
                and r.get("marker") == "center"
                and r.get("certified_overview") in approved
                for r in reg
            )
            condition = []
            for rack, _, _, slot in SLOTS:
                address = rack, slot
                r = routes[address]
                g = local[address]
                c = support[address]
                v = visible.get(address)
                for test in v["bias_tests"] if v else ():
                    bias[test["axis"], test["mm"]].append(
                        (
                            test["in_crop"],
                            np.linalg.norm(test["shift_px"]),
                            test["correct_address"]
                            and test.get("inside_opening", True)
                            and test.get("baseline_admitted", True),
                            test.get("applied_mm", test["mm"]),
                        )
                    )
                cpu_cycle = cycles.get((name, *address))
                isolated = single.get(address) if name == "observed" else None
                tested = g["grasp_trajectory_tested"]
                # An unreachable rim rules out the exchange. A rim approach alone leaves
                # the remainder of a single-arm transfer unverified.
                exchange_reachable = (
                    exchange[rack].get("exchange_path_clear")
                    if exchange[rack]["opposite_final_approach"]
                    else False
                )
                row = {
                    "layout": name,
                    "x_mm": xy[0] * 1000,
                    "y_mm": xy[1] * 1000,
                    "light": light,
                    "side_lamp_scale": scale,
                    "rack": rack,
                    "slot": slot,
                    "taught_pair": taught,
                    "taught_left": left,
                    "recovery_pair": wide,
                    "center_overview": center_overview,
                    "in_crop": v["in_crop"] if v else None,
                    "correct_address": v["correct_address"] if v else None,
                    "ray_error_x_mm": v["ray_error_xy_mm"][0] if v else None,
                    "ray_error_y_mm": v["ray_error_xy_mm"][1] if v else None,
                    "reference_slot_occupied": v["reference_slot_occupied"]
                    if v
                    else None,
                    "projected_u": v["uv"][0] if v else None,
                    "projected_v": v["uv"][1] if v else None,
                    "pick_descent": (
                        r["pick_levels"] >= 2
                        or bool(
                            checked_pick and checked_pick[address]["pick_lift_path"]
                        )
                    ),
                    "pick_lift_path": (
                        checked_pick[address]["pick_lift_path"]
                        if checked_pick
                        else r["pick_levels"] >= 3
                    ),
                    "place_descent": r["place_levels"] >= 2,
                    "place_withdraw_path": r["place_levels"] >= 3,
                    "pick_scanner_path": r["pick_scanner_path"],
                    "place_scanner_path": r["place_scanner_path"],
                    "pick_path_failure": r["pick_failure"],
                    "place_path_failure": r["place_failure"],
                    "gpu_jaw_trajectory_tested": tested,
                    "gpu_tube_lift_mm": g["lift_mm"],
                    "gpu_lift_return_endpoint": g["cleared_mouth"]
                    and g["endpoint_candidate"]
                    if tested
                    else None,
                    "gpu_release_endpoint": release_endpoints[address][
                        "endpoint_candidate"
                    ]
                    if name == "observed"
                    else None,
                    "dense_release_ccd": c["dense_release_pass"],
                    "isolated_release_ccd": isolated["dense_release_pass"]
                    if isolated
                    else None,
                    "jaw_cycle_ccd": cpu_cycle["cycle_pass"] if cpu_cycle else None,
                    "opposite_final_approach": exchange[rack][
                        "opposite_final_approach"
                    ],
                    "opposite_exchange_reachable": exchange_reachable,
                }
                row["qualified"] = all(
                    row[field] is True
                    for field in (
                        "center_overview",
                        "in_crop",
                        "correct_address",
                        "pick_lift_path",
                        "place_withdraw_path",
                        "pick_scanner_path",
                        "place_scanner_path",
                        "dense_release_ccd",
                        "jaw_cycle_ccd",
                        "opposite_exchange_reachable",
                    )
                )
                slots.append(row)
                condition.append(row)
            counts = {
                field: sum(r[field] is True for r in condition)
                for field in (
                    "in_crop",
                    "correct_address",
                    "pick_lift_path",
                    "place_descent",
                    "pick_scanner_path",
                    "place_scanner_path",
                    "gpu_jaw_trajectory_tested",
                    "gpu_lift_return_endpoint",
                    "dense_release_ccd",
                    "jaw_cycle_ccd",
                    "qualified",
                )
            }
            areas.append(
                {
                    "layout": name,
                    "xy_mm": [i * 1000 for i in xy],
                    "installation_source": "observed reference"
                    if name == "observed"
                    else "simulated sensitivity",
                    "lamp_source": "reference simulation of the fixed real lamp"
                    if light == "reference"
                    else "simulated side-lamp variation",
                    "light": light,
                    "taught_pair": taught,
                    "taught_left": left,
                    "recovery_pair": wide,
                    "center_overview": center_overview,
                    "tiled_registered_lanes": sum(r["passed"] for r in reg),
                    "first_view_lanes": sum(r["first_view_pass"] for r in reg),
                    "tiled_total_lanes": len(reg),
                    "counts": counts,
                    "opposite": {
                        k: v["opposite_final_approach"] for k, v in exchange.items()
                    },
                    "admitted": counts["qualified"] == 200,
                }
            )
    csv_table(output / "slots.csv", slots)
    admitted = [
        {"layout": a["layout"], "light": a["light"]} for a in areas if a["admitted"]
    ]
    write(
        output / "catalog.json",
        {
            "schema_version": 1,
            "addresses_per_condition": 200,
            "admitted": admitted,
            "conditions": areas,
        },
    )

    def add(parameter, unit, source, value, passed, total, scope, detail=None):
        rapp.append(
            {
                "parameter": parameter,
                "unit": unit,
                "source": source,
                "value": value,
                "passes": passed,
                "trials": total,
                "criterion": scope,
                "measurement": detail,
            }
        )

    for filename in sorted(dev.glob("adaptive_*/contact.json")):
        [record] = get(filename.relative_to(dev))
        address = f"{record['rack']}_{record['slot']}"
        if filename.parent.name != "adaptive_" + address:
            raise ValueError("Wrist-guided insertion evidence has the wrong address")
        if record.get("trajectory_tested") is False:
            add(
                "wrist_guided_insertion",
                "address",
                "prescreen",
                address,
                0,
                1,
                "full-stock local return to the vacated seat",
                {"reason": record["reason"], "placement_tested": False},
            )
            continue
        motion = record["jaw_cycle"]
        decision = motion.get("insertion_agent")
        if motion["held_throughout"] and decision is None:
            raise ValueError(
                "A successful pickup has no wrist-guided insertion decision"
            )
        sources.update(filename.parent.glob("agent_*.json"))
        sources.update(filename.parent.glob("agent_wrist_*.jpg"))
        sources.update(filename.parent.glob("agent_wrist_*.npz"))
        add(
            "wrist_guided_insertion",
            "address",
            "live simulated wrist RGB-D",
            address,
            int(record["cycle_pass"]),
            1,
            "full-stock local return to the vacated seat",
            {"held": motion["held_throughout"], "decision": decision},
        )

    for a in areas:
        add(
            "installation_and_side_lamp",
            "mm; gain",
            "observed reference with simulated variations",
            [a["xy_mm"], LIGHTS[a["light"]]],
            a["counts"]["qualified"],
            200,
            "full task",
        )
    centered = {address: row for address, row in single.items() if address[1] == "D8"}
    for dx in (-80, -40, 0, 40, 80):
        tests = by_slot(get(f"displaced_D8_{dx}/contact.json")) if dx else centered
        if set(tests) != {("A", "D8"), ("B", "D8")} or any(
            row.get("release_x_um", 0) != dx for row in tests.values()
        ):
            raise ValueError(f"D8 CCD release records do not match {dx} µm")
        add(
            "dense_release_x",
            "µm",
            "single-axis displacement on calibrated CPU CCD",
            dx,
            sum(row["dense_release_pass"] for row in tests.values()),
            len(tests),
            "D8 release, positive floor contact and 0.6 s stable seating",
            {
                rack: {
                    "passed": tests[rack, "D8"]["dense_release_pass"],
                    "centered_control_passed": centered[rack, "D8"][
                        "dense_release_pass"
                    ],
                    "minimum_separation_um": tests[rack, "D8"]["minimum_separation_um"],
                }
                for rack in "AB"
            },
        )
    imaging = get("imaging_review/imaging.json")
    for key in sorted({(r["parameter"], r["value"]) for r in imaging}):
        sample = [r for r in imaging if (r["parameter"], r["value"]) == key]
        add(
            key[0],
            key[0].split("_")[-1],
            "synthetic on native RGB",
            key[1],
            sum(r["passed"] for r in sample),
            len(sample),
            "last-frame marker RMS <= 1 px",
        )
    for (axis, mm), data in sorted(bias.items()):
        vals = np.array([v for _, v, _, _ in data])
        applied = np.array([v for *_, v in data])
        add(
            "heatmap_bias_" + axis,
            "mm",
            "simulated fixture coordinates",
            mm,
            sum(bool(inside and correct) for inside, _, correct, _ in data),
            len(data),
            "visible peak inside crop and addressed opening for bounded runs",
            {
                "shift_px_min_median_max": [vals.min(), np.median(vals), vals.max()],
                "applied_mm_min_median_max": [
                    applied.min(),
                    np.median(applied),
                    applied.max(),
                ],
                "clipped_requests": int((abs(applied - mm) > 1e-5).sum()),
            },
        )
    for row in get("imaging_review/hand_eye.json"):
        add(
            "hand_eye_" + row["parameter"] + "_" + row["axis"],
            row["parameter"].split("_")[-1],
            "synthetic residual",
            row["value"],
            None,
            None,
            "coupled survey and tracking reprojection",
            row["target_shift_px"],
        )
    for row in get("scanner/scanner.json"):
        add(
            row["parameter"],
            row["parameter"].split("_")[-1],
            "simulated held transform",
            row["value"],
            int(row["scanner_sweep_clear"]),
            1,
            "isolated scanner rotation clearance",
            row["reader_band_xyz_bounds_mm"],
        )
    for kind, file in (("release", "gpu_slots.json"), ("grip", "grip_slots.json")):
        baseline = get(f"pair_{kind}_baseline/{file}")
        varied = get(f"pair_{kind}_varied/{file}")
        groups = defaultdict(list)
        for original, change in zip(baseline, varied, strict=True):
            keys = ("rack", "slot", "replica", "paired_parameter", "paired_value")
            if any(original[k] != change[k] for k in keys):
                raise ValueError(
                    "The one-factor runs differ in slot, replica or requested change"
                )

            def success(row, kind=kind):
                return row["endpoint_candidate"] and (
                    kind == "release" or row["cleared_mouth"]
                )

            groups[change["parameter"], change["value"]].append(
                (success(original), success(change))
            )
        for (dim, value), cases in sorted(groups.items()):
            positives = sum(ref for ref, _ in cases)
            survivors = sum(ref and alt for ref, alt in cases)
            add(
                dim,
                {
                    "neighbors": "requested count, limited by available neighbors",
                    "lean_y_deg": "deg",
                    "lateral_x_mm": "mm",
                    "pd_scale": "multiplier",
                    "friction_scale": "multiplier",
                }[dim],
                "same slot and replica in fresh baseline and varied GPU runs",
                value,
                survivors,
                positives,
                "retains baseline endpoint fit"
                if kind == "release"
                else "retains baseline lift and final endpoint fit",
                {
                    "pairs": len(cases),
                    "baseline_pass": positives,
                    "varied_pass": sum(alt for _, alt in cases),
                    "interpretation": "matched positive controls"
                    if positives
                    else "no positive baseline for this setting",
                },
            )
    timing = get("imaging_review/timing.json")
    add(
        "rgb_frame_age",
        "ms",
        "real insertion logs",
        None,
        None,
        timing["unique_rgb_age_ms"]["n"],
        "measured exposure-frame availability age",
        timing["unique_rgb_age_ms"],
    )
    add(
        "camera_rate",
        "Hz",
        "real insertion logs",
        None,
        None,
        timing["groups"],
        "frame numbers and source time",
        timing["observed_camera_hz_by_group"],
    )
    add(
        "command_round_trip",
        "ms",
        "unmeasured",
        None,
        None,
        0,
        "no matched command/acknowledgement timestamps",
    )
    component_settings = {}
    for row in rapp:
        if row["criterion"] == "full task" or row["passes"] is None:
            continue
        setting = component_settings.setdefault(
            row["parameter"],
            {
                "criterion": row["criterion"],
                "unit": row["unit"],
                "passed_all_tested_sites": [],
                "failed_at_one_or_more_sites": [],
                "no_passing_baseline": [],
            },
        )
        key = (
            "passed_all_tested_sites"
            if row["passes"] == row["trials"]
            else "failed_at_one_or_more_sites"
        )
        setting[key if row["trials"] else "no_passing_baseline"].append(row["value"])
    safe = [
        r for r in rapp if r["criterion"] == "full task" and r["passes"] == r["trials"]
    ]
    write(
        output / "rapp.json",
        {
            "schema_version": 1,
            "training_sampler_enabled": bool(admitted),
            "qualified_operating_conditions": admitted,
            "full_task_tested_settings": [r["value"] for r in safe],
            "component_tested_settings": component_settings,
            "range_rule": "Discrete tested settings only. Endpoint passes do not establish continuous intervals or a full-task safe range.",
            "unmeasured_real_distributions": [
                "rack_reinstallation_xy",
                "hand_eye_recalibration",
                "command_round_trip",
            ],
            "real_timing": timing,
            "one_factor_results": rapp,
        },
    )
    csv_table(output / "rapp.csv", rapp)
    area_plot(slots, output / "working_area.png")
    wrist_examples(dev, output / "wrist_examples.jpg")
    write(output / "parallel.json", {"64": parallel, "256": upper_parallel})
    tested_scene = PROJECT / parallel["scene"]
    inputs = [
        SCENE,
        GEOMETRY,
        PROJECT / "MyResults/Wrist_Results/frames.csv",
        PROJECT / "MyResults/M1_visual/review/motion.json",
        *(PROJECT / "MyResults/M2").glob("*.usda"),
        *(PROJECT / "MyResults/M2/inner_grip").glob("*.usda"),
        *(PROJECT / "MyResults/M2/inner_grip/calibrated").glob("*.usda"),
        *tested_scene.parent.glob("*.usd[ac]"),
        *(PROJECT / "insertion_training").rglob("training/samples.jsonl"),
        *(PROJECT / "insertion_training").rglob("contact_feedback.csv"),
    ]
    if fixture_directory(tested_scene) == REGISTERED_FIXTURE:
        inputs.extend(REGISTERED_FIXTURE.glob("*.usda"))
        inputs.append(REGISTERED_FIXTURE.parent / "calibrated/profile/station.usda")
    write(
        output / "inputs.json",
        {
            str(path.relative_to(PROJECT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(inputs)
        },
    )
    with zipfile.ZipFile(
        output / "evidence.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for stage in ("close_fits", "reobservation"):
            sources.update((dev / stage).glob("*.json"))
            sources.update((dev / stage).glob("*.png"))
        for path in sorted(sources):
            archive.write(path, path.relative_to(dev))


def make_report(dev, output):
    import tempfile

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "review"
        build_tables(dev, staged)
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    make_report(a.development, a.output)
