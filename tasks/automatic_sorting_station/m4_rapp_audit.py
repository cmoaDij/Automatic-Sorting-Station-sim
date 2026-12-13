"""Audit the measured conditions and remaining full-task RAPP gaps."""

import argparse
import json
import math
from pathlib import Path

from m2_layout import LIGHTS, PROJECT
from m4_campaign import file_sha256, read_results, read_schedule
from m4_curriculum import PICKUP_SCENE, digest, evidence
from m4_evaluate import summarize
from m4_sensor_timing import extract_timing, sample_timing

M4 = Path("MyResults/M4")
CAMERA_LIGHT = M4 / "development/rapp_camera_light"
PICK_DRIFT = M4 / "development/pick_drift"


def camera_light_results(project, timing):
    directory = project / CAMERA_LIGHT
    schedule = read_schedule(directory / "schedule.json")
    outcome_path = directory / "case_results.json"
    results, _ = read_results([outcome_path], schedule)
    report = json.loads((directory / "report.json").read_bytes())
    if (report["backend"], report["physics_hz"], report["control_hz"]) != (
        "PhysX Direct GPU PGS",
        480,
        120,
    ) or Path(report["scene"]).resolve() != (project / PICKUP_SCENE).resolve():
        raise ValueError(
            "The camera/light pickup report used a different physics profile or scene"
        )
    cases = schedule["cases"]
    timing_run = report["camera_timing"]
    by_id = {row["case_id"]: row for row in results}
    if (
        len(cases) != len(by_id)
        or len(cases) != report["envs"]
        or [row["source"] for row in cases] != report["sources_by_arm_row"]
        or [row["light"] for row in cases] != report["side_light_by_replica"]
        or [row["load"] for row in cases] != report["loads_by_replica"]
    ):
        raise ValueError(
            "The camera/light probe does not account for every measured replica"
        )
    rows = []
    for lane, (case, sample, effective, terminal) in enumerate(
        zip(
            cases,
            timing_run["samples_by_replica"],
            timing_run["effective_age_ms_by_replica"],
            report["terminal_measures"],
            strict=True,
        )
    ):
        result = by_id[case["case_id"]]
        expected = sample_timing(
            timing,
            seed=report["seed"],
            case_id=digest([case.get("pair_id", case["case_id"]), lane]),
        )
        age_ticks = round(sample["frame_age_ms"] * report["control_hz"] / 1000)
        expected_age = (1000 * age_ticks) / report["control_hz"]
        if (
            expected != sample
            or not math.isclose(effective, expected_age)
            or result["address"] != case["source"]
            or result["phase"] != "pickup"
            or result["actor_sha256"] != report["actor_sha256"]
            or result["success"] != terminal["success"]
        ):
            raise ValueError(
                f"Camera/light timing or physical outcome differs for {case['case_id']}"
            )
        rows.append(
            {
                "case_id": case["case_id"],
                "address": case["source"],
                "xy_mm": case["xy_mm"],
                "light": case["light"],
                "side_lamp_gain": LIGHTS[case["light"]],
                "load": case["load"],
                "requested_camera_age_ms": sample["frame_age_ms"],
                "applied_camera_age_ms": effective,
                "recorded_telemetry_pairing_offset_ms": sample[
                    "signed_pairing_offset_ms"
                ],
                "image_timing_source": sample["source"],
                "image_timing_row": sample["sample_index"],
                "actor_sha256": result["actor_sha256"],
                "pickup": terminal,
            }
        )
    return rows


def build_audit(project=PROJECT):
    records = evidence(project)
    timing_path = project / M4 / "sensor_timing.json"
    timing = json.loads(timing_path.read_bytes())
    if timing != extract_timing(project):
        raise ValueError(
            "The camera timing summary differs from the seven real insertion exports"
        )
    local = camera_light_results(project, timing)
    drift_paths = [
        project / PICK_DRIFT / name / "case_result.json"
        for name in ("nominal", "bias_4mm")
    ]
    drift_schedule_path = project / PICK_DRIFT / "schedule.json"
    drift_schedule = read_schedule(drift_schedule_path)
    drift_rows, _ = read_results(drift_paths, drift_schedule)
    drift = summarize(drift_schedule["cases"], drift_rows)["drift"]
    inputs = dict(records["inputs"])
    for path in (
        timing_path,
        drift_schedule_path,
        *drift_paths,
        *(
            project / CAMERA_LIGHT / name
            for name in ("schedule.json", "report.json", "case_results.json")
        ),
    ):
        inputs[path.relative_to(project).as_posix()] = file_sha256(path)
    return {
        "schema": "m4_rapp_audit_v1",
        "input_sha256": inputs | timing["source_sha256"],
        "full_task_operating_conditions": {
            "admitted": [
                condition
                for condition in records["conditions"]
                if condition["admitted"]
            ],
            "unadmitted": [
                condition
                for condition in records["conditions"]
                if not condition["admitted"]
            ],
            "training_sampler_enabled": records["rapp"]["training_sampler_enabled"],
            "range_rule": records["rapp"]["range_rule"],
        },
        "m2_component_only_settings": records["rapp"]["component_tested_settings"],
        "measured_real_insertion_timing": {
            key: timing[key]
            for key in (
                "groups",
                "attempts",
                "frame_age_ms",
                "signed_pairing_offset_ms",
                "command_round_trip_ms",
            )
        },
        "m4_live_pickup_camera_light_probes": {
            "workspace": "registered 11.8 mm fixture",
            "scope": "Combined settings measured for pickup only",
            "timing_replay": "Image age applied on the 120 Hz command clock",
            "rows": local,
        },
        "m4_fixed_heatmap_4mm_comparison": drift,
        "unmeasured_real_distributions": records["rapp"][
            "unmeasured_real_distributions"
        ],
        "unqualified_for_full_task_sampling": [
            "Joint effects of rack XY installation, lighting, stock and camera timing",
            "Exposure, motion blur and image noise beyond the recorded component checks",
            "Real hand-eye recalibration residuals and signed telemetry-pairing replay",
            "GPU PhysX full-task gain/friction variations and scanner-induced carried pose",
            "Real command round-trip latency",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = build_audit()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
        stream.write("\n")
