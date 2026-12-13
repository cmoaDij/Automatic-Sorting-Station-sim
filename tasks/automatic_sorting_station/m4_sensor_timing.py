"""Extract and sample paired wrist timing from the real insertion observations."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


PROJECT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = PROJECT / "MyResults/M4/sensor_timing.json"


def _distribution(values):
    return {"n": len(values), "minimum": min(values), "median": median(values), "maximum": max(values)}


def extract_timing(project=PROJECT):
    """Read one observed age and signed pairing offset per episode, view and device frame."""
    sources = sorted((project / "insertion_training").rglob("training/samples.jsonl"))
    inputs = {}
    groups = set()
    observations = {}
    attempts = 0
    for path in sources:
        relative = path.relative_to(project).as_posix()
        data = path.read_bytes()
        inputs[relative] = hashlib.sha256(data).hexdigest()
        for line in data.splitlines():
            attempt = json.loads(line)
            attempts += 1
            group = attempt["group_id"]
            groups.add(group)
            for view, record in attempt["input"].items():
                if not isinstance(record, dict) or not record.get("valid") or "image" not in record:
                    continue
                image = record["image"]
                used, received = record["host_monotonic_s"], image["host_monotonic_s"]
                age = used - received
                offset = image["telemetry_delta_s"]
                frame = image["source_frame_number"]
                if (not math.isfinite(age) or age < 0 or not math.isfinite(offset)
                        or not math.isclose(age, image["age_s"], rel_tol=0, abs_tol=1e-9)):
                    raise ValueError(f"Inconsistent timing for {attempt['sample_id']} {view}")
                sample = {
                    "source": relative, "group_id": group, "attempt_id": attempt["sample_id"],
                    "view": view, "source_frame_number": frame,
                    "source_timestamp_ms": image["source_timestamp_ms"],
                    "frame_host_monotonic_s": received, "view_host_monotonic_s": used,
                    "nearest_available_telemetry_sequence": image["nearest_available_telemetry_sequence"],
                    "frame_age_ms": age * 1000, "signed_pairing_offset_ms": offset * 1000,
                }
                identity = (group, view, frame)
                previous = observations.get(identity)
                if previous is not None:
                    if any(previous[key] != sample[key] for key in (
                        "frame_host_monotonic_s", "source_timestamp_ms",
                    )):
                        raise ValueError(f"Conflicting records for source frame {identity}")
                    if previous["view_host_monotonic_s"] <= used:
                        continue
                observations[identity] = sample

    if not observations:
        raise ValueError("No paired wrist timing observation found in the real insertion exports")
    pairs = [observations[key] for key in sorted(observations)]
    views = sorted({sample["view"] for sample in pairs})
    return {
        "schema_version": 1, "source_sha256": inputs, "groups": len(groups), "attempts": attempts,
        "timestamp_definitions": {
            "source_timestamp_ms": "Device image timestamp as exported, kept in its original clock domain.",
            "frame_host_monotonic_s": "Host monotonic timestamp attached to the received wrist image.",
            "view_host_monotonic_s": "Host monotonic timestamp of the selected insertion view.",
            "frame_age_ms": "Selected view time minus image receipt time on the same host monotonic clock.",
            "signed_pairing_offset_ms": "Exported telemetry_delta_s for the nearest available telemetry sequence with its recorded sign preserved.",
            "command_round_trip_ms": "Command issue to acknowledgement timing, unavailable in these exports.",
        },
        "deduplication": "Keep the earliest valid observation for each episode, view and source frame number.",
        "sampler": "Uniform over paired observed rows, fixed per case by SHA-256 of the seed and case identity.",
        "command_round_trip_ms": None,
        "views": {view: sum(sample["view"] == view for sample in pairs) for view in views},
        "frame_age_ms": _distribution([sample["frame_age_ms"] for sample in pairs]),
        "signed_pairing_offset_ms": _distribution([sample["signed_pairing_offset_ms"] for sample in pairs]),
        "paired_observations": pairs,
    }


def sample_timing(evidence, *, seed, case_id):
    """Use one measured age and its original paired offset for an entire case."""
    pairs = evidence["paired_observations"]
    key = json.dumps([seed, case_id], separators=(",", ":"), allow_nan=False).encode()
    index = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(pairs)
    return {**pairs[index], "sample_index": index}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SUMMARY_PATH)
    args = parser.parse_args()
    timing = extract_timing()
    with args.output.open("x") as output:
        json.dump(timing, output, indent=2, allow_nan=False)
        output.write("\n")
