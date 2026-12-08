"""Load the labelled insertion pairs from a V4 schema-version 5 export."""

import json
import re
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path


@dataclass(frozen=True)
class InsertionPair:
    name: str
    directory: Path
    group_id: str
    source_slot: str
    target_slot: str
    pair_id: str
    noise: dict
    clear: dict
    blocked_minus_clear_xyz_m: tuple[float, float, float]
    delta_xy_m: tuple[float, float]
    alert_elapsed_s: float


def _read_rows(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _index(rows, field):
    index = {}
    for row in rows:
        key = row[field]
        if not isinstance(key, str) or not key.strip() or key in index:
            raise ValueError(f"Missing or duplicate {field}: {key!r}")
        index[key] = row
    return index


def _numbers(values, count, field):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != count
        or any(
            type(value) not in (int, float) or not isfinite(value) for value in values
        )
    ):
        raise ValueError(f"{field} must contain {count} finite numbers.")
    return tuple(float(value) for value in values)


def _evidence_file(directory, metadata):
    relative = Path(metadata["path"])
    path = (directory / relative).resolve()
    if (
        relative.is_absolute()
        or not path.is_relative_to(directory)
        or not path.is_file()
    ):
        raise ValueError(f"Missing or invalid evidence file: {relative}")


def _observed_pose(directory, sample, phase):
    observation = sample["input"][phase]
    if observation["valid"] is not True:
        raise ValueError(f"{sample['sample_id']} has an invalid {phase} observation.")
    _evidence_file(directory, observation["image"])
    return _numbers(observation["flange_pose_m_rad"], 6, f"{phase} flange pose")


def _load_episode(folder):
    directory = (folder / "training").resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    samples = _index(_read_rows(directory / "samples.jsonl"), "sample_id")
    pairs = _index(_read_rows(directory / "pairs.jsonl"), "pair_id")
    valid = [row for row in pairs.values() if row["valid"] is True]
    if (
        manifest["schema_version"] != 5
        or manifest["status"] != "completed"
        or manifest["target_unit"] != "metres"
        or manifest["target_frame"] != "base"
        or manifest["reference_valid"] is not True
    ):
        raise ValueError(
            "Expected a completed schema-version 5 export in base-frame metres."
        )
    if (
        manifest["samples"] != len(samples)
        or manifest["pairs"] != len(pairs)
        or manifest["valid_pairs"] != len(valid)
        or len(valid) != 1
    ):
        raise ValueError(
            "Manifest counts must match the records and identify one valid pair."
        )

    group = manifest["group_id"]
    source, target = manifest["source_slot"], manifest["target_slot"]
    if not isinstance(group, str) or not group.strip():
        raise ValueError("Expected a nonempty group ID.")
    if not all(
        re.fullmatch(r"[ABCDEFGHJK](?:[1-9]|10)", slot) for slot in (source, target)
    ):
        raise ValueError("Expected valid source and target slot names.")
    if any(row["group_id"] != group for row in (*samples.values(), *pairs.values())):
        raise ValueError("The records disagree with the manifest group ID.")
    indices = [row["attempt_index"] for row in samples.values()]
    if len(indices) != len(set(indices)) or any(
        type(i) is not int or i < 1 for i in indices
    ):
        raise ValueError("Expected unique positive attempt indices.")
    if any(
        row["slot"] != target or row["schema_version"] != 5 for row in samples.values()
    ):
        raise ValueError(
            "The sample target slot or schema disagrees with the manifest."
        )

    pair = valid[0]
    noise, clear = samples[pair["noise_sample_id"]], samples[pair["recovery_sample_id"]]
    if (
        noise["trial_role"] != "noise"
        or noise["obstruction_outcome"] != "blocked"
        or noise["obstruction_valid"] is not True
        or noise["regression_valid"] is not True
        or clear["obstruction_outcome"] != "clear"
        or clear["obstruction_valid"] is not True
        or clear["success_valid"] is not True
        or noise["attempt_index"] >= clear["attempt_index"]
        or noise["reference_attempt_index"] != clear["attempt_index"]
        or noise["round_index"] != pair["round_index"]
        or clear["round_index"] != pair["round_index"]
    ):
        raise ValueError(
            "The pair must link a blocked noise attempt to its valid clear reference."
        )
    if noise["xy_label_basis"] != "successful_trial_start_minus_retry_plane":
        raise ValueError("Unknown label basis for the retry-plane correction.")

    precontact = _observed_pose(directory, noise, "precontact")
    retry = _observed_pose(directory, noise, "retry_plane")
    reference = _observed_pose(directory, clear, "precontact")
    perturbation = tuple(
        blocked - aligned for blocked, aligned in zip(precontact[:3], reference[:3])
    )
    correction = _numbers(noise["delta_xy_m"], 2, "retry-plane delta_xy_m")
    # The source pose coordinates are exported at micrometre resolution.
    if any(
        not isclose(delta, aligned - saved, abs_tol=1e-6)
        for delta, aligned, saved in zip(correction, reference[:2], retry[:2])
    ):
        raise ValueError(
            "delta_xy_m is inconsistent with the recorded retry and clear poses."
        )

    feedback = noise["input"]["contact_feedback"]
    _evidence_file(directory, feedback)
    (alert,) = _numbers([feedback["alert_elapsed_s"]], 1, "alert time")
    if feedback["status"] != "available" or alert < 0:
        raise ValueError(
            "Expected available contact feedback with a nonnegative alert time."
        )
    return InsertionPair(
        name=folder.name,
        directory=directory,
        group_id=group,
        source_slot=source,
        target_slot=target,
        pair_id=pair["pair_id"],
        noise=noise,
        clear=clear,
        blocked_minus_clear_xyz_m=perturbation,
        delta_xy_m=correction,
        alert_elapsed_s=alert,
    )


def load_pairs(data: Path) -> list[InsertionPair]:
    """Read one labelled noise/clear pair per episode from either export directory."""
    data = data.expanduser().resolve()
    nested = data / "insertion_training"
    if nested.is_dir():
        data = nested
    folders = sorted(
        (
            path
            for path in data.glob("episode*")
            if path.is_dir() and re.fullmatch(r"episode[1-9][0-9]*", path.name)
        ),
        key=lambda path: int(path.name[7:]),
    )
    if not folders:
        raise ValueError(f"No episode directories found in {data}.")
    pairs = []
    for folder in folders:
        try:
            pairs.append(_load_episode(folder))
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"{folder}: {exc}") from exc
    if len({pair.group_id for pair in pairs}) != len(pairs):
        raise ValueError(f"Multiple episodes use the same group ID in {data}.")
    return pairs
