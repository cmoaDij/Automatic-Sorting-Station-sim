"""Export a frozen circle-pick actor, its public observer and a CPU replay."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from campaign import HERE, ROOT, digest


PUBLIC = ("station_geometry.py", "station_skills.py", "station_vision.py", "real_visual.py", "vision.py",
          "vial_learning/__init__.py", "vial_learning/cap_measurement.py", "vial_learning/lk_circle.py",
          "vial_learning/goal_pick_observation.py", "vial_learning/goal_pick_policy.py",
          "vial_learning/goal_pick_deploy.py")

CHECK = '''"""Run from an extracted policy package, without any simulator or robot."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from vial_learning.goal_pick_deploy import InstructedPickup
from vial_learning.lk_circle import CirclePick

root = Path(__file__).resolve().parent
for name, digest in json.loads((root / "sha256.json").read_text()).items():
    assert sha256((root / name).read_bytes()).hexdigest() == digest, name
actor = torch.jit.load(str(root / "actor.ts"), map_location="cpu").eval()
with np.load(root / "public_input.npz") as sample, torch.inference_mode():
    rgb = torch.from_numpy(sample["rgb"])
    if "state" in sample:
        actual = actor(rgb, torch.from_numpy(sample["state"]))
    else:
        assert [arg.name for arg in actor.forward.schema.arguments[1:]] == ["rgb"]
        actual = actor(rgb)
    np.testing.assert_allclose(actual.numpy(), sample["expected_action"], rtol=1e-5, atol=1e-6)
    print(f"{len(actual)} recorded public observations matched on CPU. Action dimension: {actual.shape[1]}")
'''


def package(run):
    frozen = json.loads((run / "frozen.json").read_text())
    contract = json.loads((run / "contract.json").read_text())
    color = contract["observation"] == "lk-circle-rgb"
    if contract["observation"] not in ("lk-circle", "lk-circle-rgb"):
        raise ValueError("This package expects continuous optical circle input.")
    attitude = contract.get("attitude", "upright")
    free = attitude == "free"
    src = run / "sealed/source/tasks/automatic_sorting_station"
    files = {}
    sources = PUBLIC + (("vial_learning/rgb_circle.py",) if "vial_learning/rgb_circle.py" in frozen["code"] else ())
    for name in sources:
        if digest(src / name) != frozen["code"][name]:
            raise ValueError(f"Different public source: {name}")
        files[name] = (src / name).read_bytes()
    actor = run / "weights/actor.ts"
    if digest(actor) != frozen["actor_sha256"]:
        raise ValueError("Different frozen actor.")
    files["actor.ts"] = actor.read_bytes()
    calibration = json.loads((ROOT / "real2sim/configs/automatic_sorting_station/v4_station.json").read_text())
    files["camera_rack.example.json"] = json.dumps({k: calibration[k] for k in ("d435", "rack")}, indent=2).encode()
    rows = []
    for trial in sorted((run / "sealed").glob("pick_*/rollout.npz")):
        with np.load(trial) as sample:
            rows.append(tuple(sample[k] for k in ("image", "state", "action")))
        if len(rows) == 5:
            break
    if not rows:
        raise ValueError("The native evaluation has no recorded public decisions to replay.")
    image, state, actions = [np.concatenate(values) for values in zip(*rows)]
    data = io.BytesIO()
    known = {} if contract.get("actor_inputs") == "image" else {"state": state}
    np.savez_compressed(data, rgb=image, expected_action=actions, **known)
    files["public_input.npz"] = data.getvalue()
    files["offline_check.py"] = CHECK.encode()
    method = ("The free command decoder returns world flange XYZ, a world flange rotation matrix and aperture. "
              "Interpolate XYZ and orientation about the calibrated fingertip, with the station's IK and collision checks."
              if free else "The upright command decoder returns world flange XYZ and aperture. Maintain the registered vertical heading.")
    frame_text = ("Pass the raw 640 by 480 wrist BGR image, None for depth, measured flange pose and synchronized timestamp "
                  "as a station_vision.Keyframe. The tube-mouth outline and lifted-shaft check both use color."
                  if color else "Feed unmarked 640 by 480 wrist BGR, aligned depth in metres, measured flange pose and a synchronized timestamp as a station_vision.Keyframe.")
    actor_text = ("The actor accepts one uint8 RGB tensor at 160 by 60. The left half is the previous marked frame "
                  "(black at reset), and the right half is current. The numeric measurements belong to command decoding "
                  "and safety. The lateral coordinates are relative to the optically measured target."
                  if contract.get("actor_inputs") == "image" else "The actor reads the marked color image and the public robot state.")
    files["README.md"] = f"""# Instructed tube pickup, {attitude} wrist

Run `python offline_check.py` after extracting the archive. Dependencies are Python, NumPy, SciPy, OpenCV with ArUco, and CPU PyTorch. The replay uses actual native sensor inputs and recorded deterministic actions.

Start with the same surveyed rack, upright common approach, open jaws and calibrated fingertip as in training. Construct `InstructedPickup` from `vial_learning.goal_pick_deploy` with the frozen actor, calibrated vision, surveyed rack transform, occupied address, fingertip in flange coordinates, body radius and base-from-world transform. An optional first-frame `initial_circle=(u, v, radius)` is in raw sensor pixels. Validate the example calibration against the individual station.

{frame_text} Call `update_frame(frame, gap_m, force_n)` at 30 Hz, including throughout arm and jaw motion. Use measured unfiltered bilateral jaw force in newtons. After a motion completes call `next_command(frame, gap_m, force_n, last_commanded_gap_m)`. {actor_text} Apply the selected aperture before the waypoint. {method}

A return value of `None` signals a sensor-confirmed lift. On a tracking exception stop motion. One checked return to the last visible view is available via `reacquire` when unloaded. Keep the native joint, travel, collision and force limits in the hardware integration. The policy was trained and tested in simulation. No physical robot control or connection is included.
""".encode()
    files["sha256.json"] = json.dumps({k: sha256(v).hexdigest() for k, v in files.items()}, indent=2).encode()
    path = run / "instructed_pick.zip"
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as out:
        for name, content in files.items():
            out.writestr(name, content)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    print(package(cli.parse_args().run.resolve()))
