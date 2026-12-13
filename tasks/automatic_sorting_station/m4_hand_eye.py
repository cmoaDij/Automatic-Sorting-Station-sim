"""Apply one archived synthetic hand-eye residual to the pickup estimator."""

import csv
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from m2_layout import GEOMETRY, PROJECT, SLOTS
from m4_curriculum import RAPP


PROFILES = {
    f"{kind}-{axis}-{sign}": (kind, unit, axis, direction * size)
    for kind, unit, size in (("translation", "mm", 1.0), ("rotation", "deg", 0.25))
    for axis in "xyz"
    for sign, direction in (("minus", -1), ("plus", 1))
}
EVIDENCE = RAPP / "rapp.csv"


def pickup_estimator(name):
    """Recover the signed optical-frame perturbation and its synthetic evidence."""
    from perception.vision import WristVision

    kind, unit, axis, value = PROFILES[name]
    index = "xyz".index(axis)
    parameter = f"hand_eye_{kind}_{unit}_{axis}"
    archive = (PROJECT / EVIDENCE).read_bytes()
    row = next(row for row in csv.DictReader(archive.decode().splitlines())
               if row["parameter"] == parameter and float(row["value"]) == value)
    trials = 2 * len(SLOTS)
    if (row["source"], row["unit"], int(row["passes"]), int(row["trials"])) != ("synthetic residual", unit, trials, trials):
        raise ValueError(f"The coupled synthetic M2 address screen does not support {name}")

    delta = np.eye(4)
    if kind == "translation":
        delta[index, 3] = value / 1000
    else:
        delta[:3, :3] = Rotation.from_rotvec(np.eye(3)[index] * np.deg2rad(value)).as_matrix()
    calibration = GEOMETRY.read_bytes()
    vision = WristVision(json.loads(calibration)["geometry"])
    return {
        "name": name,
        "scope": "development estimator only",
        "physical_remount_distribution": "unmeasured",
        "perturbation_frame": "D435 color optical",
        "delta_color_optical": delta.tolist(),
        "estimator_flange_from_color_optical": (vision.flange_from_camera @ delta).tolist(),
        "calibration_sha256": hashlib.sha256(calibration).hexdigest(),
        "synthetic_evidence": {
            "archive": str(EVIDENCE), "archive_sha256": hashlib.sha256(archive).hexdigest(),
            "parameter": parameter, "unit": unit, "signed_value": value,
            "passes": trials, "trials": trials, "criterion": row["criterion"], "source": row["source"],
        },
    }
