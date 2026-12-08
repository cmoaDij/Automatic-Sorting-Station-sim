"""Check one-axis held-vial offsets at the calibrated scanner with both arms present."""

import json

import numpy as np
from scipy.spatial.transform import Rotation


def run(args):
    from m2_layout import ROOT
    from motion import CollisionScene, MotionError, pose
    from piper_eaik import AnalyticPiper
    from pxr import Usd
    from v4_sequence import SCANNER_JOINTS

    stage = Usd.Stage.Open(str(args.scene.resolve()))
    robot = AnalyticPiper(stage)
    guard = CollisionScene(stage, robot, "/World/Tubes/Rack_A_R01_C01", "")
    scanner = pose(stage, ROOT + "/BarcodeScanner/ReadingView")
    camera_from_world = np.linalg.inv(scanner)
    rotation = robot.flange(SCANNER_JOINTS)[:3, :3]
    jaw = robot.opening(0.007)
    held = np.eye(4)
    held[:3, :3] = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    held[:3, 3] = robot.grasp_in_flange + [0, 0, 0.039583]
    band = np.array([0.0, 0.0, 0.0172, 1.0])
    records = []
    for parameter, values in (
        ("scan_lateral_x_mm", [-2, -1, 0, 1, 2]),
        ("scan_tilt_y_deg", [-3, -1, 0, 1, 3]),
    ):
        for value in values:
            perturbed = held.copy()
            if parameter == "scan_lateral_x_mm":
                perturbed[0, 3] += value / 1000
            else:
                tilt = Rotation.from_euler("y", value, degrees=True).as_matrix()
                perturbed[:3, :3] = tilt @ held[:3, :3]
                perturbed[:3, 3] = robot.grasp_in_flange + tilt @ (
                    held[:3, 3] - robot.grasp_in_flange
                )
            # Preserve the commanded pose between probes. Only the physical tube moves.
            checked = False
            reasons = []
            ranges = []
            for distance, rise in (
                (0.106, 0.012),
                (0.125, 0.012),
                (0.106, 0.020),
                (0.125, 0.020),
            ):
                aim = scanner @ np.array([0.0, rise, -distance, 1.0])
                try:
                    q = robot.solve(
                        aim[:3] - rotation @ (held @ band)[:3], rotation, SCANNER_JOINTS
                    )
                    travel = np.r_[
                        np.linspace(
                            q[5], -2.7, 1 + int(np.ceil(abs(q[5] + 2.7) / 0.02))
                        ),
                        np.linspace(-2.7, 2.7, 271),
                    ]
                    measured = []
                    for value_q in travel:
                        q[5] = value_q
                        flange = robot.flange(q)
                        if (
                            np.linalg.cond(
                                np.vstack(robot.point_jacobians(q, flange[:3, 3]))
                            )
                            > 30
                        ):
                            raise MotionError("Jacobian condition")
                        guard.require_clear(q, jaw, holding=perturbed)
                        measured.append(
                            1000 * (camera_from_world @ flange @ perturbed @ band)[:3]
                        )
                    ranges = [
                        np.min(measured, axis=0).tolist(),
                        np.max(measured, axis=0).tolist(),
                    ]
                    checked = True
                    break
                except MotionError as e:
                    reasons.append(str(e))
            records.append(
                {
                    "parameter": parameter,
                    "value": value,
                    "scanner_sweep_clear": checked,
                    "reader_band_xyz_bounds_mm": ranges,
                    "failures": reasons,
                }
            )
    (args.output / "scanner.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    from m2_run import execute

    execute(run)
