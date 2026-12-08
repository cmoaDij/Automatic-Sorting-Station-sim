"""Compare the final gripper mount and seated height with local hardware photographs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from m2_layout import GEOMETRY, PROJECT, positions
from motion import Piper, apply, pose
from pxr import Usd, UsdGeom
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Each pair marks the center of the red K10 cap and its adjacent top rim corner.
# The original SDGS photographs were rectified onto the plane documented below.
K10_MARKS = {
    227: ((242, 292), (288, 352)),
    228: ((261, 260), (302, 310)),
    234: ((170, 150), (203, 190)),
    235: ((170, 113), (202, 145)),
    237: ((150, 47), (182, 69)),
    240: ((237, 74), (276, 99)),
    241: ((166, 65), (202, 80)),
}


def measure_rim(stage):
    cameras = json.loads((PROJECT / "MyResults/M1/evidence/cameras.json").read_text())
    cell = positions(stage)[99]
    rays = [[], []]
    evidence = []
    for view, marks in K10_MARKS.items():
        camera = cameras[f"sdgs_{view}.jpg"]
        world_to_cv = np.array(camera["world_to_camera"])
        center = -world_to_cv[:3, :3].T @ world_to_cv[:3, 3]
        observations = []
        for i, (u, v) in enumerate(marks):
            point = cell + [(u - 178) * 0.00018, -(v - 178) * 0.00018, 0.0186]
            ray = point - center
            rays[i].append((center, ray / np.linalg.norm(ray)))
            pixel = np.array(camera["K"]) @ (
                world_to_cv[:3, :3] @ point + world_to_cv[:3, 3]
            )
            observations.append((pixel[:2] / pixel[2]).tolist())
        evidence.append(
            {
                "image": f"sdgs_{view}.jpg",
                "cap_center_uv": observations[0],
                "rim_corner_uv": observations[1],
            }
        )

    def fit(group):
        def error(point):
            return np.array(
                [1000 * (point - c - d * (d @ (point - c))) for c, d in group]
            )

        fitted = least_squares(
            lambda x: error(x).ravel(),
            cell + [0, 0, 0.0186],
            loss="soft_l1",
            f_scale=0.4,
        )
        return fitted.x, np.linalg.norm(error(fitted.x), axis=1)

    (cap, ec), (rim, er) = [fit(group) for group in rays]
    excluded = []
    for i in range(len(evidence)):
        a, b = [fit(group[:i] + group[i + 1 :])[0] for group in rays]
        excluded.append(float(1000 * (b[2] - a[2])))
    return {
        "physical_address": "red K10",
        "coordinates": "Undistorted 800 x 600 reference pixels",
        "observations": evidence,
        "cap_world_m": cap.tolist(),
        "rim_world_m": rim.tolist(),
        "recess_mm": float(1000 * (rim[2] - cap[2])),
        "leave_one_view_out_recess_mm": excluded,
        "cap_ray_residuals_mm": ec.tolist(),
        "rim_ray_residuals_mm": er.tolist(),
    }


def finger_mask(stage, model, width, camera, intrinsic):
    world = model.bodies(np.zeros(6), width)
    to_camera = np.linalg.inv(model.flange(np.zeros(6)) @ camera)
    mask = np.zeros((480, 640), np.uint8)
    for finger in sorted(model.fingers):
        finger_from_world = np.linalg.inv(pose(stage, finger))
        for prim in Usd.PrimRange(stage.GetPrimAtPath(finger + "/FingerCAD")):
            if not prim.IsA(UsdGeom.Mesh) or (
                prim.GetName() != "Surface"
                and not prim.GetName().startswith("InnerPad_")
            ):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = apply(
                to_camera
                @ world[finger]
                @ finger_from_world
                @ pose(stage, prim.GetPath()),
                np.asarray(mesh.GetPointsAttr().Get()),
            )
            projected = points @ intrinsic.T
            uv = np.rint(projected[:, :2] / projected[:, 2, None]).astype(np.int32)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            start = 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                face = indices[start : start + count]
                if np.all(points[face, 2] > 0.002):
                    cv2.fillConvexPoly(mask, uv[face], 255)
                start += count
    return mask


def compare_fingers(stages):
    data = json.loads(GEOMETRY.read_text())["geometry"]["d435"]
    optical = np.array(data["sdk_flange_from_color_optical"])
    optical[:3, :3] = Rotation.from_matrix(optical[:3, :3]).as_matrix()
    models = [Piper(s) for s in stages]
    masks = {}
    records = []
    preview = None
    for f in sorted((PROJECT / "insertion_training").rglob("training/samples.jsonl")):
        sample = json.loads(f.read_text().splitlines()[0])
        obs = sample["input"]["precontact"]
        width = obs["gripper_width_m"]
        imagepath = f.parent / obs["image"]["path"]
        image = cv2.imread(str(imagepath))
        xs = (306, 375)
        if width not in masks:
            masks[width] = [
                finger_mask(s, m, width, optical, np.array(data["intrinsics_px"]))
                for s, m in zip(stages, models, strict=True)
            ]
        rows = []
        for x in xs:
            # The outer part of each black tip stays visible beside the held tube.
            column = image[:, x - 1 : x + 2].mean(axis=(1, 2))
            y = np.arange(306, 341)
            rows.append(int(y[np.argmax(column[y - 2] - column[y + 2])]))
        modeled = [
            [int(np.flatnonzero(mask[:, x])[0]) for x in xs] for mask in masks[width]
        ]
        records.append(
            {
                "image": str(imagepath.relative_to(PROJECT)),
                "slot": sample["slot"],
                "loaded_width_mm": 1000 * width,
                "columns_px": xs,
                "hardware_edge_y_px": rows,
                "shortened_edge_y_px": modeled[0],
                "cad_mount_edge_y_px": modeled[1],
            }
        )
        if sample["slot"] == "J5":
            panels = []
            for mask, label in [
                (None, "Hardware"),
                (masks[width][0], "113 mm mount"),
                (masks[width][1], "Original CAD mount"),
            ]:
                view = image.copy()
                if mask is not None:
                    contours, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(view, contours, -1, (0, 255, 255), 1)
                view = view[238:, 171:499].copy()
                cv2.rectangle(view, (0, 0), (view.shape[1], 25), (35, 35, 35), -1)
                cv2.putText(
                    view,
                    label,
                    (7, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(view)
            preview = np.hstack(panels)
    return {
        "mechanical_grasp_datum_mm": [
            float(m.grasp_in_flange[2] * 1000) for m in models
        ],
        "application_tcp_mm": 1000
        * json.loads(GEOMETRY.read_text())["geometry"]["robot"]["tcp_offset_m"],
        "frames": records,
    }, preview


def run(parent, scene, out):
    out.mkdir(exist_ok=False, parents=True)
    stages = [Usd.Stage.Open(str(p.resolve())) for p in (parent, scene)]
    grips, preview = compare_fingers(stages)
    (out / "registration.json").write_text(
        json.dumps(
            {"red_box_rim": measure_rim(stages[1]), "finger_mount": grips}, indent=2
        )
        + "\n"
    )
    cv2.imwrite(str(out / "finger_comparison.jpg"), preview)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("short_mount_scene", "observed_scene", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.short_mount_scene, args.observed_scene, args.output)
