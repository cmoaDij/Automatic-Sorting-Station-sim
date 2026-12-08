"""Register the SDGS reconstruction to V2 using the printed outer marker corners."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from pxr import Usd, UsdGeom

HERE = Path(__file__).resolve().parents[2]
PARENT = HERE / "versions/v2/eight_lobe_socket/open/automatic_sorting_station.usda"
# Conservative occupied volumes in station metres, checked against the masked photo previews.
EXCLUSIONS = [
    [[0.057, -0.13, 0.831], [0.41, 0.125, 1.037]],  # stocked boxes and open covers
    [[0.12, 0.106, 0.774], [0.38, 0.818, 1.11]],  # photographed arm
    [[0.57, 0.08, 0.849], [0.78, 0.46, 0.94]],  # closed green box on transfer table
]
HOLDOUT = {"sdgs_229.jpg", "sdgs_238.jpg"}


def triangulate(projections, pixels):
    system = np.vstack(
        [np.stack((uv[0] * p[2] - p[0], uv[1] * p[2] - p[1])) for p, uv in zip(projections, pixels, strict=True)]
    )
    point = np.linalg.svd(system)[2][-1]
    return point[:3] / point[3]


def align(src, dst):
    """Least-squares, orientation-preserving similarity, row point layout."""
    src0, dst0 = src - src.mean(0), dst - dst.mean(0)
    u, singular, vt = np.linalg.svd(dst0.T @ src0)
    sign = np.array([1, 1, np.linalg.det(u @ vt)])
    rotation = (u * sign) @ vt
    scale = (singular * sign).sum() / np.square(src0).sum()
    return rotation, scale, dst.mean(0) - scale * rotation @ src.mean(0)


def prepare(capture, output):
    output.mkdir(parents=True, exist_ok=False)
    model = pycolmap.Reconstruction(capture / "sparse/0")
    stage = Usd.Stage.Open(str(PARENT))
    rack = np.asarray(
        UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Workstation/RackFrame"))
    ).T
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners_sfm, corners_world, views = [], [], {}
    obs = {3: [], 4: []}
    for im in sorted(model.images.values(), key=lambda im: im.name):
        cam = model.cameras[im.camera_id]
        K = cam.calibration_matrix()
        dist = np.array([cam.params[3], 0.0, 0.0, 0.0])
        src = cv2.imread(str(capture / "images" / im.name))
        photo = cv2.undistort(src, K, dist)
        view = im.cam_from_world().matrix()
        corners, ids, _ = detector.detectMarkers(photo)
        ids = ids.flatten().tolist() if ids is not None else []
        for tag in obs:
            # Use the larger of simultaneous ID 4 prints. An isolated ID 4 is ambiguous.
            if tag not in ids or (tag == 4 and ids.count(4) != 2):
                continue
            polygon = max((q for q, t in zip(corners, ids, strict=True) if t == tag), key=cv2.contourArea)[0]
            obs[tag].append((im.name, K @ view, polygon))
        views[im.name] = (K, view, photo)
    marker_errors = {}
    for tag, detections in obs.items():
        train = [d for d in detections if d[0] not in HOLDOUT]
        points = np.array([triangulate([p for _, p, _ in train], [q[j] for _, _, q in train]) for j in range(4)])
        corners_sfm.extend(points)
        xyz = stage.GetAttributeAtPath(f"/World/Workstation/Markers/Marker_{tag:02d}.aruco:cornersInRackM").Get()
        corners_world.extend(np.asarray(xyz) @ rack[:3, :3].T + rack[:3, 3])
    corners_sfm = np.array(corners_sfm)
    rotation, scale, origin = align(corners_sfm, np.array(corners_world))
    for index, (tag, detections) in enumerate(obs.items()):
        # Project the authored V2 marker back into each image, including withheld images.
        xyz = (np.asarray(corners_world)[4 * index : 4 * index + 4] - origin) @ rotation / scale
        for name, projection, polygon in detections:
            uvw = xyz @ projection[:, :3].T + projection[:, 3]
            marker_errors[f"{name}/{tag}"] = np.linalg.norm(uvw[:, :2] / uvw[:, 2:] - polygon, axis=1).tolist()

    cameras, thumbs = {}, []
    for name, (K, view, photo) in views.items():
        R = view[:, :3] @ rotation.T
        t = scale * view[:, 3] - R @ origin
        w2c = np.eye(4)
        w2c[:3] = np.column_stack((R, t))
        photo = cv2.resize(photo, (800, 600), interpolation=cv2.INTER_AREA)
        K = K.copy()
        K[:2] *= 0.5
        mask = np.ones(photo.shape[:2], np.uint8) * 255
        for low, high in EXCLUSIONS:
            points = np.array(list(itertools.product(*zip(low, high, strict=True))))
            camera_xyz = points @ R.T + t
            if camera_xyz[:, 2].min() <= 0:
                raise ValueError(f"Camera inside foreground exclusion: {name}")
            uvw = camera_xyz @ K.T
            poly = cv2.convexHull((uvw[:, :2] / uvw[:, 2:]).round().astype(np.int32))
            cv2.fillConvexPoly(mask, poly, 0)
        cv2.imwrite(str(output / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 96])
        cv2.imwrite(str(output / (name + ".mask.png")), mask)
        thumb = photo.copy()
        thumb[mask == 0] = thumb[mask == 0] // 2 + [0, 0, 100]
        cv2.putText(thumb, name, (10, 35), 0, 1, (255, 255, 255), 2)
        thumbs.append(cv2.resize(thumb, (240, 180)))
        cameras[name] = {"K": K.tolist(), "world_to_camera": w2c.tolist(), "held_out_rgb": name in HOLDOUT}
    points = [
        p
        for p in model.points3D.values()
        if sum(model.images[e.image_id].name not in HOLDOUT for e in p.track.elements) >= 2
    ]
    xyz = scale * np.array([p.xyz for p in points]) @ rotation.T + origin
    keep = np.ones(len(xyz), bool)
    for low, high in EXCLUSIONS:
        keep &= ~np.all((xyz >= low) & (xyz <= high), axis=1)
    # Seed appearance from the fit images only. COLMAP used all views for pose recovery.
    colors = []
    for p in points:
        col = []
        for e in p.track.elements:
            im = model.images[e.image_id]
            if im.name not in HOLDOUT:
                K, view, photo = views[im.name]
                h = K @ (view[:, :3] @ p.xyz + view[:, 3])
                u, v = np.rint(h[:2] / h[2]).astype(int)
                if 0 <= u < photo.shape[1] and 0 <= v < photo.shape[0]:
                    col.append(photo[v, u, ::-1])
        colors.append(np.mean(col, axis=0) if col else [128] * 3)
    np.savez(output / "seeds.npz", xyz=xyz[keep], rgb=np.asarray(colors)[keep])
    (output / "cameras.json").write_text(json.dumps(cameras, indent=2) + "\n")
    (output / "registration.json").write_text(
        json.dumps(
            dict(
                sfm_mean_reprojection_px=model.compute_mean_reprojection_error(),
                image_size=[1600, 1200],
                marker_errors_px=marker_errors,
                metric_corner_residual_mm=(
                    np.linalg.norm(scale * corners_sfm @ rotation.T + origin - corners_world, axis=1) * 1000
                ).tolist(),
                scale=scale,
                rotation=rotation.tolist(),
                origin=origin.tolist(),
                exclusion_boxes=EXCLUSIONS,
            ),
            indent=2,
        )
        + "\n"
    )
    thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % 4)
    cv2.imwrite(str(output / "masks.jpg"), np.vstack([np.hstack(thumbs[i : i + 4]) for i in range(0, len(thumbs), 4)]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.capture, args.output)
