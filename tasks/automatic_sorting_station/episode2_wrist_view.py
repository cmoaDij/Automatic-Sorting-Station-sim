"""Reproduce the episode-2 E9 precontact photograph with the mounted V2 D435."""

import json
import os

import numpy as np
from review_episode2_lighting import EPISODE, medians
from review_side_lamp import camera_paths
from scipy.spatial.transform import Rotation
from simulation.versions import EIGHT_LOBE_SOCKET

# Count the nine internal row dividers from the rear wall. These intersections
# of columns 8 and 9 were read on the first precontact photo (pixels, top-left origin).
FIT_LIPS_UV = [
    [(319, 40), (380, 40)],
    [(320, 100), (378, 99)],
    [(321, 153), (376, 153)],
    [(322, 201), (374, 201)],
    [(323, 245), (372, 244)],
]
CHECK_LIPS_UV = [
    [(302, 50), (363, 49)],
    [(304, 108), (362, 108)],
    [(306, 161), (360, 161)],
    [(307, 209), (359, 208)],
    [(309, 252), (358, 251)],
]


def register_capture(samples, evidence):
    from scipy.optimize import least_squares
    from station_geometry import apply

    rack = evidence["geometry"]["rack"]
    pitch = rack["pitch_m"]
    half_wall = (pitch - rack["clear_width_m"]) / 2
    corners = [
        [r * pitch - half_wall, rack["offset_between_boxes_m"] + c * pitch - half_wall, 0.0]
        for r in range(1, 6)
        for c in (8, 9)
    ]
    world_xyz = apply(np.asarray(evidence["world_from_rack"]), np.asarray(corners))
    optics = evidence["geometry"]["d435"]
    k = np.asarray(optics["intrinsics_px"])

    def residual(shift, attempt, pixels):
        flange = recorded_flange(samples[attempt]["input"]["precontact"], evidence)
        camera = flange @ optics["sdk_flange_from_color_optical"]
        camera[:3, 3] += shift
        xyz = apply(np.linalg.inv(camera), world_xyz)
        uv = xyz @ k.T
        return uv[:, :2] / uv[:, 2, None] - np.asarray(pixels).reshape(-1, 2)

    shift = least_squares(lambda delta: residual(delta, 1, FIT_LIPS_UV).ravel(), np.zeros(3)).x
    errors = {
        label: {
            name: float(np.linalg.norm(residual(d, attempt, pixels), axis=1).mean())
            for name, d in (("before_px", np.zeros(3)), ("after_px", shift))
        }
        for label, attempt, pixels in (
            ("fit_attempt_1", 1, FIT_LIPS_UV),
            ("check_attempt_3", 3, CHECK_LIPS_UV),
        )
    }
    return shift, errors


def recorded_flange(observation, evidence):
    from station_geometry import transform

    xyz_rpy = observation["flange_pose_m_rad"]
    flange = np.asarray(evidence["world_from_base"]) @ transform(
        Rotation.from_euler("xyz", xyz_rpy[3:]).as_matrix(), xyz_rpy[:3]
    )
    flange[2, 3] += evidence["teacher_release_shift_m"]
    return flange


def set_yellow_rack_light(stage, *, placement_wrist):
    """Set the local disk and the scattered-light approximation on the yellow divider."""
    from pxr import Gf, UsdLux

    if placement_wrist:
        intensity, gain, bias = 5400.0, 0.27, (0.026, 0.031, 0.038)
    else:
        intensity, gain, bias = 16000.0, 4.0, (0.266, 0.32, 0.40)
    fill = UsdLux.DiskLight.Get(stage, "/World/Lighting/Episode2TaskLight")
    fill.GetIntensityAttr().Set(intensity)
    shader = stage.GetPrimAtPath("/World/Materials/Episode2Divider/TransmittedLight")
    shader.GetAttribute("inputs:scale").Set(Gf.Vec4f(gain, gain, gain, 1.0))
    shader.GetAttribute("inputs:bias").Set(Gf.Vec4f(*bias, 0.0))


def apply_episode2_optics(stage, tubes, *, placement_wrist=False):
    """Recreate the recording's diffuse fill and the wrist appearance of the scanned vial."""
    from pxr import Gf, UsdLux, UsdShade
    from simulation.lighting import apply_light_scale

    apply_light_scale(stage, 0.55, 0.50)
    # This broad source approximates indirect light over the exposed insert.
    fill = UsdLux.DiskLight.Get(stage, "/World/Lighting/Episode2TaskLight")
    fill.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.345, -0.001, 1.075))
    fill.CreateRadiusAttr(0.085)
    fill.CreateSpecularAttr(0.10)
    fill.CreateColorAttr(Gf.Vec3f(0.88, 0.96, 1.0))
    set_yellow_rack_light(stage, placement_wrist=placement_wrist)

    # The wrist photographs show a satin shaft and a red floor inside the recess.
    # Tune the optical inputs in the session layer for every vial in both racks.
    red = Gf.Vec3f(0.63, 0.032, 0.024)
    for vial in tubes:
        folder = vial.GetPath().AppendChild("Materials")
        body = UsdShade.Shader.Get(stage, folder.AppendPath("VialBody/Preview"))
        body.GetInput("diffuseColor").Set(Gf.Vec3f(0.073, 0.10, 0.12))
        body.GetInput("roughness").Set(0.54)
        body.GetInput("metallic").Set(0.16)
        cap = UsdShade.Shader.Get(stage, folder.AppendPath("Cap/Preview"))
        cap.GetInput("roughness").Set(0.57)
        cap.GetInput("diffuseColor").Set(red)
        socket = UsdShade.Shader.Get(stage, folder.AppendPath("SocketInterior/Preview"))
        socket.GetInput("diffuseColor").Set(red * 0.65)


def save_comparison(path, real, rendered, slot, attempt):
    import cv2

    panels = []
    for frame, label in ((real, "Hardware D435"), (rendered, "V2 mounted D435")):
        panel = cv2.copyMakeBorder(frame, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(246, 248, 250))
        cv2.putText(
            panel,
            f"{label}   |   {slot} precontact, attempt {attempt}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (48, 43, 39),
            1,
            cv2.LINE_AA,
        )
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(path)


def export_appearance(base, path, *, placement_wrist=False):
    """Save the playback's optical settings on a stock, fully populated V2 open stage."""
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(base))
    session = stage.GetSessionLayer()
    stage.SetEditTarget(session)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(stage))
    apply_episode2_optics(stage, stage.GetPrimAtPath("/World/Tubes").GetChildren(), placement_wrist=placement_wrist)
    layer = Sdf.Layer.CreateNew(str(path.resolve()))
    layer.TransferContent(session)
    layer.subLayerPaths = [os.path.relpath(base, path.parent)]
    layer.defaultPrim = "World"
    layer.Save()


def render(output, capture, attempt=3):
    import cv2
    from isaacsim.core.prims import Articulation
    from motion import ARM, FLANGE, GRIPPER_JOINTS, WRIST, CollisionScene, apply, pose
    from piper_eaik import AnalyticPiper
    from pxr import Gf, UsdGeom, UsdPhysics
    from simulation.cameras import Camera
    from simulation.options import arguments, prepare_args
    from simulation.scene import prepare_scene
    from v4_sequence import calibrate_finger_coupling, shorten_cad_tip
    from vial_learning.insertion_replay import STAGED_BOTTOM_IN_FLANGE_M

    samples = {
        s["attempt_index"]: s for s in map(json.loads, (EPISODE / "samples.jsonl").read_text().splitlines())
    }
    sample = samples[attempt]
    observation = sample["input"]["precontact"]
    manifest = json.loads((EPISODE / "manifest.json").read_text())
    args = prepare_args(
        arguments(
            [
                "--scene",
                str(EIGHT_LOBE_SOCKET / "open/automatic_sorting_station.usda"),
                "--real-sequence",
                "--source",
                manifest["source_slot"],
                "--destination",
                sample["slot"],
            ]
        )
    )
    scene = prepare_scene(args, {})
    world, stage = scene.world, scene.stage
    views = camera_paths(stage)
    shorten_cad_tip(stage, AnalyticPiper(stage), FLANGE)
    calibrate_finger_coupling(stage, ARM)
    model = AnalyticPiper(stage)
    flange = recorded_flange(observation, scene.evidence)
    shift, errors = register_capture(samples, scene.evidence)
    flange[:3, 3] += shift
    width = observation["gripper_width_m"]
    opening = model.opening(width)
    collision = CollisionScene(stage, model, scene.source_path, scene.source_floor)
    endpoint = observation["image"]["target"] or {}
    seed = (
        endpoint["value"]
        if endpoint.get("kind") == "joint_endpoint"
        else scene.evidence["geometry"]["robot"]["survey_seed_rad"]
    )
    q = model.solve(flange[:3, 3], flange[:3, :3], seed)
    collision.require_clear(q, opening)
    # The source recording has no measured object transform. Reuse the staged
    # bottom in the insertion replay, with an upright vial for the static view.
    held = stage.GetPrimAtPath(scene.source_path)
    held_pose = np.eye(4)
    held_pose[:3, 3] = apply(flange, STAGED_BOTTOM_IN_FLANGE_M)
    UsdPhysics.RigidBodyAPI(held).CreateKinematicEnabledAttr(True)
    UsdGeom.Xformable(held).MakeMatrixXform().Set(Gf.Matrix4d(*held_pose.T.ravel().tolist()))
    world.reset()
    arm = Articulation(prim_paths_expr=ARM, name="episode2_camera_arm", reset_xform_properties=False)
    names = list(arm.dof_names)
    axes = np.array([names.index(n) for n in model.arm_names])
    jaws = np.array([names.index(n) for n in GRIPPER_JOINTS])
    arm.set_joint_positions(q[None], joint_indices=axes)
    arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=axes)
    arm.set_joint_position_targets(q[None], joint_indices=axes)
    arm.set_joint_positions(np.array([[opening, opening / 2, -opening / 2]]), joint_indices=jaws)
    arm.set_joint_position_targets(np.array([[opening]]), joint_indices=jaws[:1])
    for _ in range(96):
        world.step(render=False)
    wrist_size = tuple(scene.evidence["geometry"]["d435"]["image_wh"])
    real = cv2.imread(str(EPISODE / observation["image"]["path"]))
    if real is None or real.shape[:2] != wrist_size[::-1]:
        raise ValueError("Missing reference or unexpected wrist image resolution")
    report = {
        "scene": str(args.scene),
        "sample": sample["sample_id"],
        "photo": observation["image"]["path"],
        "source_slot": args.source,
        "destination_slot": args.destination,
        "camera": WRIST,
        "image_wh": wrist_size,
        "recorded_flange_pose_m_rad": observation["flange_pose_m_rad"],
        "grid_registration_world_shift_m": shift.tolist(),
        "grid_reprojection_mean_errors": errors,
        "flange_target_world": flange.tolist(),
        "flange_measured_world": pose(stage, FLANGE).tolist(),
        "wrist_measured_world": pose(stage, WRIST).tolist(),
        "recorded_width_m": width,
        "simulated_drive_m": float(arm.get_joint_positions()[0, jaws[0]]),
        "held_source_pose": "Kinematically staged upright using the earlier insertion replay",
        "staged_bottom_in_flange_m": list(STAGED_BOTTOM_IN_FLANGE_M),
        "grayscale_medians": {"photo": medians(real)},
    }
    tubes = list(stage.GetPrimAtPath("/World/Tubes").GetChildren())
    report["vials_in_station"] = len(tubes)
    report["simulator"] = "Isaac Sim 5.1, RTX color, CPU PhysX"
    report["wrist_intrinsics_px"] = scene.evidence["geometry"]["d435"]["intrinsics_px"]
    wrist = Camera(world, WRIST, wrist_size)
    try:

        def save(name):
            frame = wrist.capture(48)
            report["grayscale_medians"][name] = medians(frame)
            if not cv2.imwrite(str(output / (name + ".png")), frame):
                raise OSError(name)
            return frame

        # Restore the complete station before exporting the primary wrist and room views.
        parked = [
            UsdGeom.Imageable(vial)
            for vial in tubes
            if vial.GetName().startswith("Rack_B_") and vial.GetName() != "Rack_B_R02_C08"
        ]
        for vial in parked:
            vial.MakeInvisible()
        save("matched_default")
        apply_episode2_optics(stage, tubes)
        matched = save("v2_wrist_episode2")
        save_comparison(output / "v2_wrist_comparison.png", real, matched, sample["slot"], attempt)
        for vial in parked:
            vial.GetVisibilityAttr().Clear()
        save("v2_wrist")
        report["rack_reference_cell"] = "B8"
        report["reference_visibility"] = "One seated vial visible in the yellow rack for the matched image"
    finally:
        wrist.close()
    capture(world, views["overview"], (1920, 1440), output / "v2_scene.png")
    (output / "views.json").write_text(json.dumps(report, indent=2) + "\n")
    world.stop()
    export_appearance(args.scene, output / "open_wrist_lighting.usda")
