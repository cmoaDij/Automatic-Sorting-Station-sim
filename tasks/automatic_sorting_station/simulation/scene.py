"""Open the measured USD scene and prepare the run-local rack and scanner geometry."""

import importlib.util
import json
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from isaacsim.core.api import World
from isaacsim.core.utils.stage import open_stage
from motion import ARM, FLANGE, STATION, WRIST, downward_attitude, pose
from pxr import Gf, UsdGeom
from vision import slot_indices

from .config import (
    PHYSICS_DT,
    QR_DECODER,
    RACK_LID_OPENING_DEG,
    SCAN_BAND_Z_M,
    SCAN_STEP_DEG,
    WRIST_MOUNT_AXIAL_OFFSET_M,
    scene_evidence_path,
)


@dataclass(frozen=True)
class Scanner:
    reader: ModuleType | None = None
    resolution: tuple | None = None
    contrast: float | None = None
    expected_qr: str | None = None
    world_from_scanner: np.ndarray | None = None
    distance: float | None = None


def prepare_scanner(stage, source_path, report):
    spec = importlib.util.spec_from_file_location("station_qr", QR_DECODER)
    qr_reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qr_reader)
    scanner = stage.GetPrimAtPath(qr_reader.SCANNER_PATH)
    scanner_view = stage.GetPrimAtPath(qr_reader.SCANNER_CAMERA)
    if not scanner or not scanner_view:
        raise ValueError("The scene is missing the EW-3200 scanner or its reading camera.")
    scan_resolution = tuple(scanner.GetAttribute("scanner:sensorResolution").Get())
    scan_distance = float(scanner.GetAttribute("scanner:workingDistanceM").Get())
    scan_contrast = float(scanner.GetAttribute("scanner:declaredMinimumContrast").Get())
    world_from_scanner = pose(stage, qr_reader.SCANNER_CAMERA)
    expected_qr = stage.GetPrimAtPath(source_path).GetAttribute("tube:qrPayload").Get()
    if not expected_qr:
        raise ValueError("The selected tube has no expected QR identity.")
    report["scan"] = {"model": scanner.GetAttribute("scanner:model").Get(), "expected_qr": expected_qr,
                      "read_camera": qr_reader.SCANNER_CAMERA, "method": "RGB feedback at checked rotary poses",
                      "search_step_deg": SCAN_STEP_DEG, "scan_band_height_m": SCAN_BAND_Z_M}
    return Scanner(qr_reader, scan_resolution, scan_contrast, expected_qr, world_from_scanner, scan_distance)


@dataclass(frozen=True)
class VialScene:
    world: World
    evidence: dict
    source_path: str
    source_floor: str
    dest_owner: str
    dest_floor: str
    source_cell: np.ndarray
    target_cell_in_box: np.ndarray
    world_from_rack: np.ndarray
    rack_attitude: np.ndarray
    rack_front: np.ndarray
    optical_in_flange: np.ndarray
    slot_z: float
    floor_z: float
    vial_height: float
    scanner: Scanner

    @property
    def rack(self):
        return self.evidence["geometry"]["rack"]

    @property
    def stage(self):
        return self.world.stage


def prepare_scene(args, report):
    evidence = json.loads(scene_evidence_path(args.scene).read_text())
    data = evidence["geometry"]
    source_row, source_col = slot_indices(args.source)
    dest_row, dest_col = slot_indices(args.destination)
    occupancy = evidence["observation"]["occupancy"]
    if not args.green_box_transfer and occupancy["Rack_A"][source_row][source_col] != "1":
        raise ValueError(f"Left rack slot {args.source} is empty in the initial scene.")
    destination_present = occupancy["Rack_B"][dest_row][dest_col] != "0"
    if destination_present and not (args.empty_fixture_slot or args.green_box_transfer):
        raise ValueError(f"Right rack slot {args.destination} is occupied in the initial scene.")
    if not open_stage(str(args.scene)):
        raise RuntimeError(f"Cannot open {args.scene}.")

    world = World(physics_dt=PHYSICS_DT, rendering_dt=1. / 30., stage_units_in_meters=1.,
                  physics_prim_path="/World/Physics", set_defaults=False, backend="numpy", device="cpu")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    if args.empty_fixture_slot and destination_present:
        staged_tube = f"/World/Tubes/Rack_B_R{dest_row + 1:02d}_C{dest_col + 1:02d}"
        stage.GetPrimAtPath(staged_tube).SetActive(False)
        report["prepared_fixture"] = {"vacant_slot": f"Rack_B/{args.destination}", "removed_tube": staged_tube}
    # The lid hinge carries both the CAD collision mesh and its liner.
    report["rack_lid_opening_deg"] = {}
    for rack_name in ("Rack_A", "Rack_B"):
        hinge = stage.GetAttributeAtPath(f"{STATION}/{rack_name}/Lid.xformOp:rotateY")
        if hinge and (signed_angle := hinge.Get()) is not None:
            opening = max(-float(signed_angle), RACK_LID_OPENING_DEG)
            hinge.Set(-opening)
            report["rack_lid_opening_deg"][rack_name] = opening
    # Apply the tool-axis correction to scenes that do not already author it.
    baked_offset = float(stage.GetPrimAtPath(ARM).GetCustomDataByKey("wristMountAxialOffsetM") or 0.)
    camera_offset = 0.0 if args.real_sequence else WRIST_MOUNT_AXIAL_OFFSET_M
    for path in (FLANGE + "/WristCamera", FLANGE + "/WristColorOptical"):
        mount = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        matrix = np.asarray(mount.GetLocalTransformation()).T.copy()
        offset = WRIST_MOUNT_AXIAL_OFFSET_M if path.endswith("/WristCamera") else camera_offset
        matrix[2, 3] += offset - baked_offset
        mount.GetOrderedXformOps()[0].Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))
    if args.real_sequence:
        # The accepted CAD bracket needs its axial standoff to clear link 4.
        # Keep the RGB projection at the calibrated optical center inside that housing.
        camera_prim = stage.GetPrimAtPath(WRIST)
        camera_xform = UsdGeom.Xformable(camera_prim)
        optical_render = np.asarray(camera_xform.GetLocalTransformation()).T.copy()
        parent = pose(stage, camera_prim.GetParent().GetPath())
        optical_render[:3, 3] -= parent[:3, :3].T @ pose(stage, FLANGE)[:3, 2] * WRIST_MOUNT_AXIAL_OFFSET_M
        camera_xform.MakeMatrixXform().Set(Gf.Matrix4d(*optical_render.T.ravel().tolist()))
    optical_in_flange = np.linalg.inv(pose(stage, FLANGE)) @ pose(stage, FLANGE + "/WristColorOptical")
    camera = data["d435"]
    data["d435"] = {**camera, "sdk_flange_from_color_optical": optical_in_flange.tolist()}
    # Materialize the moving visual instances for RTX updates after the startup reset.
    # The corresponding physics geometry keeps its authored composition.
    for link in stage.GetPrimAtPath(ARM).GetChildren():
        visuals = link.GetChild("visuals")
        if visuals and visuals.IsInstance():
            visuals.SetInstanceable(False)
    source_path = f"/World/Tubes/Rack_A_R{source_row + 1:02d}_C{source_col + 1:02d}"
    source_floor = STATION + "/Rack_A/SlotFloor"
    dest_owner = (STATION + "/MovableYellowBox" if stage.GetPrimAtPath(STATION + "/MovableYellowBox")
                  else STATION + "/Rack_B")
    dest_floor = dest_owner + "/SlotFloor"
    source_cell = pose(stage, f"{STATION}/Rack_A/Slots/R{source_row + 1:02d}_C{source_col + 1:02d}")
    target_cell = pose(stage, f"{STATION}/Rack_B/Slots/R{dest_row + 1:02d}_C{dest_col + 1:02d}")
    target_cell_in_box = np.linalg.inv(pose(stage, STATION + "/Rack_B")) @ target_cell
    rack = data["rack"]
    world_from_rack = pose(stage, STATION + "/RackFrame")
    rack_attitude = downward_attitude(world_from_rack[:3, 1])
    rack_front = -world_from_rack[:3, 0]
    report["wrist_camera"] = {"mount_axial_offset_mm": WRIST_MOUNT_AXIAL_OFFSET_M * 1000.,
                              "optical_offset_from_calibration_mm": camera_offset * 1000.,
                              "front_direction_world": rack_front.tolist(),
                              "sdk_flange_from_color_optical": optical_in_flange.tolist(), "samples": {}}
    slot_z = float(world_from_rack[2, 3])
    floor_z = slot_z + evidence["slot_floor_rack_z_m"]
    vial_height = rack["tube_top_m"] + slot_z - floor_z
    source_prim = stage.GetPrimAtPath(source_path)
    measured_height = source_prim.GetAttribute("vial:heightM") if source_prim else None
    expected_height = measured_height.Get() if measured_height else .04
    if abs(vial_height - expected_height) > .001:
        raise ValueError("The composed vial height differs from the geometry used by the wrist servo.")
    if args.initial_vial_yaw_deg:
        vial = UsdGeom.Xformable(stage.GetPrimAtPath(source_path))
        orientation = Gf.Rotation(Gf.Vec3d(0., 0., 1.), args.initial_vial_yaw_deg).GetQuat()
        vial.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, opSuffix="testInitialVialYaw").Set(orientation)
    report["initial_vial_yaw_deg"] = args.initial_vial_yaw_deg
    if args.qr_label_yaw_deg:
        if not np.isfinite(args.qr_label_yaw_deg):
            raise ValueError("The QR label azimuth must be finite.")
        label = UsdGeom.Xformable(stage.GetPrimAtPath(source_path + "/QRCode"))
        if not label:
            raise ValueError("The vial has no printed QR surface.")
        label.AddRotateZOp(opSuffix="testLabelAzimuth").Set(args.qr_label_yaw_deg)
    report["qr_label_yaw_deg"] = args.qr_label_yaw_deg

    if args.scan or args.v4_skills:
        report["inspection"] = {}
    scanner = prepare_scanner(stage, source_path, report) if args.scan else Scanner()
    return VialScene(
        world=world, evidence=evidence, source_path=source_path, source_floor=source_floor,
        dest_owner=dest_owner, dest_floor=dest_floor, source_cell=source_cell, target_cell_in_box=target_cell_in_box,
        world_from_rack=world_from_rack, rack_attitude=rack_attitude, rack_front=rack_front,
        optical_in_flange=optical_in_flange, slot_z=slot_z, floor_z=floor_z, vial_height=vial_height, scanner=scanner,
    )
