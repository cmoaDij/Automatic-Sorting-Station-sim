"""Station paths, motion limits and states shared by the simulation workflows."""

import math
from enum import Enum
from pathlib import Path

STATION_DIR = Path(__file__).resolve().parents[1]
PROJECT = STATION_DIR.parents[1]
STATION_SESSIONS = PROJECT / "real2sim/sessions/automatic_sorting_station"
BASE_SCENE = STATION_SESSIONS / "cad_revision_06/automatic_sorting_station.usdz"
DUAL_SCENE_REVISIONS = tuple(
    STATION_SESSIONS / revision / "automatic_sorting_station.usda"
    for revision in ("dual_piper_revision_01", "dual_piper_revision_02", "dual_piper_revision_03", "dual_piper_revision_04")
)
SCENE = DUAL_SCENE_REVISIONS[-1]
QR_DECODER = PROJECT / "real2sim/configs/automatic_sorting_station/agent/station_qr.py"
BOX_REPLACEMENT_PLAN = STATION_DIR / "box_replacement_plan.json"

PHYSICS_DT = 1. / 240.
PAD_EFFORT_N = .25
WRIST_MOUNT_AXIAL_OFFSET_M = .006
RACK_LID_OPENING_DEG = 125.
TRAVEL_SPEED_SCALE = 1.20
ARM_SPEED_SCALE = 2.
INSERT_FEED_M_S = .008
JOINT_SPEED_LIMIT_RAD_S = .44 * ARM_SPEED_SCALE
ARM_RAMP_TIME_S = .18
PICK_GAP_M = .011
PLACE_GAP_M = .014
SCAN_BAND_Z_M = .0172
SCAN_STEP_DEG = 12.


def scene_evidence_path(scene):
    evidence = scene.with_name("v4_scene_evidence.json")
    if evidence.is_file() or scene not in DUAL_SCENE_REVISIONS:
        return evidence
    return BASE_SCENE.with_name(evidence.name)


class State(Enum):
    MOVE_TO_OBSERVATION = "move_to_observation"
    SURVEY = "survey"
    APPROACH_PICK = "approach_pick"
    ALIGN_PICK = "align_pick"
    DESCEND = "descend_pick"
    CLAMP = "clamp"
    VERIFY_GRIP = "verify_grip"
    LIFT = "lift_clear"
    APPROACH_SCANNER = "approach_scanner"
    SCAN = "scan"
    ALIGN_AFTER_SCAN = "align_after_scan"
    TRANSFER = "transfer"
    ALIGN_PLACE = "align_place"
    INSERT = "insert"
    RELEASE = "release"
    RETREAT = "retreat"
    VERIFY = "verify"
    UPDATE_RECORD = "update_record"
    CLOSE_LID = "close_lid"
    OBSERVE_BOX = "observe_box"
    GRIP_BOX = "grip_box"
    LIFT_BOX = "lift_box"
    CARRY_BOX = "carry_box"
    SEAT_BOX = "seat_box"
    OPEN_LID = "open_lid"


def ramped_path_times(path_time, dt, ramp_time):
    import numpy as np

    ramp = min(ramp_time, math.sqrt(path_time * ramp_time))
    peak_rate = ramp / ramp_time
    duration = path_time / peak_rate + ramp
    ticks = math.ceil(duration / dt)
    elapsed = np.linspace(0., duration, ticks + 1)
    from_endpoint = np.minimum(elapsed, duration - elapsed)
    accelerating = np.minimum(from_endpoint, ramp)
    progress = .5 * accelerating**2 / ramp_time + peak_rate * np.maximum(from_endpoint - ramp, 0.)
    return np.where(elapsed < duration / 2., progress, path_time - progress)
