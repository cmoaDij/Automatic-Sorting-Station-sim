"""Calibrated wrist RGB alignment at handover for the slim fingers."""
import numpy as np

from vial_rgb_eval_v2.grid import F, PRINCIPAL
from vial_track_v2.tracker import BEND, FLIP, heading

# Static dimensions in mm. The wrist mount and Robot_flange site share
# a parent in models/m2_registered/station.xml. Subtract the site offset.
_EYE_FLANGE = np.array([-10.667902, -78.679104, 38.58773 - 0.26])
# models/m2_registered/station.json, pinch_in_flange_m, converted to mm.
_PINCH_FLANGE = np.array([-6.48680615836, 1.20828031675, 125.178996711])
_EYE = FLIP @ BEND.as_matrix() @ (_EYE_FLANGE - _PINCH_FLANGE)
_AXES = heading(0.0)
_GRASP_DEPTH = 11.0  # Nominal slim grasp depth from vial_task/slim.py.


def xy_from_uv(uv, z_mm):
    """Return a (2,) move toward a detected cap in the yawed action frame, mm.

    Use the full 640x480 calibrated wrist raster and the commanded height above
    the nominal seated grasp. The gripper must be upright at this observation.
    The camera and the local action basis rotate together, so yaw cancels.
    """
    ray = _AXES @ np.r_[(np.asarray(uv) - PRINCIPAL) / F, 1.0]
    distance = (_GRASP_DEPTH - z_mm - _EYE[2]) / ray[2]
    return _EYE[:2] + distance * ray[:2]
