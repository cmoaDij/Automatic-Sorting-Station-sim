"""Dual-arm box trial settings shared by planning, contact monitoring and recording."""

from ..config import PHYSICS_DT, STATION_DIR

DT = PHYSICS_DT
FPS = 12
CONTROL_TICKS = 12
GRIP_FORCE_N = 10.5
LID_PUSH_GAP_M = 0.004
LID_SETTLE_TIMEOUT_S = 12.0
DEFAULT_PLAN = STATION_DIR / "cooperative_plan.json"
TABLE_PLAN = STATION_DIR / "cooperative_table_plan.json"
LOAD_PHASES = {"squeeze", "lift", "carry", "lower", "release"}
PLATFORM_BELOW_DOCK_M = 0.01
