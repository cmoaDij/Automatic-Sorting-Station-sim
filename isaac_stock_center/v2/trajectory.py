"""Stock-only arm commands. Compute FK and IK from the shifted USD joint frames."""

import numpy as np
import station
from m2_jaw import smooth_fraction
from m2_physics import CONTROL_HZ
from motion import ARM, GRIPPER_JOINTS, pose
from piper_eaik import AnalyticPiper

# World survey constraint in mujoco_sim/vial_rgb_eval_v2/survey.py, before relocation.
SURVEY_SEED = np.array(
    [
        0.07224205725396365,
        1.3273186903478613,
        -1.624099035166401,
        1.416205531702202,
        0.0306607116688584,
        0.05353626748475748,
    ]
)
OPEN = 0.0084
DOWN = np.diag([1.0, -1.0, -1.0])


class Plan:
    def __init__(self, stage, pairs, start):
        info, _ = station.read_source()
        self.info = info
        self.model = arm = AnalyticPiper(stage)
        self.pairs = pairs
        self.park = np.array(
            [
                stage.GetPrimAtPath(ARM + "Opposite/joints/" + name)
                .GetAttribute("state:angular:physics:position")
                .Get()
                for name in arm.arm_names
            ]
        )
        self.park_width = (
            stage.GetPrimAtPath(ARM + "Opposite/joints/gripper")
            .GetAttribute("state:linear:physics:position")
            .Get()
        )
        self.speed = np.array([x["speed"] for x in info["drives"]["Robot"]])
        self.tip = np.array(info["pinch_in_flange_m"])
        self.close = arm.padded_jaw.width_m
        # The isolated clamp probe starts in free space before the first
        # observed candidate (command 23). It never restores a held object.
        self.clamp_start = 20 if start == "grasp" else 0
        self.open_width = self.squeeze(10) if start == "grasp" else OPEN
        if not arm.padded_jaw.direct_finger_drives:
            raise ValueError("The stock fixture requires two driven sliders")
        desired = arm.flange(SURVEY_SEED)
        desired[:3, 3] -= info["layout_shift_m"]["arm"]
        self.survey = arm.solve(desired[:3, 3], desired[:3, :3], SURVEY_SEED)
        self.wrist_tf = np.linalg.solve(
            pose(stage, ARM + "/flange_link/SDKFlange"), pose(stage, station.WRIST)
        )
        self.slot = {a: pose(stage, path)[:3, 3] for a, path, _ in station.addresses()}
        pinch = np.array([self.slot[src] for src, _ in pairs]) + [
            0.0,
            0.0,
            info["geometry"]["rack"]["tube_top_m"] - 0.008,
        ]
        self.goal = pinch - DOWN @ self.tip
        self.pregrasp = self.solve(0.024, np.tile(self.survey, (len(pairs), 1)))
        self.grasp = self.solve(0.0, self.pregrasp)
        self.initial = {
            "survey": np.tile(self.survey, (len(pairs), 1)),
            "pregrasp": self.pregrasp,
            "grasp": self.grasp,
        }[start]

    def solve(self, z, seeds):
        return np.array(
            [self.model.solve(goal + [0, 0, z], DOWN, q) for goal, q in zip(self.goal, seeds, strict=True)]
        )

    def squeeze(self, tick):
        return OPEN + (self.close - OPEN) * smooth_fraction(tick / 60)

    def report(self):
        arm = self.model
        return {
            "base": arm.world_from_base,
            "survey": self.survey,
            "survey_fk": arm.flange(self.survey),
            "wrist": arm.flange(self.survey) @ self.wrist_tf,
            "pregrasp": self.pregrasp,
            "grasp": self.grasp,
            "orders": self.pairs,
            "grasp_tip_m": [arm.flange(q)[:3, :3] @ self.tip + arm.flange(q)[:3, 3] for q in self.grasp],
            "goal_m": self.goal,
            "jaw": arm.padded_jaw.report(),
            "closed_gap_m": arm.closed_gap,
            "joint_limits": arm.limits,
            "joint_speeds_rad_s": self.speed,
        }

    def initialize(self, stage, prefix):
        # Before PhysX creation only. Match both the state and drive targets.
        for robot, width in (
            ("Robot", self.open_width),
            ("RobotOpposite", self.park_width),
        ):
            base = prefix + "/Workstation/" + robot + "/joints/"
            for name, x in zip(GRIPPER_JOINTS, (width, width / 2, -width / 2), strict=True):
                set_joint(stage.GetPrimAtPath(base + name), "linear", x)
            # The parked arm inherits Robot via an internal USD reference.
            angles = np.degrees(self.initial[0]) if robot == "Robot" else self.park
            for name, q in zip(self.model.arm_names, angles, strict=True):
                set_joint(stage.GetPrimAtPath(base + name), "angular", q)


def set_joint(prim, kind, value):
    prim.GetAttribute(f"state:{kind}:physics:position").Set(float(value))
    prim.GetAttribute(f"drive:{kind}:physics:targetPosition").Set(float(value))


def approach(plan):
    delta = plan.pregrasp - plan.survey
    count = max(30, int(np.ceil(1.5 * CONTROL_HZ * np.max(abs(delta) / plan.speed))))
    return np.array([plan.survey + delta * smooth_fraction(t / count) for t in range(1, count + 1)])


def vertical(plan, start, end, count, q):
    result = []
    for i in range(1, count + 1):
        z = start + (end - start) * smooth_fraction(i / count)
        q = plan.solve(z, q)
        result.append(q)
    return np.array(result)


def cartesian(plan, commands, goals, feed):
    """Solve each lane separately on one 120 Hz clock with the V4 cubic motion limits."""
    from scipy.spatial.transform import Rotation

    paths = []
    n = 1
    for start, goal in zip(commands, goals, strict=True):
        pose0 = plan.model.flange(start)
        d = goal[:3, 3] - pose0[:3, 3]
        w = Rotation.from_matrix(goal[:3, :3] @ pose0[:3, :3].T).as_rotvec()
        steps = max(
            1,
            int(np.ceil(np.linalg.norm(d) / 0.002)),
            int(np.ceil(np.linalg.norm(w) / 0.035)),
        )
        path = [start]
        for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
            rotation = Rotation.from_rotvec(w * t).as_matrix() @ pose0[:3, :3]
            path.append(plan.model.solve(pose0[:3, 3] + t * d, rotation, path[-1]))
        dq = abs(np.diff(path, axis=0))
        if dq.max() > 0.35:
            raise ValueError("Discontinuous IK branch")
        n = max(
            n,
            steps,
            int(np.ceil(45 * np.linalg.norm(d) / feed)),
            int(np.ceil(steps * 45 * np.max(dq / plan.speed))),
        )
        paths.append(np.array(path))
    # Resample the joint knots on a common clock. The force and collision
    # checks still read every individual solved physics state.
    u = smooth_fraction(np.arange(1, n * 4 + 1) / (n * 4))
    return np.stack(
        [
            np.column_stack([np.interp(u, np.linspace(0.0, 1.0, len(path)), x) for x in path.T])
            for path in paths
        ],
        axis=1,
    )


def align_flange(flange, base, axis, mouth, up, height):
    """Shortest tilt correction around the measured vial base. Leave yaw unconstrained."""
    from scipy.spatial.transform import Rotation

    cross = np.cross(axis, up)
    sine = np.linalg.norm(cross)
    rotate = Rotation.from_rotvec(cross * np.arctan2(sine, axis @ up) / sine if sine else cross).as_matrix()
    goal = flange.copy()
    goal[:3, :3] = rotate @ flange[:3, :3]
    goal[:3, 3] = mouth + height * up + rotate @ (flange[:3, 3] - base)
    return goal
