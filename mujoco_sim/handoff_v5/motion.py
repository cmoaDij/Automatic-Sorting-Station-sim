"""Visually registered motion and measured transfer envelope."""
import json
from pathlib import Path
import numpy as np

from vial_ppo_stock_v1.episode import Episode
from vial_ppo_stock_v1.motion import MotionPlan
from vial_task.motion import Motion

from .wrist import Survey
from .tool_pose import yaw_for, pose_at

EVENTS = json.loads(Path(__file__).with_name("registration.json").read_text())["events"]
CLEARANCE_MM = 1000*(EVENTS["after_lift"]["flange_m"][2]-EVENTS["after_close"]["flange_m"][2])
TRANSFER_S = EVENTS["at_hover"]["relative_s"]-EVENTS["hover_transfer"]["relative_s"]
PEAK_FEED = 1.5*np.linalg.norm(np.subtract(EVENTS["at_hover"]["flange_m"][:2],
                                           EVENTS["hover_transfer"]["flange_m"][:2]))/TRANSFER_S


# One fixed placement zero for the MuJoCo actuators. Derived offline
# from the 16 training transfers. Only Y had a consistent signed offset.
# Leave the recurrent command vector, travel, gripper and tilt unchanged.
CENTER_MM = np.array([0.,.070])


class Plan(MotionPlan):
    def __init__(self, arm, tip, survey, src, dst, registration):
        if registration.pair!=(src,dst):
            raise ValueError("Wrist survey and D415 order differ")
        super().__init__(arm,tip,survey,src,dst,registration,register=lambda view,*pair:view.targets())

        self.yaw_deg=yaw_for((src,dst))

    def pose(self,slot,u):
        xy=self.xy[slot]
        if not self.pick:
            xy=xy-CENTER_MM
        return pose_at(xy,self.tip,u,self.yaw_deg,placement=not self.pick)

    def travel(self):
        # Move only the arm. The payload remains a free body supported by
        # friction throughout. The original PPO hand-off height is 36 mm.
        for name,slot,z,feed in (("rise",self.src,CLEARANCE_MM,.05),
                                 ("travel",self.dst,CLEARANCE_MM,PEAK_FEED),
                                 ("entry",self.dst,36.,.05)):
            u = np.array([0.,0.,z,0.,0.,self.u[5]])
            self.flange = self.pose(slot,u)
            path = self.arm.cartesian(self.q,self.flange,feed=feed)
            self.q = path[-1].copy()
            self.u = u
            yield name, [(q,u[5]*.001) for q in Motion.samples(path)]
        self.pick = False
        self.k = 0
        self.width = self.u[5]


class Transfer(Episode):
    def approach(self, registration: Survey):
        super().approach(registration,planner=Plan)
        self.result.update(tool_yaw_deg=self.plan.yaw_deg,placement_zero_xy_mm=CENTER_MM.tolist(),
                           clearance_command_mm=CLEARANCE_MM,peak_feed_m_s=PEAK_FEED)

    def cue(self):
        # The first item goes to the renderer only. Flange is command FK.
        q,uv,cmd = super().cue()
        return q,(uv,self.plan.flange.copy()),cmd
