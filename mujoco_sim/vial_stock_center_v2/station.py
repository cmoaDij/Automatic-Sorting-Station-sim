"""Re-plan center transfers in world coordinates after translating the arm base."""
import numpy as np

from mj_station.station import Stop
from vial_rgb_eval_v2.survey import Q as REFERENCE_Q, W
from vial_stock_center_v1.station import Center as OriginalCenter, StockTransfer
from .build import ARM, SCANNER


def survey(arm):
    # The same joints after relocation would move the wrist by the base shift.
    pose = arm.fk(REFERENCE_Q)
    pose[:3,3] -= ARM
    return arm.solve(pose, REFERENCE_Q)


class Center(OriginalCenter):
    def __init__(self):
        super().__init__()
        if self.info.get("layout_shift_m") != dict(arm=ARM.tolist(),scanner=SCANNER.tolist()):
            raise RuntimeError("Source vial_stock_center_v2/env.sh to select the relocated station")
        self.survey = survey(self.ik)
        self.plans = {}

    def initial_state(self, src, dst):
        inventory, state = super().initial_state(src,dst)
        state[:6] = self.survey
        return inventory,state

    def plan_for(self, src, dst):
        if src in self.plans:
            return self.plans[src]
        # The shorter reach now permits a vertical stock grasp and transfer.
        frame = np.eye(4)
        frame[:3,:3] = np.diag([1.,-1.,-1.])
        top = self.info["geometry"]["rack"]["tube_top_m"]
        pinch = self.info["slots"][src] + np.array([0.,0.,top-.008])
        frame[:3,3] = pinch - frame[:3,:3] @ self.info["pinch_in_flange_m"]
        q = np.array(self.orders["AF5"]["grasp_joints"])
        path = []
        for dz in np.linspace(0.,.036,19):
            goal = frame.copy()
            goal[2,3] += dz
            q = self.ik.solve(goal,q)
            path.append(q)
        if np.max(np.abs(np.diff(path,axis=0))) > .35:
            raise Stop("joint_jump")
        plan = dict(descent=path[12::-1],lift=path,entry_gap_m=W,
                    closed_gap_m=self.orders[src]["closed_gap_m"],roll_deg=0.,yaw_deg=0.)
        self.plans[src] = plan
        return plan


class Transfer(StockTransfer):
    def run(self, source, destination, **kwargs):
        report = super().run(source,destination,**kwargs)
        report.update(layout_shift_m=self.s.info["layout_shift_m"], survey_q=self.s.survey,
                      reader_m=self.s.model.cam("ReadingView").pos.copy(),
                      base_m=self.s.model.body("Robot_base_link").pos.copy())
        return report
