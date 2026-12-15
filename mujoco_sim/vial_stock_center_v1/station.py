"""Centered stock-gripper profile. No changes to registered station assets."""
from hashlib import sha256

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from m2_layout import RESTING_GAP_M
from mj_station.plan import ArmPath
from mj_station.station import Stop, flange
from vial_rgb_eval_v2.survey import Q, W
from vial_task.environment import VialEnv, order
from vial_task.model import model_for
from vial_task.motion import Motion
from vial_task.transfer import Transfer

ROWS = "BCDEFGHJ"
CELLS = tuple(row + str(i) for row in ROWS for i in range(2,10))
LID_DEG = 145.
ROLL = 2.
DEPTH_M = .010
CRUISE_ROLL = 4.5
LIFT_ARC_M = .0001
HINGES = ("Box_ALid_hinge","Box_BLid_hinge")


def central_order(source, destination):
    src, dst = order(source, destination)
    if src[1:] not in CELLS or dst[1:] not in CELLS:
        raise ValueError("Use interior cells on both racks (rows BCDEFGHJ and columns 2-9)")
    return src,dst


def open_lids(model, key, degrees=LID_DEG):
    # Registered q=0 is already open 125 degrees. Positive motion closes the lid.
    # Move the open limit and reset pose together. Preserve the pivot and closing stop.
    if not 125. <= degrees <= LID_DEG:
        raise ValueError(f"Expected a simulated lid opening between 125 and {LID_DEG:g} degrees")
    for name in HINGES:
        j = model.joint(name)
        assert np.isclose(j.range[1],np.deg2rad(125)) and j.limited[0]
        j.range[0] = np.deg2rad(125.-degrees)
        model.key_qpos[0,j.qposadr[0]] = j.range[0]
    return sha256(f"{key}:working-lids:{degrees:.8f}".encode()).hexdigest()


def visual_model(degrees=LID_DEG):
    model,key = model_for("dense",tips="stock",visual=True)
    return model,open_lids(model,key,degrees)


class Center(VialEnv):
    """Live 199-vial stock station with center-only order validation."""
    def __init__(self, lid_deg=LID_DEG):
        super().__init__("dense",720,tips="stock")
        self.lid_deg = lid_deg
        self.model_key = open_lids(self.model,self.model_key,lid_deg)
        self.ik = ArmPath(self.model,mj.MjData(self.model),self.info)
        self.lid_idx = [self.model.joint(name).qposadr[0] for name in HINGES]

    def reset(self, source="A/F5", destination="B/F6"):
        return super().reset(*central_order(source,destination))

    def initial_state(self, src, dst):
        inventory, state = super().initial_state(src,dst)
        # Independent of the order. Reach pregrasp by driving the physical arm.
        state[:8] = [*Q,W/2,-W/2]
        return inventory,state

    def plan_for(self, src, dst):
        # Front rows work with the registered straight stock approach.
        if src[1] in "FGHJ" and dst[1] in "FGHJ":
            return self.orders[src]
        # A modest wrist roll recovers joint-4 travel for rear rows. The
        # original unbent fingers and their full collision profiles remain.
        arm = self.ik
        frame = np.eye(4)
        frame[:3,:3] = Rotation.from_euler("x",ROLL,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
        top = self.info["geometry"]["rack"]["tube_top_m"]
        pinch = self.info["slots"][src] + np.array([0.,0.,top-DEPTH_M])
        frame[:3,3] = pinch - frame[:3,:3] @ self.info["pinch_in_flange_m"]
        q = np.array(self.orders["AF5"]["grasp_joints"])
        path = []
        for dz in np.linspace(0.,.036,19):
            goal = frame.copy()
            goal[2,3] += dz
            q = arm.solve(goal,q)
            path.append(q)
        if np.max(np.abs(np.diff(path,axis=0)))>.35:
            raise Stop("joint_jump")
        # A tilted grasp moves the foot toward +Y as it clears the source.
        # Offset only the middle of the lift. Keep both endpoints unchanged.
        lift = [path[0]]
        for i in range(1,len(path)-1):
            t = i/(len(path)-1)
            goal = frame.copy()
            goal[2,3] += .036*t
            goal[1,3] -= LIFT_ARC_M * 16*t*t*(1-t)*(1-t)
            lift.append(arm.solve(goal,path[i]))
        lift.append(path[-1])
        if np.max(np.abs(np.diff(lift,axis=0)))>.35:
            raise Stop("joint_jump")
        return dict(descent=path[12::-1],lift=lift,entry_gap_m=W,
                    closed_gap_m=self.orders[src]["closed_gap_m"],roll_deg=ROLL,yaw_deg=0.)


class StockMotion(Motion):
    def align(self, height, feed):
        try:
            return super().align(height,feed)
        except Stop as exc:
            if height != .003 or str(exc) != "no_ik":
                raise
        # At the farthest mouth, joint 4 cannot fully straighten 3 mm above
        # entry. Keep a slight forward tilt around the measured base until
        # the arm can finish correcting it on the first few mm of insertion.
        s = self.env
        center,box = s.mouth(s.dst)
        axis = s.data.xmat[s.target,2::3]
        up = Rotation.from_euler("x",1.2,degrees=True).apply(box[:,2])
        cross = np.cross(axis,up)
        correction = Rotation.from_rotvec(cross*np.arctan2(np.linalg.norm(cross),axis@up)
                                           /np.linalg.norm(cross)).as_matrix()
        goal = flange(s.data)
        offset = goal[:3,3]-s.data.xpos[s.target]
        goal[:3,:3] = correction @ goal[:3,:3]
        goal[:3,3] = center + height*box[:,2] + correction @ offset
        self.finish_alignment = True
        return self.arm.cartesian(s.data.ctrl[:6],goal,feed=feed)


class StockTransfer(Transfer):
    def __init__(self, env):
        self.s = env
        self.motion = StockMotion(env)

    def seat(self):
        depth = self.checks.depth
        self.follow("entry",self.motion.align(.003,.06))
        self.wait("align",15)
        self.result["entry"] = self.checks.target()
        if self.motion.finish_alignment:
            self.follow("insert",self.motion.align(-.003,.02))
            self.wait("fine",15)
        self.follow("insert",self.motion.align(-depth+.001,.04252))
        self.wait("fine",15)
        self.follow("seat",self.motion.align(-depth+RESTING_GAP_M,.004))
        self.wait("support",15)
        self.result["before_release"] = self.checks.require_support()

    def pickup(self):
        start = self.s.data.ctrl[:6].copy()
        delta = self.plan["descent"][0]-start
        count = max(30,int(np.ceil(180*np.max(abs(delta)/self.motion.arm.speed))))
        self.drive("approach",((start+delta*t*t*(3-2*t),W)
                               for t in np.linspace(0.,1.,count+1)[1:]))
        super().pickup()

    def carry(self):
        if not self.plan["roll_deg"]:
            return super().carry()
        s,arm = self.s,self.motion.arm
        pitch = s.info["geometry"]["rack"]["pitch_m"]
        # Rotate around the loaded vial bottom during the additional clearance
        # rise. The strict 36 mm lift and half-second hold already completed.
        q = s.data.ctrl[:6].copy()
        pose = arm.fk(q)
        base = s.data.xpos[s.target]
        lift = [q]
        for t in np.linspace(0,1,13)[1:]:
            tilt = Rotation.from_euler("x",(CRUISE_ROLL-ROLL)*t,degrees=True).as_matrix()
            goal = pose.copy()
            goal[:3,:3] = tilt @ pose[:3,:3]
            goal[:3,3] = base + [0,0,pitch*t] + tilt @ (pose[:3,3]-base)
            lift.append(arm.solve(goal,lift[-1]))
        self.follow("rise",lift)
        center, rot = s.mouth(s.dst)
        end = center + rot[:,2]*(.036-s.depth[s.src[0]]+pitch)
        self.follow("travel",self.motion.move(end-s.data.xpos[s.target],.15))
        self.wait("brake",15)
        p,_ = s.relative(s.dst)
        self.result["carry_xy_error_mm"] = 1000*np.linalg.norm(p[:2])
        if abs(p[:2]).max()>=s.half or p[2]<=0 or s.contacts.floor:
            raise Stop("not_above_destination")

    def monitor(self):
        super().monitor()
        if self.phase=="hold":
            self.held += 1
        # Non-negative divider contact is a separate diagnostic, never a waiver.
        if self.s.data.ncon:
            a,b = self.s.data.contact.geom.T
            c = self.s.contacts
            hit = self.divider[b]&c.payload[a] | self.divider[a]&c.payload[b]
            if hit.any():
                self.side += 1

    def run(self, source, destination, **kwargs):
        self.side = self.held = 0
        self.motion.finish_alignment = False
        self.divider = np.char.find(self.s.contacts.names,"_Dividers_")>=0
        r = super().run(source,destination,**kwargs)
        s = self.s
        r.update(hold_ticks=self.held,divider_ticks=self.side,
                 lid_deg=s.lid_deg,lid_end_deg=125.-np.rad2deg(s.data.qpos[s.lid_idx]),
                 physics_hz=s.hz,control_hz=120,observation_hz=30,tips=s.tips,
                 stock=s.stock,model_key=s.model_key,simulator=mj.__version__)
        return r
