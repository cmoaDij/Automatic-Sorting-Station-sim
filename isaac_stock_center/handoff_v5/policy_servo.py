"""Run the two trained TorchScript actors on native RGB. All lengths in mm except IK."""
from hashlib import sha256
import numpy as np
from vision_tool_pose import pose_at
import torch

SPAN=np.array([.16,.16,3.2,1.8,1.8])
OPEN=8.4
# Measured fractional release from take A, rescaled to the calibrated CAD gap.
POLICY_MM=(7.0, 7.146, 7.484, 7.909, 8.235, 8.4)
# Preserve the measured reference and limit initial motion under load.
MEASURED_MM=(7.0, 7.854, 8.474, 8.75, 8.913, 9.0)
DRIVE_MM=(7.0, 7.2, 7.4, 7.6, 8.3, 9.0)
PROFILE_SHA256="ada40e7c7266bc402de329096e577815738feb7f76e5aefa37d1f1f670dc4661"
MAX_PRELOAD_MM=0.010


def width_drive(width,pick):
    if pick:
        return width
    if not POLICY_MM[0]<=width<=OPEN:
        raise ValueError("Width out of range")
    return float(np.interp(width,POLICY_MM,DRIVE_MM))


# MuJoCo's placement policy learned a nearly constant wrist setting in
# addition to its time-varying corrections. In the PhysX actuator convention
# place the neutral jaw at the end of transfer. Median commands k=1..68
# from the 16 training pairs, rounded to 1 um and 1 urad (trim_calibration.py).
# Units: [mm, mm, mm, mrad, mrad, mm], independent of rack and target.
PLACE_DATUM=np.array([0.,.094,0.,1.686,0.,0.])


class Servo:
    def __init__(self,xy_mm,tip_m,seat_bias_mm=0.,yaw_deg=0):
        self.xy=np.asarray(xy_mm)
        self.tip=tip_m
        self.yaw_deg=yaw_deg
        self.bias=seat_bias_mm
        self.k=0
        self.pick=True
        self.width=OPEN
        self.origin=0.
        self.u=np.array([0.,0.,24.,0.,0.,OPEN])

    def handoff(self):
        self.pick=False
        self.width=self.u[5]
        self.k=0
        self.u=np.array([0.,0.,36.,0.,0.,self.width])

    def history(self):
        return np.array([self.k,*self.u,self.origin],np.float32)

    def pose(self,*,index=None,state=None):
        u=self.u if state is None else state
        i=(0 if self.pick else 1) if index is None else index
        # Do not rewrite the actor's own command history or warm-up pose.
        if not self.pick and self.k:
            u=u-PLACE_DATUM
            # Apply only to the IK target. Preserve raw commands for the GRU.
            # The seat bias is fully applied here only below 6 mm.
            u[2]=max(u[2],self.origin-MAX_PRELOAD_MM-self.bias)
        # A fixed height calibration is applied only to placement.
        return pose_at(self.xy[i],self.tip,u,self.yaw_deg,placement=not self.pick,
                       seat_bias_mm=0. if self.pick else self.bias)

    def command(self,action):
        a=np.asarray(action,float)
        if a.shape!=(6,) or not np.isfinite(a).all() or np.max(abs(a))>1.:
            raise ValueError("Invalid action")
        u=np.empty(6)
        u[:5]=SPAN*a[:5]
        u[2]+=self.u[2]
        if not -1.5<=u[2]<=48.545:
            raise ValueError("Travel limit")
        lo=7. if self.pick else self.width
        u[5]=lo+(OPEN-lo)*np.clip(.5+a[5]/1.6,0.,1.)
        self.u=u
        self.k+=1
        if self.pick and self.k==39:
            self.origin=u[2]
        return self.pose(),width_drive(u[5],self.pick)*.001


class Actor:
    def __init__(self,path):
        self.sha=sha256(path.read_bytes()).hexdigest()
        self.model=torch.jit.load(str(path),map_location="cpu").eval()
        self.memory=torch.zeros(1,128)

    @torch.inference_mode()
    def step(self,images,history):
        args=[torch.as_tensor(x)[None] for x in (*images,history)]
        action,self.memory=self.model(*args,self.memory)
        return action[0].numpy()
