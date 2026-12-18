"""Single continuous PhysX trial with fresh RTX frames and the trained policies.

The actor receives (full wrist, marked side, raw crop, decoded D415 order,
command history, memory). The pre-existing physical judge may only reject.
"""
import json

import cv2
import numpy as np
from PIL import Image
import torch

from evidence import Reject
from m2_physics import CONTROL_HZ, PHYSICS_HZ
from m2_retention import MIN_FINGER_NORMAL_N
from m2_startup import STEPS
from policy_camera import Sensors
from policy_servo import MAX_PRELOAD_MM, Actor, Servo, OPEN, PLACE_DATUM, POLICY_MM, DRIVE_MM, PROFILE_SHA256
from vision_shaft import sample, confirm
from trajectory import approach, cartesian
from transfer import Transfer, OBS_STRIDE, SUBSTEPS


class PolicyTransfer(Transfer):
    def __init__(self,rig,args,reference,recorder=None):
        super().__init__(rig,args,reference,recorder)
        if not recorder or rig.n!=1 or args.start!="survey" or args.control!="centered":
            raise ValueError("Use one RTX station, centered finger drive and a survey start")
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.actor=[Actor(args.pick_actor),Actor(args.place_actor)]
        self.report.update(controller="PPO with live D435 wrist and D415 RGB",seat_bias_mm=args.seat_bias_mm,
                           actors=[x.sha for x in self.actor],policy_decisions=0,placement_datum=PLACE_DATUM.tolist(),
                           max_preload_mm=MAX_PRELOAD_MM,release_map_mm=[list(POLICY_MM),list(DRIVE_MM)],opening_profile=PROFILE_SHA256)
        self.pending=None
        self.rollouts={"pick":[],"place":[]}

    def run(self):
        with (self.args.output/"decisions.jsonl").open("x",buffering=1) as self.log:
            try:
                super().run()
            finally:
                for task,rows in self.rollouts.items():
                    if rows:
                        np.savez_compressed(self.args.output/(task+".npz"),
                                            **{k:[r[k] for r in rows] for k in rows[0]})

    def current(self):
        if self.rig.step!=self.recorder.rgb_step:
            raise Reject("stale_camera")
        return self.recorder.latest

    def at_camera_time(self,count):
        # Align planning holds to the next exposure without advancing the
        # physics timeline outside the central 120 Hz command loop.
        dt=(self.rig.step-STEPS)//SUBSTEPS
        return count+(-(dt+count))%(OBS_STRIDE//SUBSTEPS)

    def next_move(self):
        ctrl=self.servo
        k=ctrl.k
        pick=ctrl.pick
        task="pick" if pick else "place"
        raw=self.current()
        hist=ctrl.history()
        if pick and k==39:
            self.before=sample(self.sensors.marks,raw["SideD415"])
            Image.fromarray(raw["SideD415"]).save(self.args.output/"before_lift.png")
        obs,uv,event,marked=self.sensors.observe(raw,ctrl.pose(),pick,k)
        a=self.actor[0 if pick else 1].step(obs,hist)
        self.report["policy_decisions"]+=1
        pose,width=ctrl.command(a)
        q=self.plan.model.solve(pose[:3,3],pose[:3,:3],self.command[0,:6])
        if event is not None:
            Image.fromarray(raw["wrist"]).save(self.args.output/f"{task}_{k:03d}_wrist.png")
            if "pixel_uv" in event:
                Image.fromarray(marked).save(self.args.output/f"{task}_{k:03d}_marked.png")
        row=dict(task=task,k=k,step=self.rig.step,frame=self.recorder.frames-1,
                 crop_uv=uv,measurement=event,command=hist,action=a,q=q,width_m=width,
                 policy_width_mm=ctrl.u[5],drive_z_mm=1000*(pose[:3,3]+pose[:3,:3]@ctrl.tip)[2]-882.)
        print(json.dumps(row,default=lambda x:x.tolist(),allow_nan=False),file=self.log)
        clean=np.concatenate([cv2.resize(raw[name],(96,96),interpolation=cv2.INTER_AREA)
                              for name in ("wrist","SideD415")],axis=-1)
        self.rollouts[task].append(dict(k=k,step=self.rig.step,rgb=obs[0],raw=clean,crop=obs[1],addr=obs[2],
                                        command=hist,action=a))
        return np.linspace(self.command,np.r_[q,width][None],5)[1:]

    def policy(self,phase,end):
        def actions():
            while self.servo.k<end:
                yield from self.next_move()
        self.execute(phase,actions())

    def pickup(self):
        self.hold("survey",16)
        p=self.plan
        order=tuple(s.replace("/","") for s in p.pairs[0])
        clicks=None if self.args.clicks is None else np.reshape(self.args.clicks,(2,2))
        raw=self.current()
        # Joint encoder FK at the nadir exposure accounts for the deflection
        # of the wrist under gravity. No solver object pose is passed here.
        q=self.rig.q[0,0,:6].copy()
        self.sensors=v=Sensors.read(raw,order,self.recorder.projection,p.model.flange(q),clicks)
        for camera in ("wrist","SideD415"):
            Image.fromarray(raw[camera]).save(self.args.output/f"survey_{camera}.png")
        self.report.update(survey_step=self.rig.step,instruction=v.marks.record(),registration_mm=v.survey.targets(),
                           scanned=v.survey.states,encoder_q=q,projection=v.K)
        Image.fromarray(v.marks.mark(raw["SideD415"],True)).save(self.args.output/"marked_side.png")
        if self.args.until=="survey":
            from transfer import Cutoff
            raise Cutoff
        from vision_tool_pose import yaw_for
        yaw=yaw_for(v.marks.pair)
        self.report["tool_yaw_deg"]=yaw
        self.servo=c=Servo([v.survey.xy[k] for k in v.marks.pair],p.tip,self.args.seat_bias_mm,yaw)
        desired=c.pose()
        p.pregrasp=p.model.solve(desired[:3,3],desired[:3,:3],p.survey)[None]
        self.move("approach",approach(p))
        self.hold("settle",self.at_camera_time(16))
        if self.samples[0]["floor_normal_N"]<=0:
            raise Reject("source_not_supported")
        self.policy("descent",18)
        self.policy("pause",20)
        self.slider_limits=self.rig.slider_effort(self.args.slider_n)
        self.report["slider_limits_N"]=self.slider_limits
        self.policy("clamp",38)
        self.policy("close",42)
        if self.samples[0]["pad_N"].min()<MIN_FINGER_NORMAL_N:
            raise Reject("no_bilateral_grip")
        z=self.samples[0]["tube_base_in_slot_mm"][2]
        self.policy("lift",72)
        if c.u[2]-c.origin<36.:
            raise Reject("short_lift_command")
        self.policy("hold",87)
        j=self.judges[0]
        j.summary["lift_mm"]=self.samples[0]["tube_base_in_slot_mm"][2]-z
        if j.summary["hold_ticks"]!=PHYSICS_HZ//2:
            raise Reject("incomplete_hold")
        after=sample(v.marks,self.current()["SideD415"])
        Image.fromarray(self.current()["SideD415"]).save(self.args.output/"after_lift.png")
        self.report["side_visual"]=confirm(self.before,after)
        if not self.report["side_visual"]["detected"]:
            raise Reject("side_rgb_lift_unconfirmed")

    def go(self,phase,index,height,feed):
        # Same instrumented transport envelope as in MuJoCo. The gripper
        # width stays at the last pick command throughout loaded transit.
        state=np.array([0.,0.,height,0.,0.,self.servo.u[5]])
        pose=self.servo.pose(index=index,state=state)
        self.move(phase,cartesian(self.plan,self.command[:,:6],pose[None],feed))

    def carry(self):
        self.go("rise",0,56.672,.05)
        self.go("travel",1,56.672,.051999)
        self.hold("brake",16)
        row=self.samples[0]
        base=row["tube_base_in_slot_mm"]
        j=self.judges[0]
        j.summary["carry_xy_error_mm"]=np.linalg.norm(base[:2])
        if np.abs(base[:2]).max()>=1000*j.half or base[2]<=0 or row["foot_N"].any():
            raise Reject("not_above_destination")

    def seat(self):
        self.go("entry",1,36.,.05)
        self.hold("align",self.at_camera_time(16))
        self.servo.handoff()
        self.policy("insert",44)
        self.policy("fine",46)
        self.policy("seat",59)

        def support_actions():
            c=self.servo
            while c.k<105:
                prev=c.u[2]
                proposal=self.next_move()
                if c.u[5]>c.width:
                    self.pending=proposal
                    self.report["release_command"]=c.k
                    self.report["release_z_mm"]=prev
                    return
                yield from proposal
            raise Reject("no_opening_command")
        self.execute("support",support_actions())
        # Independent checks on the state before the first widening action.
        # On failure quit immediately. Never wait for a convenient contact.
        j=self.judges[0]
        row=self.samples[0]
        j.support(row)
        j.summary["before_release"]={key:row[key] for key in
             ("step","gap_um","tube_base_in_slot_mm","floor_normal_N","pad_N","immersed_wall_clearance_mm")}

    def place(self):
        self.slider_limits=self.rig.slider_effort(self.args.slider_n)
        def widening():
            yield from self.pending
            while self.servo.k<105 and self.servo.u[5]<OPEN:
                yield from self.next_move()
        self.execute("opening",widening())
        if self.servo.u[5]<OPEN or self.servo.k>=105:
            raise Reject("incomplete_opening")
        self.judges[0].release(self.samples[0])
        self.policy("withdraw",105)
        if self.servo.u[2]-self.report["release_z_mm"]<24.:
            raise Reject("incomplete_withdrawal")
        self.hold("settle_out",30)
        self.dwell_start=self.rig.step
        with (self.args.output/"inventory.jsonl").open("x",buffering=1) as self.inventory:
            self.hold("dwell",20*(CONTROL_HZ//30))
        self.judges[0].finish()
