"""Screen the opposite arm's first exchange stroke with the primary parked."""

from collections import Counter
from itertools import product

import numpy as np
from box_grip_plan import arm_home, finger_points_in_flange
from lid_sweep import PUSH_GAP_M, READY_CLEARANCE_M, lid_rotation, lid_target
from m2_layout import ROOT
from motion import CollisionScene, MotionError, apply, pose
from piper_eaik import AnalyticPiper
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


def lid_route(stage, box):
    """Follow the authored hinge from its open state to the closed spare-box attitude."""
    name = ROOT + "/Box_" + box
    lid = name + "Lid"
    model = AnalyticPiper(stage, ROOT + "/RobotOpposite")
    home = arm_home(stage, model.root)
    gap = model.opening(PUSH_GAP_M)
    fingers = finger_points_in_flange(stage, model, home, gap)
    guard = CollisionScene(stage, model, lid, "")
    indices = [i for i, part in enumerate(guard.fixture) if part[0].owner == lid]
    body = pose(stage, name)
    # Both stocked boxes and the closed spare carry the same calibrated lid.
    spare = ROOT + "/SpareBox"
    closed = body @ np.linalg.solve(pose(stage, spare), pose(stage, spare+"Lid"))
    hinge = UsdPhysics.RevoluteJoint.Get(stage, name+"Hinge")
    pivot = apply(body, np.array(hinge.GetLocalPos0Attr().Get()))
    initial_tf = pose(stage, lid)
    initial = np.rad2deg(Rotation.from_matrix(initial_tf[:3,:3] @ closed[:3,:3].T).magnitude())
    plate = UsdGeom.Mesh.Get(stage, lid + "/HandlingCollisions/Plate")
    patch = closed @ np.linalg.solve(initial_tf, pose(stage, str(plate.GetPath())))
    points = apply(patch, np.array(plate.GetPointsAttr().Get()))
    lo, hi = points.min(0), points.max(0)

    def put(angle):
        rot = lid_rotation(angle)
        frame = closed.copy()
        frame[:3,:3] = rot @ closed[:3,:3]
        frame[:3,3] = pivot + rot @ (closed[:3,3]-pivot)
        for i in indices:
            placed = guard.placed(guard.fixture[i][0], frame)
            guard.fixture[i] = guard.obstacles[i] = placed
            guard.bounds_min[i],guard.bounds_max[i] = placed[2:]
        return frame

    if not indices or not np.allclose(put(initial),initial_tf,atol=1e-5):
        raise ValueError("The hinged lid sweep does not reproduce the authored open pose")

    def check(q, previous, touching):
        if np.max(abs(q-previous)) > .35 or np.linalg.cond(
                np.vstack(model.point_jacobians(q, model.flange(q)[:3,3]))) > 30:
            raise MotionError("joint travel or Jacobian limit")
        guard.require_clear(q,gap,fingers_touch=touching)

    def approach(seed, target, attitude):
        for back, rise in ((0.,0.),(.045,.065),(.085,.080),(.065,.12),(.10,.15),(.08,.035)):
            points_q = [home.tolist()]
            try:
                via = [model.solve(target + [0,back,rise],attitude,seed)] if back else []
                for end in [*via, seed]:
                    begin = np.asarray(points_q[-1])
                    count = max(1,int(np.ceil(np.max(abs(end - begin)) / .007)))
                    for q in np.linspace(begin,end,count+1)[1:]:
                        check(q,np.asarray(points_q[-1]),False)
                        points_q.append(q.tolist())
            except MotionError:
                continue
            return points_q
        raise MotionError("all six parked-arm approaches were obstructed")

    rejected = Counter()
    best = None
    for x, y, twist, start_pitch, final_pitch, sign in product(
            (.5,.25,.75,.1,.9),(.5,.25,.75),(0.,45.,-45.,90.,-90.,180.),
            (-8.,7.,21.,-21.),(-72.,-83.,-61.),(-1.,1.)):
        contact = lo + (hi-lo)*[x,y,1.]
        args = (initial,pivot,contact,(final_pitch,start_pitch),sign,fingers)
        put(initial)
        target,r,_ = lid_target(initial,*args,clearance=READY_CLEARANCE_M,twist_deg=twist)
        try:
            seeds = model.solutions(target,r,home)
        except MotionError:
            rejected["ready pose outside joint limits"] += 1
            continue
        for seed in seeds:
            points_q = [home.tolist()]
            stage_name = "parked approach"
            try:
                put(initial)
                check(seed,seed,False)
                stage_name = "closed-lid endpoint"
                put(0.)
                end_xyz,end_att,_ = lid_target(0.,*args,twist_deg=twist)
                for end in model.solutions(end_xyz,end_att,seed):
                    try:
                        check(end,end,True)
                    except MotionError:
                        continue
                    break
                else:
                    raise MotionError("no clear opposed-arm wrist configuration at the closed lid")
                put(initial)
                points_q = [seed.tolist()]
                stage_name = "initial lid contact"
                previous = seed
                for distance in np.linspace(READY_CLEARANCE_M,0.,7)[1:]:
                    xyz,att,_ = lid_target(initial,*args, clearance=distance,twist_deg=twist)
                    q=model.solve(xyz,att,previous)
                    check(q,previous,distance==0)
                    points_q.append(q.tolist())
                    previous=q
                stage_name = "lid rotation"
                lever = np.linalg.norm(contact-pivot)
                count = max(1,int(np.ceil(lever * np.deg2rad(initial) / .002)))
                for angle in np.linspace(initial,0.,count+1)[1:]:
                    put(angle)
                    xyz,att,_=lid_target(angle,*args,twist_deg=twist)
                    q=model.solve(xyz,att,previous)
                    check(q,previous,True)
                    points_q.append(q.tolist())
                    previous=q
                put(initial)
                stage_name = "parked approach"
                points_q = approach(seed,target,r) + points_q[1:]
            except MotionError as exc:
                rejected[stage_name + ": " + str(exc)] += 1
                best = max(best or 0, len(points_q))
                continue
            return {"lid_close_path":True,"closed_contact_world_m":contact.tolist(),
                    "hinge_travel_deg":float(initial),"tangent_twist_deg":twist,"joints_rad":points_q,
                    "scope":"parked opposite arm to approach, contact and closed-lid configuration"}
    return {"lid_close_path":False,"hinge_travel_deg":float(initial),
            "attempt_failures":rejected.most_common(12),"max_checked_waypoints":best,
            "scope":"no clear connected lid-closing path in the tested candidates"}
