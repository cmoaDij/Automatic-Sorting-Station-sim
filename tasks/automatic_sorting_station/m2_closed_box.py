"""Check the opposite hand against the actual closed box and its locating dock."""

from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
from box_grip_plan import arm_home
from m2_layout import ROOT
from motion import CollisionScene, MotionError, pose
from piper_eaik import AnalyticPiper
from pxr import UsdGeom
from scipy.spatial.transform import Rotation


def closed_scene(stage, box):
    """Put both halves of the selected box in their authored closed relationship."""
    model = AnalyticPiper(stage, ROOT + "/RobotOpposite")
    body = ROOT + "/" + box
    lid = body + "Lid"
    guard = CollisionScene(stage, model, body, "")
    spare = ROOT + "/SpareBox"
    closed = pose(stage, body) @ np.linalg.solve(pose(stage, spare), pose(stage, spare + "Lid"))
    for i, (shape, *_) in enumerate(guard.fixture):
        if shape.owner == lid:
            part = guard.placed(shape, closed)
            # A finger may touch the lid during closure. Preserve the separate
            # part name so a lid-only grip is never counted as a body grip.
            guard.fixture[i] = (replace(shape, owner=body), *part[1:])
    guard.update_tubes({shape.owner: pose(stage, shape.owner) for shape in guard.tubes})
    shell = stage.GetPrimAtPath(body + "/Shell/Surface")
    bounds = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(shell).ComputeAlignedRange()
    return model, guard, np.array(bounds.GetMin()), np.array(bounds.GetMax())


def pinches(lo, hi, maximum):
    """Sample under the bottom edge, at the cover seam, and across body corners."""
    up = np.array([0., 0., 1.])
    center = (lo + hi)/2
    for dim, sign in product((1,0), (1,-1)):
        normal = np.eye(3)[dim] * sign
        for along, pitch, roll, depth in product((0., .35, -.35), (0., 15., -15., 30.), (0.,20.,-20.), (.001,.004,.008)):
            target = center.copy()
            target[dim] = (hi if sign > 0 else lo)[dim] - sign*depth
            target[1-dim] += along*(hi-lo)[1-dim]
            ang = np.deg2rad(pitch)
            forward = -np.cos(ang)*normal + np.sin(ang)*up
            jaw = np.cos(ang)*up + np.sin(ang)*normal
            att = np.column_stack((jaw,np.cross(forward,jaw),forward)) @ Rotation.from_euler("z",roll,degrees=True).as_matrix()
            yield "side and bottom edge", target, att, maximum
    for xs,ys in product((1.,-1.), repeat=2):
        outward = np.array([xs,ys,0.])/np.sqrt(2)
        across = np.array([-ys,xs,0.])/np.sqrt(2)
        corner = np.array([(hi if xs>0 else lo)[0],(hi if ys>0 else lo)[1],0.])
        for inset, height, pitch in product((.006,.012,.018,.024), (.25,.5,.75,.95), (0.,15.,-15.,30.,-30.)):
            ang=np.deg2rad(pitch)
            forward = -np.cos(ang)*outward + np.sin(ang)*up
            att = np.column_stack((across,np.cross(forward,across),forward))
            target = corner - inset*outward
            target[2] = lo[2]+height*(hi[2]-lo[2])
            # The span across the two perpendicular sides is twice the inset.
            yield "corner",target,att,min(maximum,2*inset+.012)


def closed_grasp(stage, box, start, *, accept=None):
    model, guard, lo, hi = closed_scene(stage,box)
    fingers = [s for s in guard.moving if s.owner in model.fingers]
    object_parts = [s for s in guard.fixture if s[0].owner == guard.source]
    free_width = model.closed_gap+model.limit_opening
    rejected=Counter()
    checked_approaches = 0
    start=np.asarray(start)

    def checked(q, last, gap, contact=False):
        if np.max(abs(q-last)) > .35 or np.linalg.cond(np.vstack(model.point_jacobians(q,model.flange(q)[:3,3]))) > 30:
            raise MotionError("joint step or Jacobian limit")
        guard.require_clear(q,gap,fingers_touch=contact)

    for kind, target, attitude, width in pinches(lo,hi,free_width):
        touch = target - attitude @ model.grasp_in_flange
        opened = model.opening(width)
        try:
            solutions = model.solutions(touch,attitude,start)
        except MotionError:
            rejected["touch outside joint limits"]+=1
            continue
        for q in solutions:
            try:
                checked(q,q,opened)
                # Locate each physical finger's first touch independently. If
                # one side must enter the solid before the other can touch, this
                # aperture cannot establish a geometrically opposed grip.
                seen={}
                for gap in np.linspace(opened,0.,int(np.ceil(opened/.0005))+1):
                    checked(q,q,gap,True)
                    bodies=model.bodies(q,gap)
                    for s in fingers:
                        part=guard.placed(s,bodies[s.owner])
                        for obj in object_parts:
                            if (np.all(part[2]<=obj[3]) and np.all(obj[2]<=part[3]) and
                                    guard.intersects(part,obj)):
                                seen.setdefault(s.owner,set()).add(obj[0].name)
                    if seen:
                        break
                if set(seen)!=model.fingers or not any(
                        path.startswith(guard.source+"/") for hits in seen.values() for path in hits
                ):
                    raise MotionError("first closure contact did not span both fingers and the box body")
                path=[q.tolist()]
                for d in np.linspace(.002,.032,16):
                    next_q=model.solve(touch-d*attitude[:,2],attitude,q)
                    checked(next_q,q,opened)
                    path.append(next_q.tolist())
                    q=next_q
                approach=path[::-1]
                candidate = dict(
                    approach_reachable=True,
                    grasp=kind,
                    open_m=width,
                    closed_slider_m=float(gap),
                    contact_parts={f: sorted(hits) for f, hits in seen.items()},
                    local_approach_joints=approach,
                    box=box,
                    scope="collision-checked local approach and first opposed closure",
                )
                checked_approaches += 1
                if accept is None:
                    return candidate
                if accept(candidate):
                    return dict(candidate, transfer_candidate=True)
                rejected["candidate did not connect to the requested transfer"] += 1
            except MotionError as e:
                rejected[str(e)]+=1
    result = dict(
        approach_reachable=checked_approaches > 0,
        box=box,
        maximum_gap_m=free_width,
        body_size_m=(hi-lo).tolist(),
        attempted_failures=rejected.most_common(12),
        scope="local approach to the closed box and two-finger closure",
    )
    if accept is not None:
        result.update(transfer_candidate=False, checked_approaches=checked_approaches)
    return result
