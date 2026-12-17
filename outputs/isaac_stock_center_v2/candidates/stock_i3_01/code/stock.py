"""Per-station inventory authoring and verification, before the first solve."""

from dataclasses import dataclass

import numpy as np
import station
from pxr import UsdGeom, UsdPhysics


@dataclass
class Inventory:
    src: str
    dst: str
    labels: list[str]
    paths: list[str]

    @property
    def racks(self):
        return [int(label[0] == "B") for label in self.labels]


def path_at(ns, path):
    return ns + path.removeprefix("/World")


def inventories(stage, reference, prefixes, pairs):
    """A single template topology with one vacancy and one permutation per clone.

    The first scene already has its own vacancy. For each different destination,
    assign that vial's actor to the template vacancy in USD. The prim path is a
    permanent identity. The actual cell is the initialSlot relationship.
    """
    slots = {a: slot for a, slot, _ in station.addresses()}
    vacancy = pairs[0][1]
    paths = {a: p for a, _, p in station.addresses() if a != vacancy}
    actors = reference.GetPrimAtPath(station.TUBES).GetChildren()
    if {str(p.GetPath()) for p in actors} != set(paths.values()):
        raise ValueError(f"Template must have one empty cell at {vacancy}")
    for p in actors:
        body = UsdPhysics.RigidBodyAPI(p)
        if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
            raise ValueError(f"Expected an independent rigid vial at {p.GetPath()}")

    cache = UsdGeom.XformCache()

    def transform(path):
        return cache.GetLocalToWorldTransform(reference.GetPrimAtPath(path))

    # Match station.stock including the registered height and foot pose.
    seated = transform(paths["A/A1"]) * transform(slots["A/A1"]).GetInverse()
    seat = seated * transform(slots[vacancy]) * transform(station.TUBES).GetInverse()
    result = []
    for ns, (src, dst) in zip(prefixes, pairs, strict=True):
        assignment = paths.copy()
        if dst != vacancy:
            actor = assignment.pop(dst)
            assignment[vacancy] = actor
            prim = stage.GetPrimAtPath(path_at(ns, actor))
            station.set_matrix(prim, seat)
            prim.GetRelationship("tube:initialSlot").SetTargets([path_at(ns, slots[vacancy])])
        labels = [src, *(a for a in slots if a != src and a != dst)]
        result.append(Inventory(src, dst, labels, [assignment[a] for a in labels]))
    return result


def verify_positions(rig):
    """Check all actual body origins against assigned slots on the first CUDA read."""
    expected = np.array([[rig.plan.slot[a] for a in inv.labels] for inv in rig.stock])
    offset = rig.vials[..., :3] - expected
    half = rig.plan.info["geometry"]["rack"]["clear_width_m"] / 2
    bad = np.argwhere((np.abs(offset[..., :2]) >= half).any(axis=2) | (offset[..., 2] >= 0))
    if len(bad):
        i, j = bad[0]
        inv = rig.stock[i]
        raise RuntimeError(
            f"Wrong first-step pose in lane {i} at {inv.labels[j]} "
            f"({inv.paths[j]}), delta mm {offset[i, j] * 1000}"
        )
    return np.linalg.norm(offset[..., :2], axis=2).max(axis=1) * 1000
