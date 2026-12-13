"""Reset dense or isolated physical pickup stock in the local M2 fixture."""

from dataclasses import dataclass

import numpy as np
import torch

from m2_layout import RESTING_GAP_M, ROOT, SLOTS, positions, support_depths


REFERENCE_VIAL = "Rack_A_R01_C01"
SLOT_INDEX = {f"{rack}/{slot}": i for i, (rack, _, _, slot) in enumerate(SLOTS)}


@dataclass(frozen=True)
class LocalInventory:
    view: object
    target_leaf: str
    body_leaves: tuple[str, ...]
    vial_rows: torch.Tensor
    target_rows: torch.Tensor
    spawn_xyz: torch.Tensor
    active: torch.Tensor
    addresses: tuple[tuple[str | None, ...], ...]
    rim_xyz: torch.Tensor
    mouth_depth_m: torch.Tensor
    stock_evidence: tuple[str, ...]


def local_spawn(cases, cells, floors, body_leaves):
    """Build lane-local positions using the same target, neighbor and parking order as M2."""
    if len(body_leaves) != 9 or body_leaves[0] != REFERENCE_VIAL or tuple(sorted(body_leaves)) != body_leaves:
        raise ValueError("The local pickup stock requires the reference vial and eight sorted neighbor bodies")
    xyz = np.empty((len(cases), len(body_leaves), 3))
    labels = []
    for lane, case in enumerate(cases):
        load = case["load"]
        if case["kind"] != "pick" or load not in ("dense", "sparse"):
            raise ValueError("The local stock reset requires an explicit dense or sparse pickup case")
        address = case["source"]
        qualification = case["pickup_qualification"]
        if qualification["address"] != address:
            raise ValueError(f"The registered pickup route does not belong to {address}")
        index = SLOT_INDEX[address]
        rack, row, col, _ = SLOTS[index]
        neighbors = ()
        if load == "dense":
            neighbors = tuple(f"{r}/{slot}" for r, i, j, slot in SLOTS
                              if r == rack and max(abs(i - row), abs(j - col)) == 1)
            stock = qualification["stock"]["occupied_addresses"]
            if len(stock) != len(neighbors) + 1 or set(stock) != {address, *neighbors}:
                raise ValueError(f"The stock does not match the qualified dense trial for {address}")
        labels.append((address, *neighbors, *([None] * (8 - len(neighbors)))))
        for body, location in enumerate(labels[-1]):
            if location is None:
                xyz[lane, body] = (1.9 + (body - 1) * 0.03, 1.7, 0.10)
            else:
                xyz[lane, body] = cells[SLOT_INDEX[location]]
                xyz[lane, body, 2] = floors[rack] + RESTING_GAP_M
    return xyz, tuple(labels)


def configure_local_inventory(station, stage, cases):
    """Install explicit stock starts and expose the active rows in each physical lane."""
    from m2_seated_height import top

    if len(cases) != station.count:
        raise ValueError("Each physical replica needs a local pickup case")
    view, inventory_lanes, base_xyz, base_quat = station.props[0]
    row_by_body = {(lane, path.rsplit("/", 1)[1]): row for row, (lane, path) in enumerate(
        zip(inventory_lanes.tolist(), view._physics_view.prim_paths, strict=True)
    )}
    body_leaves = tuple(sorted(leaf for lane, leaf in row_by_body if lane == 0))
    if len(row_by_body) != 9 * station.count:
        raise ValueError("Construct the station with local stock before loading the pickup cases")
    arm_lanes = station.arm_lanes["primary"]
    cases_by_arm = [cases[lane] for lane in arm_lanes.tolist()]
    vial_rows = torch.as_tensor([[row_by_body[lane, leaf] for leaf in body_leaves]
                                 for lane in arm_lanes.tolist()], device=station.device)
    cells = positions(stage)
    floors = {rack: top(stage, f"{ROOT}/Box_{rack}/SlotFloor") for rack in "AB"}
    local, addresses = local_spawn(cases_by_arm, cells, floors, body_leaves)
    spawn = torch.as_tensor(local, dtype=base_xyz.dtype, device=station.device) + station.origins[arm_lanes, None]
    xyz, quats = base_xyz.clone(), base_quat.clone()
    xyz[vial_rows] = spawn
    quats[vial_rows] = quats.new_tensor([1.0, 0.0, 0.0, 0.0])
    station.props[0] = (view, inventory_lanes, xyz, quats)
    active = torch.as_tensor([[address is not None for address in lane] for lane in addresses],
                             device=station.device)
    rims = torch.as_tensor(cells[[SLOT_INDEX[case["source"]] for case in cases_by_arm]],
                           device=station.device, dtype=base_xyz.dtype)
    depths = support_depths(stage)
    mouth_depth = rims.new_tensor([depths[case["source"].split("/")[0]] for case in cases_by_arm])
    stock_evidence = tuple("matched_m2_dense_layout" if case["load"] == "dense" else "derived_isolated_target"
                           for case in cases_by_arm)
    return LocalInventory(view, REFERENCE_VIAL, body_leaves, vial_rows, vial_rows[:, 0],
                          spawn, active, addresses, rims, mouth_depth, stock_evidence)
