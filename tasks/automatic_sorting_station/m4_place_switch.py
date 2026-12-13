"""Select a live-scan placement branch from two heatmaps of the same wrist sample."""

import json

import numpy as np
import torch

from m2_observation import flange_fk
from m4_curriculum import PROJECT, digest
from m4_observation import ActorObservation, PolicyInput
from m4_switch import choose_bridge, tensor_sha256
from perception.vision import slot_center


PAIR = ("A/G5", "A/G6")
SOURCE = "A/F5"
DEVELOPMENT_PAIR = ("B/F5", "B/F6")
DEVELOPMENT_FIXTURE = PROJECT / "MyResults/M4/development/place_switch_second_pair.RKsnH4"
DEVELOPMENT_STOCK = 115


def development_binding(schedule=None):
    """Read the checked naturally vacant B-side fixture and authorize its exact plan."""
    from m4_campaign import file_sha256

    path = DEVELOPMENT_FIXTURE / "binding.json"
    if file_sha256(path) != "645d5d1ab53e667d7ebb1eebf4c3c87b49618e9b7fa6506acf0b481ffaa8034b":
        raise ValueError("The registered B/F5–B/F6 placement fixture changed")
    if schedule is not None and file_sha256(schedule) != "4e2e92346dc07c092143804854831e656beb5fe992bec6619e53d2c516905d64":
        raise ValueError("Use the registered B/F5–B/F6 development placement schedule")
    return json.loads(path.read_bytes())


def save_postscan_state(output, step, paths, arm, tubes, source_box, destination_box):
    """Persist the live body and arm samples at the verified scanner pose."""
    vial_xyz, vial_quat = tubes.get_world_poses()
    source_xyz, source_quat = source_box.get_world_poses()
    destination_xyz, destination_quat = destination_box.get_world_poses()
    raw = {
        "full_joint_positions": arm.get_joint_positions(), "full_joint_velocities": arm.get_joint_velocities(),
        "vial_world_xyz": vial_xyz, "vial_world_quaternion": vial_quat, "vial_world_velocities": tubes.get_velocities(),
        "source_box_xyz": source_xyz, "source_box_quaternion": source_quat, "source_box_velocities": source_box.get_velocities(),
        "destination_box_xyz": destination_xyz, "destination_box_quaternion": destination_quat,
        "destination_box_velocities": destination_box.get_velocities(),
    }
    saved = output / "postscan_state.pt"
    with saved.open("xb") as stream:
        torch.save({"physics_step": step, "vial_paths": paths, "arm_dof_names": list(arm.dof_names),
                    "measurements": {name: value.detach().cpu() for name, value in raw.items()}}, stream)
    return {"file": saved.name, "sha256": tensor_sha256(*raw.values()), "physics_step": step}


def plan_branches(planner, checked, current, carried, attitude, width, midpoint, goals):
    """Precheck both lateral bridges with the same actually carried vial transform."""
    branches = {}
    for address, goal in goals.items():
        offset = goal[:2] - midpoint[:2]
        path = planner.cartesian(current, goal - attitude @ carried[:3, 3], attitude,
                                 width, holding=carried, fine=True)
        path = checked(path, width, carried)
        branches[address] = {"joints_rad": path.tolist(),
                             "direction_world_xy": (offset / np.linalg.norm(offset)).tolist()}
    return {"pair": list(goals), "branches": branches}


@torch.no_grad()
def decide(overlay, requested_address, target_joints, branches, *, physical_state, approach, training_features=None):
    """Evaluate one ordered heatmap. Both inputs are built from one live frame and time sample."""
    pair = tuple(branches["pair"])
    q = overlay.arm.get_joint_positions(joint_indices=overlay.axes)
    dq = overlay.arm.get_joint_velocities(joint_indices=overlay.axes)
    slides = overlay.arm.get_joint_positions(joint_indices=overlay.jaws)
    target = overlay.tensor(target_joints)[None]
    flange = flange_fk(overlay.model, q)
    goal = flange_fk(overlay.model, target)
    lag = goal[:, :2, 3] - flange[:, :2, 3]
    aperture = slides[:, 0] - slides[:, 1] + overlay.model.closed_gap
    raw = overlay.wrist.get(overlay.world)
    encoder = ActorObservation(overlay.vision.K, overlay.vision.flange_from_camera, 2, q.device)
    cells = (address.split("/") for address in pair)
    points = np.asarray([slot_center(overlay.vision.rack, f"Rack_{rack}", slot) for rack, slot in cells])
    encoder.set_orders(torch.arange(2, device=q.device), overlay.rack.expand(2, -1, -1),
                       overlay.tensor(points), overlay.tensor([[338.0, 317.0]]).expand(2, -1),
                       q.new_zeros((2, 2)))
    observation = encoder.observe(raw.expand(2, -1, -1, -1), flange.expand(2, -1, -1), q.expand(2, -1),
                                  dq.expand(2, -1), target.expand(2, -1), lag.expand(2, -1), aperture.expand(2))
    if not encoder.visible.all():
        raise ValueError("Both placement slots must be visible in the shared wrist crop")
    common_pixel_error = observation.pixel_error.mean(dim=0, keepdim=True).expand(2, -1)
    inputs = PolicyInput(observation.images, observation.history, common_pixel_error)
    public_hashes = [tensor_sha256(inputs.images[i, [0, 1, 2, 4, 5, 6]], inputs.history[i], inputs.pixel_error[i])
                     for i in range(2)]
    heatmap_hashes = [tensor_sha256(inputs.images[i, [3, 7]]) for i in range(2)]
    if public_hashes[0] != public_hashes[1] or heatmap_hashes[0] == heatmap_hashes[1]:
        raise RuntimeError("The placement switch must vary only the heatmap channels")
    index = pair.index(requested_address)
    selected = PolicyInput(*(value[index:index + 1] for value in inputs))
    initial_state = tensor_sha256(q, dq, target, aperture, *physical_state)
    approach_hash = digest(approach)
    input_path = overlay.trace.with_name("placement_switch_inputs.pt")
    record = {"inputs": [value.detach().cpu() for value in inputs],
              "slots": pair, "initial_state_sha256": initial_state, "approach_sha256": approach_hash,
              "initial_public_without_heatmap_sha256": public_hashes[0], "initial_heatmap_sha256": heatmap_hashes}
    if pair == DEVELOPMENT_PAIR:
        record = {"physical_state": [value.detach().cpu() for value in physical_state],
                  "feedback": [value.detach().cpu() for value in (q, dq, target, aperture)],
                  "flange": flange[0].detach().cpu(), "checked_branches": branches,
                  "approach_joints_rad": approach, "physics_step": overlay.world.current_time_step_index, **record}
    with input_path.open("xb") as stream:
        torch.save(record, stream)
    if training_features is None:
        actor = overlay.actors["place"]
        actions = [actor(*(value[i:i + 1] for value in inputs)) for i in range(len(pair))]
        action = actions[index]
    else:
        action = overlay.training.decide("place", selected, *training_features)
    if action.shape != (1, 5):
        raise RuntimeError("The placement actor must return one five-component action")
    branch = choose_bridge(action[0], flange[0], branches)
    receipt = {
        "phase": "placement", "address": requested_address, "branch_address": branch,
        "selected_address": None, "success": False, "reason": None, "action": action[0].tolist(),
        "initial_state_sha256": initial_state, "approach_sha256": approach_hash,
        "initial_public_without_heatmap_sha256": public_hashes[0],
        "initial_heatmap_sha256": heatmap_hashes[index], "actor_sha256": overlay.actor_hashes["place"],
        "live_checked_branches_sha256": digest(branches), "policy_inputs": input_path.name,
    }
    if training_features is None:
        receipt["same_frame_policy_actions"] = dict(zip(pair, (value[0].tolist() for value in actions), strict=True))
    return receipt


def cell_floor_loads(contacts, box_path, box, cells):
    """Read positive normal reactions from the floor and localize them inside each CAD cell."""
    index, location, tolerance = contacts.floors[box_path]
    loads, points, normals, _, counts, starts = contacts.view.get_contact_force_data(dt=contacts.dt, clone=False)
    start, count = int(starts[0, index]), int(counts[0, index])
    region = slice(start, start + count)
    xyz = points[region].cpu().numpy() - contacts.origin
    local = (xyz - box[:3, 3]) @ box[:3, :3]
    vertical = loads[region, 0].cpu().numpy() * (normals[region].cpu().numpy() @ box[:3, 2])
    bearing = (np.abs(local[:, 2] - location[2]) <= tolerance) & (vertical > 0)
    result = {}
    for address, (slot_in_box, lower, upper) in cells.items():
        xy = local[:, :2] - slot_in_box[:2, 3]
        within = (xy >= lower).all(axis=1) & (xy <= upper).all(axis=1)
        result[address] = float(vertical[bearing & within].sum())
    return result
