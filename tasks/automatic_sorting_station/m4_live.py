"""Live CUDA pickup rollouts on the registered station and calibrated jaw route."""

from pathlib import Path

import numpy as np
import torch

from m2_jaw import set_width_target, smooth_fraction, travel_samples
from m2_layout import ROOT, SLOTS, overview_catalog, positions, support_depths
from m2_observation import flange_fk
from m2_retention import MIN_FINGER_NORMAL_N
from m2_sort import tube_path
from m4_residual import PickupResidual


PICK_OBSERVATION_DIM = 12
CONTROL_TICKS_PER_ACTION = 4


def pickup_program(model, route, rate, hold_seconds, *, pregrasp_ticks=0):
    """Sample the same descent, squeeze, lift and hold as the M3 pickup."""
    model.padded_jaw.check_route(route)
    opened = model.opening(route["entry_gap_m"])
    closed = model.opening(route["closed_gap_m"])
    subdivisions = rate // 30
    descent = np.asarray(route["descent"])
    descent_width = route.get("descent_widths_m")
    widths = (
        [opened] * len(descent)
        if descent_width is None
        else [model.opening(gap) for gap in descent_width]
    )
    commands = [np.r_[descent[0], widths[0]]] * pregrasp_ticks
    commands.extend(travel_samples(np.column_stack((descent, widths)), subdivisions, True))
    commands.extend([commands[-1]] * (rate // 8))
    close_start = commands[-1][-1]
    for tick in range(1, rate // 2 + 1):
        width = close_start + (closed - close_start) * smooth_fraction(tick / (rate // 2))
        commands.append(np.r_[descent[-1], width])
    commands.extend([commands[-1]] * (rate // 8))
    lift_start = len(commands)
    lift = travel_samples(np.asarray(route["lift"]), subdivisions * route.get("lift_time_scale", 1), True)
    commands.extend(np.r_[q, closed] for q in lift)
    hold_start = len(commands)
    commands.extend([commands[-1]] * round(hold_seconds * rate))
    return np.asarray(commands), lift_start, hold_start


class LivePickup:
    """Vector local pickup task with private contact measurement and public wrist observations."""

    def __init__(self, station, sensor, route, *, hold_seconds, reward_weights, dense_case=None):
        from isaacsim.core.prims import RigidPrim
        from pxr import Usd

        from m2_sort_contacts import SortContacts

        self.station = station
        self.sensor = sensor
        self.model = model = sensor.model
        self.arm = arm = station.arms["primary"]
        self.axes = station.axes["primary"]
        self.jaws = [arm.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
        self.driven = self.axes + self.jaws
        self.device = device = station.device
        self.count = count = station.count
        self.ids = torch.arange(count, device=device)
        self.weights = reward_weights
        self.residual = PickupResidual(model, device, count)
        pregrasp_ticks = station.control_hz // 8 if dense_case else 0
        arm_lanes = station.arm_lanes["primary"].tolist()
        routes = [route] * count if isinstance(route, dict) else [route[i] for i in arm_lanes]
        durations = [hold_seconds] * count if isinstance(hold_seconds, (int, float)) else [
            hold_seconds[i] for i in arm_lanes
        ]
        commands, lift, hold = zip(*(
            pickup_program(model, row, station.control_hz, duration, pregrasp_ticks=pregrasp_ticks)
            for row, duration in zip(routes, durations, strict=True)
        ), strict=True)
        lengths = [len(sample) for sample in commands]
        longest = max(lengths)
        self.program = self.tensor(np.stack([
            np.pad(sample, ((0, longest - len(sample)), (0, 0)), mode="edge") for sample in commands
        ], axis=1))
        self.length = torch.tensor(lengths, device=device)
        self.lift_start = torch.tensor(lift, device=device)
        self.hold_start = torch.tensor(hold, device=device)
        self.start_q = self.tensor([row["pregrasp_joints"] for row in routes])
        self.opened = self.tensor([model.opening(row["entry_gap_m"]) for row in routes])
        self.closed = self.tensor([model.opening(row["closed_gap_m"]) for row in routes])
        self.squeeze_start = torch.tensor([
            pregrasp_ticks + (len(row["descent"]) - 1) * (station.control_hz // 30) + station.control_hz // 8
            for row in routes
        ], device=device)
        self.effort = self.tensor([
            row.get("pickup_effort_limit_n", model.padded_jaw.slider_effort_limit_n) for row in routes
        ])
        stage = Usd.Stage.Open(station.scene)
        by_address = {(address[0], address[3]): address for address in SLOTS}
        self.addresses = [by_address[row["rack"], row["slot"]] for row in routes]
        self.orders = [f"{address[0]}/{address[3]}" for address in self.addresses]
        target_paths = [tube_path(address) for address in self.addresses]
        self.rim = self.tensor(positions(stage)[[SLOTS.index(address) for address in self.addresses]])
        self.rack_index = torch.tensor(["AB".index(address[0]) for address in self.addresses], device=device)
        depths = support_depths(stage)
        if dense_case:
            from m4_inventory import configure_local_inventory

            cases = [dense_case] * count if isinstance(dense_case, dict) else dense_case
            dense = configure_local_inventory(station, stage, cases)
            target_paths = ["/World/Tubes/" + dense.target_leaf] * count
            self.inventory, self.vial_rows, self.target_rows = dense.view, dense.vial_rows, dense.target_rows
            self.spawn = dense.spawn_xyz
            self.other_vials = dense.active & (self.vial_rows != self.target_rows[:, None])
            self.vial_racks = self.rack_index[:, None].expand_as(self.vial_rows)
        else:
            self.inventory, vial_lanes, vial_xyz, _ = station.props[0]
            vial_paths = list(self.inventory._physics_view.prim_paths)
            self.vial_rows = torch.stack([torch.where(vial_lanes == e)[0] for e in station.arm_lanes["primary"]])
            self.target_rows = torch.tensor(
                [vial_paths.index(f"/World/envs/env_{lane}" + path[6:])
                 for lane, path in zip(arm_lanes, target_paths, strict=True)], device=device,
            )
            self.other_vials = self.vial_rows != self.target_rows[:, None]
            self.spawn = vial_xyz[self.vial_rows]
            bodies = [path.rsplit("/", 1)[1].split("_")[1] for path in vial_paths]
            self.vial_racks = torch.tensor(["AB".index(name) for name in bodies], device=device)[self.vial_rows]
        self.mouth_depth = self.tensor([depths["A"], depths["B"]])[self.vial_racks]
        self.boxes = []
        for view, lanes, xyz, _ in station.props[1:3]:
            rows = torch.stack([torch.where(lanes == e)[0][0] for e in station.arm_lanes["primary"]])
            self.boxes.append((view, rows, xyz[rows]))
        self.origins = station.origins[station.arm_lanes["primary"]]
        self.contacts = []
        for lane, origin, path, address in zip(
            arm_lanes, self.origins.cpu().numpy(), target_paths, self.addresses, strict=True,
        ):
            prefix = f"/World/envs/env_{lane}"
            filters = [*sorted(model.fingers), f"{ROOT}/Box_{address[0]}"]
            target = RigidPrim(
                prefix + path[6:], name=f"m4_pick_contact_{lane}_{address[0]}_{address[3]}",
                reset_xform_properties=False, track_contact_forces=True,
                contact_filter_prim_paths_expr=[prefix + path[6:] for path in filters],
                max_contact_count=512,
            )
            target.initialize()
            self.contacts.append(SortContacts(stage, model, arm, target, filters, path, station.hz, origin))
        self.index = torch.zeros(count, dtype=torch.long, device=device)
        self.finished = torch.zeros(count, dtype=torch.bool, device=device)
        self.wrong_vial = self.finished.clone()
        self.hold_ok = ~self.finished
        self.target_q = self.start_q.clone()
        self.target_width = self.opened.clone()
        self.pad_load = self.tensor(np.zeros((count, 2)))
        self.initial_bottom = station.props[0][2][self.target_rows, 2]
        self.initial_rotation = station.props[0][3][self.target_rows]
        self.max_lift = torch.zeros_like(self.initial_bottom)
        self.first_clearance_rotation_deg = torch.zeros_like(self.initial_bottom)
        self.above_rim_seen = torch.zeros_like(self.finished)
        self.opposed_above_rim_samples = torch.zeros_like(self.length)
        self.completed_rollouts = torch.zeros_like(self.length)
        self.successful_rollouts = torch.zeros_like(self.length)
        self.capture_lanes = {}

    def configure_camera_age(self, ages_ms):
        ticks = np.rint(np.asarray(ages_ms) * self.station.control_hz / 1000).astype(int)
        if (ticks < 0).any() or (ticks > CONTROL_TICKS_PER_ACTION).any():
            raise ValueError("The sampled camera ages must fit in one policy interval")
        ages = ticks[self.station.arm_lanes["primary"].tolist()]
        self.capture_lanes = {
            CONTROL_TICKS_PER_ACTION - age: self.ids[self.tensor(ages) == age]
            for age in np.unique(ages)
        }
        return (1000 * ticks / self.station.control_hz).tolist()

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def _position_arm(self, ids, q, gap):
        jaw = torch.stack((gap, gap / 2, -gap / 2), dim=1)
        positions = torch.cat((q.expand(len(ids), -1).contiguous(), jaw), dim=1)
        self.arm.set_joint_positions(positions, indices=ids, joint_indices=self.driven)
        self.arm.set_joint_velocities(torch.zeros_like(positions), indices=ids, joint_indices=self.driven)
        self.arm.set_joint_position_targets(positions, indices=ids, joint_indices=self.driven)

    def register(self, bias_mm, *, constrain=False, light="reference", survey_catalog=None):
        from perception.vision import slot_center

        choices = overview_catalog(Path(self.station.scene), survey_catalog)
        poses = {}
        for row in choices:
            if row["passed"] and row["visible_slots"] == 200:
                poses.setdefault(row["light"], []).append(row)
        lights = [light] * self.count if isinstance(light, str) else [
            light[i] for i in self.station.arm_lanes["primary"].tolist()
        ]
        candidates = [poses[key] for key in lights]
        attempts = [[] for _ in candidates]
        for index in range(max(map(len, candidates))):
            lanes = [lane for lane, rows in enumerate(candidates)
                     if index < len(rows) and (not attempts[lane] or not attempts[lane][-1]["passed"])]
            if not lanes:
                break
            ids = self.ids[lanes]
            survey = [candidates[lane][index]["q"] for lane in lanes]
            self._position_arm(ids, self.tensor(survey), self.opened[ids])
            self.station.world.step(render=False)
            if index:
                # Let the tiled color history settle after changing the survey pose.
                for _ in range(5):
                    self.station.world.render()
            for record, joint_target in zip(self.sensor.register(lanes=lanes), survey, strict=True):
                lane = record["lane"]
                attempts[lane].append({**record, "survey_pose": candidates[lane][index]["pose"],
                                       "survey_joint_target_rad": joint_target})
        records = [history[-1] | ({"prior_attempts": history[:-1]} if len(history) > 1 else {})
                   for history in attempts]
        failed = [row for row in records if not row["passed"]]
        if failed:
            raise ValueError(f"M4 wrist registration failed before pickup: {failed}")
        geometry = self.sensor.vision.rack
        points = self.tensor(np.asarray([
            slot_center(geometry, "Rack_" + rack, slot) for rack, _, _, slot in self.addresses
        ]))
        points[:, 2] += geometry["tube_top_m"]
        teach = self.tensor([339.0, 336.0]).repeat(self.count, 1)
        bias = self.tensor(bias_mm) / 1000
        bias = bias[self.station.arm_lanes["primary"]] if bias.ndim == 2 else bias.expand(self.count, -1)
        if constrain:
            bias = self._bounded_bias(points, bias)
        self.sensor.set_orders(self.ids, points, teach, bias)
        self.effective_bias_mm = (1000 * bias).tolist()
        return records

    def _bounded_bias(self, points, request):
        from m2_target_check import SlotCheck, constrain_bias

        vision = self.sensor.vision
        check = SlotCheck(self.station, vision.K, vision.flange_from_camera)
        physical_centers, physical_axes = check.target_planes(
            self.addresses, vision.rack, [True] * self.count,
        )
        ticks = torch.arange(int(self.lift_start.max()), device=self.device)[:, None]
        planned = self.program[ticks.minimum(self.lift_start - 1), self.ids, :6]
        planned = torch.cat((self.start_q[None], planned), dim=0)
        camera = flange_fk(self.model, planned.reshape(-1, 6)) @ self.tensor(vision.flange_from_camera)
        registered = self.sensor.survey_rack.cpu().numpy()
        anchors = (registered[:, :3, :3] @ points.cpu().numpy()[..., None])[..., 0] + registered[:, :3, 3]
        selected, valid = constrain_bias(
            vision.K, camera.reshape(len(planned), self.count, 4, 4).cpu().numpy(),
            physical_centers, physical_axes, vision.rack["clear_width_m"], anchors,
            registered[:, :3, :2], request.cpu().numpy(),
        )
        if not valid.all():
            raise ValueError("The registered target projection leaves its CAD opening on the planned approach")
        return self.tensor(selected)

    def reset(self):
        return self.reset_done(torch.ones_like(self.finished))

    def adopt_ready_state(self):
        """Reinitialize the pickup controller at an already driven pregrasp."""
        self._reset_controller(self.ids)
        target, _, _, rotation = self._measure(sample_contacts=False)
        self.initial_bottom = target[:, 2] + self.origins[:, 2]
        self.initial_rotation = rotation
        self.sensor.reset_history(self.ids)
        return self._reset_observation(self.ids, full_reset=True)

    def initial_state_digests(self):
        import hashlib

        hashes = {lane: hashlib.sha256() for lane in self.station.arm_lanes["primary"].tolist()}
        for name, arm in self.station.arms.items():
            for tensor in (arm.get_joint_positions(), arm.get_joint_velocities()):
                for lane, value in zip(self.station.arm_lanes[name].tolist(), tensor.cpu().numpy(), strict=True):
                    hashes[lane].update(value.tobytes())
        for view, lanes, _, _ in self.station.props:
            xyz, quat = view.get_world_poses()
            rows = lanes.cpu().numpy()
            for tensor in (xyz - self.station.origins[lanes], quat, view.get_velocities()):
                values = tensor.cpu().numpy()
                for lane, state in hashes.items():
                    state.update(values[rows == lane].tobytes())
        return [state.hexdigest() for state in hashes.values()]

    def reset_done(self, done):
        ids = self.ids[done]
        self.station.reset(self.station.arm_lanes["primary"][ids])
        self._position_arm(ids, self.start_q[ids], self.opened[ids])
        self._reset_controller(ids)
        self.initial_bottom[ids] = self.station.props[0][2][self.target_rows[ids], 2]
        self.initial_rotation[ids] = self.station.props[0][3][self.target_rows[ids]]
        full_reset = len(ids) == self.count
        if full_reset:
            self.station.world.step(render=False)
        self.sensor.reset_history(ids)
        return self._reset_observation(ids, full_reset)

    def _reset_controller(self, ids):
        self.arm.set_max_efforts(
            self.effort[ids, None].expand(-1, 2).contiguous(),
            indices=ids, joint_indices=self.jaws[1:],
        )
        self.limit_effort = self.arm.get_max_efforts(joint_indices=self.driven)
        self.index[ids] = 0
        self.finished[ids] = False
        self.hold_ok[ids] = True
        self.wrong_vial[ids] = False
        self.max_lift[ids] = 0.0
        self.first_clearance_rotation_deg[ids] = 0.0
        self.above_rim_seen[ids] = False
        self.opposed_above_rim_samples[ids] = 0
        self.pad_load[ids] = 0.0
        self.target_q[ids] = self.start_q[ids]
        self.target_width[ids] = self.opened[ids]
        self.residual.reset(ids)

    def _reset_observation(self, ids, full_reset):
        from m4_ppo import PPOBatch, PolicyInput

        reset_batch, _ = self.observe(ids=None if full_reset else ids, sample_contacts=full_reset)
        if full_reset:
            self.batch = reset_batch
        else:
            repaired = (
                old.index_copy(0, ids, new) for old, new in
                zip(self.batch.observation, reset_batch.observation, strict=True)
            )
            self.batch = PPOBatch(
                PolicyInput(*repaired), self.batch.privileged.index_copy(0, ids, reset_batch.privileged),
            )
        return self.batch

    def _measure(self, sample_contacts):
        stock, rotation = self.inventory.get_world_poses()
        shift = torch.stack(
            [view.get_world_poses()[0][rows] - spawn for view, rows, spawn in self.boxes], dim=1,
        )
        target = stock[self.target_rows] - self.origins - shift[self.ids, self.rack_index]
        displacement = stock[self.vial_rows] - self.spawn - shift[self.ids[:, None], self.vial_racks]
        neighbor = (torch.linalg.vector_norm(displacement, dim=-1) * self.other_vials).amax(1)
        # Every authored vial base is seated below its rim. Use each vial's own
        # rack when checking a wrong pickup so another box settling cannot count.
        cleared = (displacement[:, :, 2] > self.mouth_depth) & self.other_vials
        if sample_contacts:
            positions = self.arm.get_joint_positions()
            for row, contact in enumerate(self.contacts):
                contact._measure(positions[row : row + 1])
                self.pad_load[row] = contact.result[:2]
        return target, neighbor, cleared.any(1), rotation[self.target_rows]

    def _actor_frame(self, ids=None):
        q = self.arm.get_joint_positions(joint_indices=self.axes)
        dq = self.arm.get_joint_velocities(joint_indices=self.axes)
        jaws = self.arm.get_joint_positions(joint_indices=self.jaws[1:])
        flange = flange_fk(self.model, q)
        flange_goal = flange_fk(self.model, self.target_q)
        lag = flange_goal[:, :2, 3] - flange[:, :2, 3]
        width = jaws[:, 0] - jaws[:, 1] + self.model.closed_gap
        return self.sensor.observe(q, dq, self.target_q, lag, width, ids=ids)

    def observe(self, *, ids=None, sample_contacts=True, public=None):
        from m4_ppo import PPOBatch

        obs = self._actor_frame(ids) if public is None else public
        q = self.arm.get_joint_positions(joint_indices=self.axes)
        flange = flange_fk(self.model, q)
        target, neighbor, wrong, rotation = self._measure(sample_contacts)
        last = self.program[self.index.minimum(self.length - 1), self.ids, :6]
        next_xyz = flange_fk(self.model, last)[:, :3, 3]
        critic = torch.cat((
            (target - self.rim) / 0.05,
            (target - flange[:, :3, 3]) / 0.10,
            self.pad_load,
            neighbor[:, None] / 0.01,
            (self.index / self.length)[:, None],
            (next_xyz - flange[:, :3, 3])[:, :2] / 0.01,
        ), dim=1)
        if ids is not None:
            critic = critic[ids]
        return PPOBatch(obs, critic), (target, neighbor, wrong, rotation)

    def measure(self, target, *, sample_hold):
        """Fixed success criterion from the M3 pickup, independent of reward weights."""
        held = (target[:, 2] > self.rim[:, 2]) & (self.pad_load >= MIN_FINGER_NORMAL_N).all(1)
        self.hold_ok &= ~sample_hold | held
        self.max_lift = torch.maximum(self.max_lift, target[:, 2] + self.origins[:, 2] - self.initial_bottom)
        complete = self.index >= self.length
        success = complete & self.hold_ok & held & ~self.wrong_vial
        return success, complete | self.wrong_vial

    def _advance(self, actions, *, observe_public):
        from m4_ppo import PolicyInput

        previous_offset = self.residual.offset.clone()
        active = ~self.finished
        # Freeze the alignment during the registered lift and sustained hold.
        refine = active & (self.index < self.lift_start)
        actions = torch.where(self.sensor.visible[:, None], actions, 0.0)
        self.residual.offset[refine] = 0.5 * (
            self.residual.offset[refine] + actions[refine] * self.residual.scale
        )
        frames = []
        for tick in range(CONTROL_TICKS_PER_ACTION):
            if observe_public and tick in self.capture_lanes:
                lanes = self.capture_lanes[tick]
                frames.append((lanes, self._actor_frame(lanes)))
            running = active & (self.index < self.length)
            nominal = self.program[self.index.minimum(self.length - 1), self.ids]
            target, jaw = self.residual.targets(nominal, before_close=self.index < self.squeeze_start)
            self.target_q[running] = target[running]
            self.target_width[running] = jaw.clamp(self.closed, self.opened)[running]
            self.arm.set_joint_position_targets(self.target_q, joint_indices=self.axes)
            set_width_target(self.arm, self.jaws, self.target_width[:, None], self.model.padded_jaw)
            gravity = self.arm.get_generalized_gravity_forces(joint_indices=self.driven)
            self.arm.set_joint_efforts(gravity.clamp(-self.limit_effort, self.limit_effort), joint_indices=self.driven)
            for _ in range(self.station.hz // self.station.control_hz):
                self.station.world.step(render=False)
            self.index += running
        public = None
        if observe_public and self.capture_lanes:
            if CONTROL_TICKS_PER_ACTION in self.capture_lanes:
                lanes = self.capture_lanes[CONTROL_TICKS_PER_ACTION]
                frames.append((lanes, self._actor_frame(lanes)))
            public = PolicyInput(*(channel.new_empty((self.count, *channel.shape[1:])) for channel in frames[0][1]))
            for lanes, frame in frames:
                for destination, source in zip(public, frame, strict=True):
                    destination.index_copy_(0, lanes, source)
        if observe_public:
            self.batch, (target, neighbor, wrong, rotation) = self.observe(public=public)
        else:
            target, neighbor, wrong, rotation = self._measure(sample_contacts=True)
        self.wrong_vial |= wrong & active
        success, ended = self.measure(target, sample_hold=(self.index > self.hold_start) & active)
        self.completed_rollouts += ended & active
        self.successful_rollouts += success & active
        self.finished |= ended
        above_rim = (target[:, 2] > self.rim[:, 2]) & active
        first_clearance = above_rim & ~self.above_rim_seen
        orientation_dot = (rotation * self.initial_rotation).sum(1).abs().clamp(max=1.0)
        self.first_clearance_rotation_deg[first_clearance] = torch.rad2deg(2 * orientation_dot.acos())[first_clearance]
        self.above_rim_seen |= above_rim
        self.opposed_above_rim_samples += above_rim & (self.pad_load >= MIN_FINGER_NORMAL_N).all(1)
        error = torch.linalg.vector_norm(target[:, :2] - self.rim[:, :2], dim=1)
        progress = ((target[:, 2] + self.origins[:, 2] - self.initial_bottom) / 0.036).clamp(0, 1)
        effort = ((self.residual.offset - previous_offset) / self.residual.scale).square().mean(1)
        reward = (
            self.weights["alignment"] * torch.exp(-error / 0.001) * progress
            + self.weights["lift"] * progress
            - self.weights["smoothness"] * effort
            - self.weights["neighbor_motion"] * neighbor / 0.001
        ) / (self.length / CONTROL_TICKS_PER_ACTION)
        reward = torch.where(self.wrong_vial, -1.0, reward + success.float())
        self.last_measure = {
            "success": success, "wrong_vial": self.wrong_vial.clone(),
            "lift_mm": self.max_lift * 1000, "neighbor_motion_mm": neighbor * 1000,
            "pad_normal_load_N": self.pad_load.clone(),
            "above_rim_seen": self.above_rim_seen.clone(),
            "first_clearance_rotation_deg": self.first_clearance_rotation_deg.clone(),
            "opposed_above_rim_s": self.opposed_above_rim_samples * (CONTROL_TICKS_PER_ACTION / self.station.control_hz),
        }
        return reward, self.finished.clone()

    def step(self, actions):
        from m4_ppo import Transition

        reward, finished = self._advance(actions, observe_public=True)
        return Transition(self.batch, reward, finished, torch.zeros_like(finished))

    def scripted_step(self):
        """Keep live contact checks after a switch choice without further policy frames."""
        _, finished = self._advance(torch.zeros_like(self.residual.offset), observe_public=False)
        return finished
