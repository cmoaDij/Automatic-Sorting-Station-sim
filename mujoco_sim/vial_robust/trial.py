"""Controlled M2 perturbations. All pose writes are confined to reset."""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from m2_jaw import travel_samples
from mj_station.run import save
from vial_task.environment import VialEnv, order, CONTROL_HZ, OBS_HZ, RATES
from vial_task.model import inputs
from vial_task.motion import Motion
from vial_task.slim import SlimRoutes
from vial_task.transfer import Transfer, STAGES


def xy(values):
    return np.array([*values, 0.]) / 1000


def inward(slot):
    """Directions away from exposed walls in the registered world frame."""
    return np.array([{1: 1, 10: -1}.get(int(slot[2:]), 0),
                     {"A": -1, "K": 1}.get(slot[1], 0), 0.])


def fit_grid(nominal, observed, query):
    """Fit planar rotation and translation to paired XY centers, in metres."""
    u, v = nominal.mean(axis=0), observed.mean(axis=0)
    a, b = nominal - u, observed - v
    angle = np.arctan2(a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0], (a*b).sum())
    c, s = np.cos(angle), np.sin(angle)
    predicted = v + np.array([[c, -s], [s, c]]) @ (query - u)
    return predicted, np.rad2deg(angle)


class Approach(SlimRoutes):
    def pose(self, slot, yaw):
        target = super().pose(slot, yaw)
        if slot == self.source:
            target[:3, 3] += self.offset
        return target


class World(VialEnv):
    def __init__(self, args):
        super().__init__(hz=args.hz, tips=args.tips)
        self.cfg = args
        self.slim = Approach(self.model, self.info, self.orders, self.contacts.names)
        self.slim.source = args.source
        self.slim.offset = xy(args.pick_mm) + inward(args.source) * args.inset_mm / 1000
        self.rack_shift = {}
        self.registration = None
        self.estimate_xy = np.zeros(3)
        if args.rack:
            slots = {k: np.array(v) for k, v in self.info["slots"].items() if k[0] == args.rack}
            self.pivot = np.mean(list(slots.values()), axis=0)
            self.spin = Rotation.from_euler("z", args.rack_pose[2], degrees=True)
            self.shift = xy(args.rack_pose[:2])
            self.rack_shift = {k: self.move_rack(p) - p for k, p in slots.items()}
            query = args.source if args.source in slots else args.destination
            if args.fit_mm is not None:
                # Synthesize center detections before reset from the same physical
                # stock layout. No target center or empty cell enters the fit.
                ids = sorted(set(slots) - {query})
                prior = np.array([slots[k][:2] for k in ids])
                observed = np.array([self.move_rack(slots[k])[:2] for k in ids])
                noise = np.random.default_rng(args.seed).normal(0., args.fit_mm/1000, observed.shape)
                predicted, yaw = fit_grid(prior, observed + noise, slots[query][:2])
                self.estimate_xy[:2] = predicted - slots[query][:2]
                self.registration = dict(slot=query, count=len(ids), fitted_yaw_deg=yaw,
                                         estimated_delta_mm=self.estimate_xy*1000,
                                         error_mm=(self.estimate_xy-self.rack_shift[query])*1000)
            elif args.register:
                self.estimate_xy = self.rack_shift[query]
            if query == args.source:
                self.slim.offset += self.estimate_xy

    def move_rack(self, point):
        return self.pivot + self.shift + self.spin.apply(point - self.pivot)

    def initial_state(self, src, dst):
        stock, qpos = super().initial_state(src, dst)
        tubes = qpos[self.zero:].reshape(-1, 7)
        if self.cfg.rack:
            # Rotate the free rack around the lattice center. Its lid is a child.
            adr = self.model.joint("Box_" + self.cfg.rack + "_free").qposadr[0]
            for body in [qpos[adr:adr+7], *(tubes[i] for i, k in enumerate(stock) if k in self.rack_shift)]:
                body[:3] = self.move_rack(body[:3])
                rot = self.spin * Rotation.from_quat(body[3:], scalar_first=True)
                body[3:] = rot.as_quat(scalar_first=True)
        if self.cfg.tilt_deg:
            # Tilt about world Y, then put the lowest compiled foot vertex at
            # the usual reset gap. The vial remains free to right itself.
            m = self.model
            foot = m.geom("tube0_Foot")
            mesh = m.mesh(foot.dataid[0])
            i = mesh.vertadr[0]
            vertices = m.mesh_vert[i:i+mesh.vertnum[0]]
            points = Rotation.from_quat(foot.quat, scalar_first=True).apply(vertices) + foot.pos
            tilt = Rotation.from_euler("y", self.cfg.tilt_deg, degrees=True)
            rot = tilt * Rotation.from_quat(tubes[0, 3:], scalar_first=True)
            tubes[0, 2] += points[:, 2].min() - rot.apply(points)[:, 2].min()
            tubes[0, 3:] = rot.as_quat(scalar_first=True)
        return stock, qpos


class Aim(Motion):
    """Bias only the controller's estimate. The original judge sees the live rack."""
    def __init__(self, s):
        self.world = s
        self.bias = xy(s.cfg.place_mm)
        self.tilt = Rotation.from_euler("y", s.cfg.axis_deg, degrees=True).as_matrix()
        # Motion.align reads this view. Carry and every subsequent realignment
        # must share the same estimate, including when registration is absent.
        super().__init__(SimpleNamespace(model=s.model, info=s.info, data=s.data,
                                         target=s.target, dst=s.cfg.destination, mouth=self.estimate))

    def estimate(self, slot):
        s = self.world
        center, frame = s.mouth(slot)
        if slot in s.rack_shift and not s.cfg.register:
            center = np.array(s.info["slots"][slot]) + s.estimate_xy
        return center + self.bias, self.tilt @ frame

    def traverse(self, delta, feed, turn_deg):
        s = self.world
        center, _ = s.mouth(s.dst)
        adjusted = delta + (self.estimate(s.dst)[0] - center)
        return super().traverse(adjusted, feed, turn_deg)


def contact_row(s, k, phase):
    d = s.data
    c = d.contact[k]
    force = np.zeros(6)
    if c.efc_address >= 0:
        mj.mj_contactForce(s.model, d, k, force)
    return dict(step=s.ticks, phase=phase, names=s.contacts.names[c.geom].tolist(),
                distance_um=1e6*c.dist, normal_n=force[0], position_m=c.pos.copy())


class Trial(Transfer):
    def __init__(self, s):
        super().__init__(s)
        self.motion = Aim(s)
        self.pre_step = None
        self.current = None
        self.hits = {}
        self.clearance = {}
        names = s.contacts.names
        self.dividers = np.char.find(names, "_Dividers_") >= 0
        self.walls = np.char.startswith(names, "Box_") & (np.char.find(names, "_HandlingCollisions_") >= 0)
        self.ribs = np.flatnonzero(np.char.find(names, "_Slim_rib_") >= 0)
        self.neighbors = s.model.geom_bodyid > s.target
        self.wall_ids = {}
        for slot in (s.cfg.source, s.cfg.destination):
            labels = [{1: "XLow", 10: "XHigh"}.get(int(slot[2:])), {"A": "YHigh", "K": "YLow"}.get(slot[1])]
            self.wall_ids[slot] = [s.model.geom(f"Box_{slot[0]}_HandlingCollisions_{n}").id
                                   for n in labels if n]
        self.reader = s.contacts.read
        s.contacts.read = self.inspect

    def follow(self, phase, path):
        if phase == "insert" and self.s.cfg.insert_samples:
            # Preserve the same joint waypoints and cubic schedule. Only the
            # number of 120 Hz commands per path segment changes.
            width = 2*self.s.data.ctrl[6]
            q = travel_samples(np.asarray(path), self.s.cfg.insert_samples, True)
            self.drive(phase, ((point, width) for point in q))
        else:
            super().follow(phase, path)

    def grip(self, phase, end, commands):
        if phase == "opening" and self.s.cfg.release_mm is not None:
            end = self.s.cfg.release_mm / 1000
        super().grip(phase, end, commands)

    def inspect(self, data):
        s = self.s
        c = s.contacts
        if self.record:
            # The last integrated position is the pose of this contact solve.
            self.pre_step = self.current if self.current is not None else data.qpos.copy()
            self.current = data.qpos.copy()
        # Log contacts before the baseline's first-stop reader raises.
        a, b = data.contact.geom.T
        involved = c.payload[a] | c.payload[b] | c.robot[a] | c.robot[b]
        for k in np.flatnonzero(involved):
            i, j = a[k], b[k]
            if c.payload[j] or (not c.payload[i] and c.robot[j]):
                i, j = j, i
            if c.payload[i] and (c.pad[j] or (j in c.floors and data.contact.dist[k] >= 0)):
                continue
            kind = ("floor_overlap" if j in c.floors else "divider" if self.dividers[j] else "wall" if self.walls[j] else
                    "neighbor" if self.neighbors[j] else "rigid_finger" if c.fingers[j] else "other")
            key = ("tube_" if c.payload[i] else "robot_") + kind
            row = contact_row(s, k, self.phase)
            hit = self.hits.setdefault(key, dict(first=row, peak=row, deepest=row, ticks=0, last_step=-1))
            if row["normal_n"] > hit["peak"]["normal_n"]:
                hit["peak"] = row
            if row["distance_um"] < hit["deepest"]["distance_um"]:
                hit["deepest"] = row
            hit["ticks"] += int(hit["last_step"] != s.ticks)
            hit["last_step"] = s.ticks
        self.reader(data)
        if self.phase in ("descent", "pause", "clamp", "close", "lift"):
            slot = s.src
        elif self.phase in ("insert", "fine", "seat", "support", "opening", "withdraw"):
            slot = s.dst
        else:
            return
        for j in self.wall_ids[slot]:
            for i in self.ribs:
                gap = mj.mj_geomDistance(s.model, data, i, j, .1, None) * 1000
                if slot not in self.clearance or gap < self.clearance[slot]["mm"]:
                    self.clearance[slot] = dict(mm=gap, step=s.ticks, phase=self.phase,
                                                pair=c.names[[i, j]].tolist())

    def sample(self):
        row = super().sample()
        row["width_mm"] = 1000*(self.s.data.qpos[6]-self.s.data.qpos[7])
        row["tilt_deg"] = np.rad2deg(np.arctan2(np.linalg.norm(row["axis"][:2]), row["axis"][2]))
        return row

    def pickup(self):
        self.result["at_reset"] = self.sample()
        self.result["mouths_m"] = {k: self.s.mouth(k)[0] for k in (self.s.src, self.s.dst)}
        super().pickup()


def execute(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    s = World(args)
    job = Trial(s)
    r = job.run(args.source, args.destination, until=args.until, record=args.record)
    r.update(settings={k: v for k, v in vars(args).items() if k != "output"},
             inputs=inputs(s.tips), probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
             model_key=s.model_key, simulator=mj.__version__, stock=s.stock, tips=s.tips,
             physics_hz=s.hz, control_hz=CONTROL_HZ, observation_hz=OBS_HZ,
             floor_contact=s.floor_contact, pick_command_delta_mm=s.slim.offset*1000,
             contacts=job.hits, rib_wall_clearance=job.clearance, grid_fit=s.registration,
             stop_in_destination=job.checks.target() if job.checks else None)
    save(out/"report.json", r)
    save(out/"trace.json", job.trace)
    if args.record:
        np.savez_compressed(out/"states.npz", qpos=job.frames, actions=job.actions, last=job.pre_step)
    print(out.name, r["steps"], r["phase"], r.get("failure", "pass"), flush=True)
    return r["success"]


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", default="AF5")
    p.add_argument("--destination", default="BF6")
    p.add_argument("--hz", type=int, choices=RATES, default=720)
    p.add_argument("--until", choices=STAGES, default="place")
    p.add_argument("--record", action="store_true")
    for arg in ("pick", "place"):
        p.add_argument(f"--{arg}-mm", type=float, nargs=2, default=[0., 0.], metavar=("X", "Y"))
    p.add_argument("--tilt-deg", type=float, default=0., help="Initial free-vial tilt around world Y")
    p.add_argument("--axis-deg", type=float, default=0., help="Insertion axis bias around world Y")
    p.add_argument("--inset-mm", type=float, default=0., help="Pick inward on each exposed side")
    p.add_argument("--insert-samples", type=int, choices=range(4, 13),
                   help="Commands per insertion segment (original 4)")
    p.add_argument("--release-mm", type=float, help="Full opening for release only")
    p.add_argument("--rack", choices=["A", "B"])
    p.add_argument("--rack-pose", type=float, nargs=3, metavar=("X_MM", "Y_MM", "YAW_DEG"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--register", action="store_true", help="Use the known rack displacement as an oracle control")
    group.add_argument("--fit-mm", type=float, help="Fit occupied-cap XY, given simulated coordinate noise sigma in mm")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.source, a.destination = order(a.source, a.destination)
    if a.source[0] == a.destination[0]:
        p.error("Choose a cross-rack order")
    if a.release_mm is not None and not 7.0 < a.release_mm <= 8.4:
        p.error("Use a release command above closure and at most the nominal entry width")
    if bool(a.rack) != bool(a.rack_pose) or ((a.register or a.fit_mm is not None) and not a.rack):
        p.error("Use --rack and --rack-pose together, optionally with --register or --fit-mm")
    return a


if __name__ == "__main__":
    raise SystemExit(0 if execute(parse()) else 1)
