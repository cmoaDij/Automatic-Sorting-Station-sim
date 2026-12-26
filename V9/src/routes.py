"""Independent V9 cross-rack simulation in the public station. No I/O to devices."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter

from pickup import ADDRESSES, ENTRY, SPEC, FullRacks, Pick, Stop, mj, np

# isort: split
# pickup registers the public station packages before importing their modules.
from m2_retention import MIN_FINGER_NORMAL_N
from vial_task.environment import CONTROL_HZ
from vial_task.transfer import LOADED

from cell import station
from common import ROOT, sha

EVENTS = station.REG["events"]
RISE = EVENTS["after_lift"]["flange_m"][2] - EVENTS["after_close"]["flange_m"][2]
PHASES = ("grasp", "lift", "transport", "insert", "retain", "press", "order")
MODES = ("regular", "zero", "staged")


class OrderCell(FullRacks):
    """Start with exactly one vacant destination and 199 unconstrained tubes."""

    count = 199

    def __init__(self):
        super().__init__()
        names = self.contacts.names
        self.toes = np.array(["_Toe_" in s and s.endswith("_0") for s in names])
        self.lip = np.char.startswith(names, "profile_Lip_")
        assert self.toes.sum() == 4 and self.lip.sum() == 36
        assert self.model.actuator_forcelimited[6:8].all()
        np.testing.assert_array_equal(
            self.model.actuator_forcerange[6:8], [[-6.0, 6.0]] * 2
        )

    def initial_state(self, src, dst):
        self.impact_left = 0
        return super().initial_state(src, dst)

    def command(self, q, width, monitor=None, frames=None):
        # Only the contact integration changes during the impact window.
        # Keep the same drive interpolation and call every check at every substep.
        phase = getattr(getattr(monitor, "__self__", None), "phase", None)
        if phase not in ("opening", "released"):
            return super().command(q, width, monitor, frames)
        m, d = self.model, self.data
        dt = 1.0 / self.hz
        steps = self.hz // CONTROL_HZ
        start = d.ctrl[:8].copy()
        delta = np.array([*q, width / 2, -width / 2]) - start
        floor = m.geom("Box_" + self.dst[0] + "_SlotFloor").id
        original = m.geom_solref[floor, 0]
        vz = m.jnt_dofadr[m.joint("free_0").id] + 2
        try:
            for i in range(steps):
                p, axis = self.relative(self.dst)
                gap = (
                    p[2] + self.depth[self.dst[0]] - 0.00463 * np.linalg.norm(axis[:2])
                )
                speed = d.qvel[vz]
                near = gap < 0.00025 + abs(speed) * dt
                refine = near and (speed < -0.003 or self.impact_left > 0)
                n = 1
                if refine:
                    if speed < -0.003:
                        self.impact_left = max(1, round(self.hz * 0.0025))
                    self.impact_left -= 1
                    n = int(np.ceil(23040 / self.hz))
                m.opt.timestep = dt / n
                m.geom_solref[floor, 0] = 160e-6 if refine else original
                for j in range(n):
                    d.ctrl[:8] = start + delta * ((i + (j + 1) / n) / steps)
                    if frames is not None and i == steps - 1 and j == n - 1:
                        frames.append(d.qpos.copy())
                    mj.mj_step(m, d)
                    if j == n - 1:
                        self.ticks += 1
                    self.contacts.read(d)
                    monitor()
        finally:
            m.geom_solref[floor, 0] = original
            m.opt.timestep = dt


class Order(Pick):
    def __init__(self, env, mode):
        super().__init__(env)
        self.mode = mode
        self.target_mm = SPEC["close_mm"] if mode == "regular" else 0.0
        self.flags = dict.fromkeys(PHASES, 0)
        self.toes = set()
        self.load = self.peak = 0.0
        self.force = np.empty(6)
        self.xy_mm = self.centre_mm = None

    def wait(self, phase, commands):
        # The staged comparison changes only the existing stationary hold.
        if self.mode == "staged" and phase == "hold":
            assert commands == 60
            self.grip(phase, SPEC["close_mm"] * 0.001, commands)
        else:
            super().wait(phase, commands)
        if phase == "close":
            self.flags["grasp"] = int(min(self.s.contacts.loads) >= MIN_FINGER_NORMAL_N)

    def monitor(self):
        s, phase = self.s, self.phase
        self.checks.inventory()
        if not np.isfinite(s.data.qpos[: s.zero + 7]).all():
            raise Stop("nonfinite_state")
        if phase in LOADED:
            self.checks.retained(phase)
        if not s.contacts.finger_touch:
            self.load = 0.0
            return
        if phase in (
            "withdraw",
            "reclose",
            "offset",
            "press_approach",
            "dwell",
            "retreat",
        ):
            raise Stop("finger_still_touching")
        at_lip = phase in ("press_down", "press_up")
        if s.rigid[s.data.contact.geom].any():
            if not at_lip:
                raise Stop("rigid_finger_contact")
            self.measure_lip()
        elif at_lip:
            raise Stop("pad_press")

    def measure_lip(self):
        s, d = self.s, self.s.data
        fingers = s.contacts.fingers
        self.load = 0.0
        for k, (a, b) in enumerate(d.contact.geom):
            if not (fingers[a] or fingers[b]):
                continue
            if fingers[b]:
                a, b = b, a
            mj.mj_contactForce(s.model, d, k, self.force)
            if self.force[0] <= 1.0e-6:
                continue
            c = d.contact[k]
            x = (c.pos - d.xpos[s.target]) @ d.xmat[s.target].reshape(3, 3) * 1000
            if not s.toes[a] or not s.lip[b] or abs(c.frame[2]) < 0.95 or x[2] < 43.54:
                raise Stop("off_lip")
            self.toes.add(int(a))
            self.load += self.force[0] * abs(c.frame[2])
        self.peak = max(self.peak, self.load)
        if self.load > 1.0:
            raise Stop("press_overforce")

    def waypoint(self, height_mm, dx=0.0):
        p = self.s.pose(self.s.dst)
        p[:3, 3] += np.array([dx, 0.0, height_mm]) * 0.001
        return p

    def approach_at(self, phase, goal, speed):
        q = self.s.data.ctrl[:6].copy()
        self.follow(phase, self.s.ik.cartesian(q, goal, feed=speed * 0.001))

    def vertical(self, phase, dz, speed):
        self.follow(
            phase, self.motion.move(np.array([0.0, 0.0, dz]) * 0.001, speed * 0.001)
        )

    def pickup(self):
        super().pickup()
        self.flags["lift"] = 1

    def carry(self):
        s = self.s
        self.vertical("rise", RISE * 1000 - 36.0, 60)
        self.approach_at("travel", self.waypoint(RISE * 1000), 150)
        self.wait("brake", 24)
        p, _ = s.relative(s.dst)
        self.xy_mm = float(np.linalg.norm(p[:2]) * 1.0e3)
        self.centre_mm = float((s.data.actuator_length[6:8] * 1.0e3).mean())
        if max(abs(p[:2])) >= s.half or p[2] <= 0.0 or s.contacts.floor:
            raise Stop("not_above_destination")
        self.flags["transport"] = 1

    def seat(self):
        depth = self.checks.depth * 1.0e3
        self.approach_at("entry", self.waypoint(depth + 2.0), 50)
        self.wait("align", 20)
        self.vertical("insert", -depth + 0.8 - 2.0, 28)
        self.wait("fine", 18)
        status = self.checks.target()
        if (
            status["tube_base_in_slot_mm"][2] >= 0.0
            or status["immersed_wall_clearance_mm"] < 0.0
        ):
            raise Stop("bad_partial_entry")
        if status["floor_normal_N"] > 0.0 or status["gap_um"] * 0.001 <= 0.0475:
            raise Stop("already_bottomed")
        self.flags["insert"] = 1

    def release(self):
        s = self.s
        self.grip("opening", ENTRY, 60)
        self.wait("released", 20)
        s.solve_awake()
        p, axis = s.relative(s.dst)
        if s.contacts.finger_touch:
            raise Stop("release_attached")
        if p[2] >= 0.0 or max(abs(p[:2])) >= s.half or axis[2] <= 0.0:
            raise Stop("not_retained")
        self.flags["retain"] = 1

    def press(self):
        s = self.s
        self.vertical("withdraw", 24.0, 75)
        self.wait("withdraw", 15)
        self.grip("reclose", 0.0, 36)
        self.wait("reclose", 10)
        dx = 2.9 if s.dst[2:] == "1" else -2.9

        def offset(clear):
            return self.waypoint(9.15 + (clear + SPEC["extension_mm"]), dx)

        self.approach_at("offset", offset(5.0), 50)
        self.approach_at("press_approach", offset(0.43), 12)
        self.wait("press_approach", 12)
        q = s.data.ctrl[:6].copy()
        goal = s.ik.solve(offset(-0.43), q)
        for i in range(1, 249):
            self.drive("press_down", [(q + (goal - q) * i / 248, 0.0)])
            if self.load >= 0.075:
                break
        start = s.data.ctrl[:6].copy()
        self.drive(
            "press_up", [(start + (q - start) * t, 0.0) for t in np.arange(1, 27) / 26]
        )
        if self.peak < 0.075:
            raise Stop("no_lip_press")
        if len(self.toes) < 2:
            raise Stop("one_toe_press")
        self.flags["press"] = 1
        self.vertical("retreat", 18.0, 50)
        self.wait("retreat", 20)

    def place(self):
        self.press()
        s = self.s
        for _ in range(20):
            self.wait("dwell", 4)
            s.solve_awake()
            self.checks.terminal.append(self.checks.released())
        terminal = self.checks.terminal_result()
        if not terminal["passed"]:
            raise Stop("unstable_placement")
        assert terminal["samples"] == 20
        self.result["final_supported"] = s.verify_inventory([s.dst, *s.order[1:]])
        if (
            abs((s.stock_positions(s.src[0]) - s.local[s.src])[:, :2]).max(axis=1)
            < s.half
        ).any():
            raise Stop("source_occupied")
        self.flags["order"] = 1


def initialize():
    global env
    env = OrderCell()


def simulate(job):
    mode, a, b = job
    task = Order(env, mode)
    r = task.run(a, b)
    assert len(env.order) == 199 and env.order[0] == a and b not in env.order
    assert r["success"] == bool(task.flags["order"])
    if r["success"]:
        assert (
            all(task.flags.values())
            and r["initial_supported"] == r["final_supported"] == 199
        )
        assert (
            min(r["min_pad_n"]) >= MIN_FINGER_NORMAL_N and r["max_grip_drift_mm"] <= 0.4
        )
    return dict(
        mode=mode,
        source=a,
        destination=b,
        **task.flags,
        failure=r.get("failure", "").split(":")[0],
        warnings=int(sum(r["warnings"])),
        phase=r["phase"],
        steps=r["steps"],
        centre_mm=task.centre_mm,
        above_xy_mm=task.xy_mm,
        peak_press_N=float(task.peak),
        max_grip_drift_mm=r.get("max_grip_drift_mm"),
    )


def pairs(full):
    for j in range(100 if full else 1):
        for i, a in enumerate(ADDRESSES[:100]):
            b = ADDRESSES[100 + (37 * i + 17 + j) % 100]
            yield a, b
            yield b, a


def verify(mode, rows, full):
    if mode == "regular":
        names = ("orders", "returns")
    elif full:
        names = ("staged_matrix",)
    else:
        names = (mode + "_transfer",)
    targets = {}
    for name in names:
        with (ROOT / "results" / (name + ".csv")).open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                targets[row["source"], row["destination"]] = row
    assert len(targets) == (20000 if full or mode == "regular" else 200)
    assert {(r["source"], r["destination"]) for r in rows} == set(pairs(full))
    for r in rows:
        expected = targets[r["source"], r["destination"]]
        for field in (*PHASES, "warnings", "failure"):
            assert str(r[field]) == expected[field], (field, r, expected)
    print(mode, len(rows), "orders match, including all stops and warnings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", nargs="?", default="AA1", choices=ADDRESSES, metavar="SRC"
    )
    parser.add_argument(
        "destination", nargs="?", default="BB8", choices=ADDRESSES, metavar="DST"
    )
    parser.add_argument("--mode", choices=MODES, default="regular")
    length = parser.add_mutually_exclusive_group()
    length.add_argument(
        "--sample", action="store_true", help="200 routes in both directions"
    )
    length.add_argument(
        "--matrix", action="store_true", help="20,000 regular or staged routes"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--verify", action="store_true", help="Audit existing results without replay"
    )
    args = parser.parse_args()
    if args.source[0] == args.destination[0]:
        parser.error("Choose opposite racks.")
    if not (args.sample or args.matrix):
        if args.verify:
            parser.error("Use --sample or --matrix with --verify.")
        initialize()
        print(
            json.dumps(simulate((args.mode, args.source, args.destination)), indent=2)
        )
        return
    if args.matrix and args.mode == "zero":
        parser.error("The sustained-zero comparison covers 200 orders. Use --sample.")

    folder = ROOT / "work/routes" / args.mode
    jobs = [(args.mode, a, b) for a, b in pairs(args.matrix)]
    assert len(set(jobs)) == len(jobs) == (20000 if args.matrix else 200)
    files = (
        "src/routes.py",
        "src/pickup.py",
        "src/cell.py",
        "src/contact.py",
        "check/compiled/model.npz",
        "check/compiled/model.json",
    )
    meta = {
        "mode": args.mode,
        "mujoco": mj.__version__,
        "files": {n: sha(ROOT / n) for n in files},
    }
    header = folder / "run.json"
    if not args.verify and not header.exists():
        folder.mkdir(parents=True, exist_ok=True)
        header.write_text(json.dumps(meta, indent=2), encoding="utf8")
    assert json.loads(header.read_bytes()) == meta

    paths = {job: folder / f"{job[1]}_{job[2]}.json" for job in jobs}
    todo = [job for job, path in paths.items() if not path.exists()]
    if todo and not args.verify:
        tic = perf_counter()
        with ProcessPoolExecutor(
            args.workers, initializer=initialize, mp_context=get_context("spawn")
        ) as pool:
            for i, r in enumerate(pool.map(simulate, todo)):
                path = paths[todo[i]]
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, allow_nan=False), encoding="utf8")
                tmp.replace(path)
                if i % 10 == 9:
                    print(
                        i + 1,
                        "/",
                        len(todo),
                        round(perf_counter() - tic, 1),
                        "s",
                        flush=True,
                    )
    rows = []
    for job, path in paths.items():
        r = json.loads(path.read_bytes())
        assert (r["mode"], r["source"], r["destination"]) == job
        rows.append(r)
    print(args.mode, Counter(r["failure"] or "pass" for r in rows))
    if args.verify:
        verify(args.mode, rows, args.matrix)


if __name__ == "__main__":
    main()
