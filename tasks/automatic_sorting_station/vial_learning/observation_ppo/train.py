"""Fresh native sampling, PPO, matched development and a single frozen test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

STATION = Path(__file__).resolve().parents[2]
ROOT = STATION.parents[1]
sys.path.insert(0, str(STATION))
from vial_learning.goal_pick_policy import load_policy
from vial_learning.observation_ppo.policy import read_policy


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    return dict(path=str(Path(path).resolve()), sha256=digest(path))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sources():
    return {str(f.relative_to(STATION)): digest(f) for f in sorted(STATION.rglob("*.py"))}


def schedule(contract, split, round_number, size, seed):
    cases = []
    for skill, slots in (("pick", contract["source_slots"]), ("place", contract["destination_slots"])):
        rng = np.random.default_rng(seed + (0 if skill == "pick" else 4000))
        pool = list(slots)
        rng.shuffle(pool)
        count = 2 * len(pool) if split == "sealed" else (size or len(pool))
        alternatives = list(contract["destination_slots"] if skill == "pick" else contract["source_slots"])
        rng.shuffle(alternatives)
        for i in range(count):
            slot = pool[i % len(pool)]
            other = alternatives[i % len(alternatives)]
            source, dest = (slot, other) if skill == "pick" else (other, slot)
            cases.append(dict(skill=skill, source=source, destination=dest,
                              seed=seed + (0 if skill == "pick" else 4000) + i))
    np.random.default_rng(seed + 9000).shuffle(cases)
    reset_sources = contract.get("held_start_sources")
    if reset_sources is not None:
        if not reset_sources or len(set(reset_sources)) != len(reset_sources) or not set(reset_sources) <= set(contract["source_slots"]):
            raise ValueError("The held-start contract must name distinct occupied physical pickup sources.")
        order = np.random.default_rng(seed + 13000).permutation(reset_sources).tolist()
        for i, case in enumerate(c for c in cases if c["skill"] == "place"):
            case["source"] = order[i % len(order)]
    return cases


def summarize(group, manifest):
    results = {}
    for skill in ("pick", "place"):
        rows = []
        for case in manifest["cases"]:
            if case["skill"] != skill:
                continue
            directory = group / f"{skill}_{case['seed']}"
            report = read(directory / "report.json")
            rec = report.get(skill, {})
            rows.append({**case, "success": bool(report["task_success"]),
                "reached_observation_with_grip": bool(report.get("pick", {}).get("success")),
                "actions": len(rec.get("decisions", [])), "lk": rec.get("lk_frames", 0),
                "why": report.get("error") or (None if report["task_success"] else rec.get("outcome")),
                "receipt": digest(directory / "report.json")})
        results[skill] = dict(success=sum(row["success"] for row in rows), scheduled=len(rows),
                              actions=sum(row["actions"] for row in rows), cases=rows)
    return results


def weights(run, n, contract):
    result = {skill: pin(run / "weights" / f"{skill}_{n:03d}.pt") for skill in ("pick","place")}
    result["grasp"] = pin(run / "weights" / f"grasp_{n:03d}.pt") if n else pin(contract["parent_checkpoint"])
    return result


def collect(args):
    run, group = args.run, args.run / args.group
    contract = read(run / "contract.json")
    if digest(contract["scene"]) != contract["scene_sha256"] or digest(contract["evidence"]) != contract["evidence_sha256"]:
        raise ValueError("Station scene or rack evidence differs from the contract.")
    frozen = run / "frozen.json"
    pose_file = args.observation or run / "observation_pose.json"
    if args.split == "sealed":
        frozen = read(frozen)
        if (args.group != "sealed" or args.observation or set(args.skills) != {"pick","place"}
                or digest(run / "contract.json") != frozen["contract"] or sources() != frozen["code"]):
            raise ValueError("The sealed group requires the frozen contract and software.")
        if digest(run / "observation_pose.json") != frozen["observation_sha256"]:
            raise ValueError("The frozen observation pose changed.")
        checkpoints, seed = frozen["checkpoints"], frozen["evaluation_seed"]
    else:
        if frozen.exists():
            raise ValueError("Use a derivative run for further development.")
        if args.group == "sealed":
            raise ValueError("Reserved final evaluation group.")
        checkpoints = weights(run, args.round, contract)
        seed = (91000000 + args.round * 10000 + args.cohort * 1000000 if args.split == "train"
                else 111000000 + args.cohort * 10000)
    if any(digest(item["path"]) != item["sha256"] for item in checkpoints.values()):
        raise ValueError("A pinned policy changed.")
    cases = [c for c in schedule(contract, args.split, args.round, args.size, seed) if c["skill"] in args.skills]
    if args.addresses:
        if args.split != "dev":
            raise ValueError("Address-specific regression panels are for open development only.")
        allowed = set(args.addresses)
        cases = [c for c in cases if c["source" if c["skill"] == "pick" else "destination"] in allowed]
        if {c["source" if c["skill"] == "pick" else "destination"] for c in cases} != allowed:
            raise ValueError("A requested address is absent from this open schedule.")
    if args.held_sources:
        if args.split == "sealed" or not set(args.held_sources) <= set(contract["source_slots"]):
            raise ValueError("A held-start experiment requires occupied sources and an open split.")
        held = [c for c in cases if c["skill"] == "place"]
        for i, case in enumerate(held):
            case["source"] = args.held_sources[i % len(args.held_sources)]
    mode = "sample" if args.split == "train" else "eval"
    group.mkdir(exist_ok=True)
    manifest_path = group / "manifest.json"
    manifest = dict(mode=mode, split=args.split, round=args.round, scene=contract["scene"],
                    contract_sha256=digest(run / "contract.json"), observation=read(pose_file),
                    checkpoints=checkpoints, cases=cases, code=sources())
    if args.held_sources:
        manifest["held_sources"] = args.held_sources
    snap = group / "source"
    if not manifest_path.exists():
        write(manifest_path, manifest)
    else:
        pinned = read(manifest_path)
        # Earlier open manifests pin the actual held-source list in their cases.
        fields = set(manifest) - {"code"}
        if "held_sources" not in pinned:
            fields.discard("held_sources")
        if not all(pinned.get(k) == manifest[k] for k in fields):
            raise ValueError("The existing group pins a different schedule or policy.")
        manifest = pinned
    replica = snap / "tasks" / STATION.name
    if not replica.exists():
        shutil.copytree(STATION, replica, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        for name in ("real2sim", "outputs"):
            (snap / name).symlink_to(ROOT / name, target_is_directory=True)
    if any(digest(replica / name) != checksum for name, checksum in manifest["code"].items()):
        raise ValueError("The frozen rollout source differs from its manifest.")
    entry = replica / "vial_learning/observation_ppo/native.py"
    workers = [(gpu, lane) for lane in range(args.first_lane, args.first_lane + args.lanes) for gpu in args.gpus]
    def worker(index):
        gpu, lane = workers[index]
        uuid = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID", VIAL_SINGLE_CUDA="1",
                   OMNI_KIT_ACCEPT_EULA="YES", PXR_WORK_THREAD_LIMIT="4", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                   PYTHONPATH=str(ROOT / "outputs/automatic_sorting_station/bench_v2_development/deps"))
        assigned = cases[index::len(workers)]
        lock_path = Path(tempfile.gettempdir()) / f"v4-native-rtx-{os.getuid()}-{gpu}.lock"
        with lock_path.open("a") as shared, lock_path.with_suffix(f".lane{lane}.lock").open("a") as slot:
            fcntl.flock(shared, fcntl.LOCK_SH)
            fcntl.flock(slot, fcntl.LOCK_EX)
            for j in range(0, len(assigned), args.batch):
                jobs = assigned[j:j+args.batch]
                return_code = None
                for attempt in range(2):
                    missing = [c for c in jobs if not (group / f"{c['skill']}_{c['seed']}").exists()]
                    if not missing:
                        break
                    stem = f"worker_{gpu}_{lane}_{missing[0]['seed']}_{secrets.token_hex(3)}"
                    path = group / (stem + ".json")
                    write(path, missing)
                    with (group / (stem + ".log")).open("x") as log:
                        result = subprocess.run([sys.executable, "-u", str(entry), "--gpu", str(gpu), "--manifest",
                                                 str(manifest_path), "--jobs", str(path)], cwd=ROOT, env=env,
                                                stdout=log, stderr=log)
                        return_code = result.returncode
                for c in jobs:
                    trial_dir = group / f"{c['skill']}_{c['seed']}"
                    report_file = trial_dir / "report.json"
                    if not report_file.exists():
                        # A partial physical attempt remains in its denominator.
                        # Persist the failure, its trace and its original seed.
                        trial_dir.mkdir(exist_ok=True)
                        write(report_file, {**c, "mode":manifest["mode"], "task_success":False,
                              "backend":"Isaac Sim native worker", "infrastructure_interrupted":True,
                              "worker_returncode":return_code, "error":"The native worker ended without a terminal receipt."})
                    record = read(report_file)
                    print(c["skill"], c["seed"], record["task_success"], record.get("error", ""), flush=True)
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        list(pool.map(worker, range(len(workers))))
    result = summarize(group, manifest)
    if not (group / "summary.json").exists():
        write(group / "summary.json", result)
    elif read(group / "summary.json") != result:
        raise ValueError("Existing result differs from the native receipts.")
    print({k: (v["success"],v["scheduled"]) for k,v in result.items()}, flush=True)


def train_part(group, manifest, skill, device):
    local = skill == "grasp"
    paths = []
    for case in manifest["cases"]:
        if case["skill"] != ("pick" if local else skill):
            continue
        directory = group / f"{case['skill']}_{case['seed']}"
        path = directory / ("pick/grasp/rollout.npz" if local else f"{skill}/waypoints.npz")
        if not path.exists():
            continue
        with np.load(path) as archive:
            row = dict(archive)
        if not row["terminal"][-1] or row["terminal"][:-1].any():
            raise ValueError(f"Incomplete trajectory: {path}")
        reward, val = row["reward"].copy(), row["value"]
        completed = read(directory / "report.json")["task_success"]
        if local:
            reward[-1] += 1. if completed else -1.
        else:
            # The native trajectory audit runs after the actor records its
            # terminal action. A seated tube with a moving wrist is a failure.
            reward[-1] = -.03 + (1. if completed else -1.)
        advantages = np.zeros_like(reward)
        tail = 0.
        for t in reversed(range(len(reward))):
            nxt = val[t+1] if t+1 < len(val) else 0.
            tail = reward[t] + .98*nxt - val[t] + .98*.95*tail
            advantages[t] = tail
        row.update(adv=advantages, returns=advantages+val)
        paths.append(row)
    if not paths:
        raise ValueError(f"No native {skill} actions to train on.")
    data = {k: torch.as_tensor(np.concatenate([d[k] for d in paths]), device=device) for k in paths[0]}
    path = manifest["checkpoints"][skill]["path"]
    if digest(path) != manifest["checkpoints"][skill]["sha256"]:
        raise ValueError("Behavior weights changed.")
    model = load_policy(path,device) if local else read_policy(path,skill,device)
    def compute():
        if local:
            logp, ent = model.replay(data["image"], data["state"], data["action"],data["noise_scale"][:,None])
            return logp,ent,model.value(data["state"],data["judge"])
        return model.replay(data["image"],data["phase"],data["action"])
    with torch.no_grad():
        first,_,_ = compute()
        error = (first-data["logp"]).abs().max().item()
        if not torch.allclose(first,data["logp"].float(),atol=3e-4,rtol=1e-5):
            raise ValueError(f"Behavior likelihood failed replay for {skill}: {error}.")
    # Restrict the first continuation of the already-trained precision grasp to a
    # small step; the newly initialized transport and placement heads train separately.
    optimizer = torch.optim.Adam(model.parameters(), lr=.000025 if local else .00045)
    adv=data["adv"].float()
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    for _ in range(4):
        logp,entropy,value=compute()
        ratio=(logp-data["logp"].float()).exp()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
        loss += .3*(value-data["returns"].float()).square().mean() - .001*entropy.mean()
        if not loss.isfinite():
            raise ValueError("Nonfinite PPO objective.")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        optimizer.step()
    with torch.no_grad():
        last,_,_=compute()
    metadata = dict(format=model.checkpoint_format if local else "fixed_wrist_observation_ppo_v1",
                    skill=skill, model=model.cpu().state_dict(), behavior_sha256=manifest["checkpoints"][skill]["sha256"])
    return metadata, dict(episodes=len(paths), decisions=len(adv), max_behavior_replay_error=error,
                          mean_abs_logp_change=float((last-data["logp"]).abs().mean()), loss=float(loss.detach()))


def fit(args):
    group = args.run / args.group
    manifest = read(group/"manifest.json")
    pick_group = args.run / args.pick_group if args.pick_group else group
    pick_manifest = read(pick_group/"manifest.json")
    for directory, behavior in ((group, manifest), (pick_group, pick_manifest)):
        if behavior["split"] != "train" or behavior["mode"] != "sample" or (args.run/"frozen.json").exists():
            raise ValueError("PPO requires an open on-policy training group.")
        if behavior["round"] != manifest["round"] or behavior["checkpoints"] != manifest["checkpoints"]:
            raise ValueError("Independent skill rollouts must use the same behavior checkpoints.")
        if summarize(directory, behavior) != read(directory/"summary.json"):
            raise ValueError("Native training receipts changed.")
    n = manifest["round"] + 1
    weights_dir = args.run / "weights"
    with tempfile.TemporaryDirectory(dir=weights_dir) as tmp:
        receipt = dict(group=args.group, manifest=digest(group/"manifest.json"), device=args.device, skills={})
        for skill in ("grasp", "pick", "place"):
            origin, behavior = (group, manifest) if skill == "place" else (pick_group, pick_manifest)
            model, metrics = train_part(origin,behavior,skill,args.device)
            filename = f"{skill}_{n:03d}.pt"
            torch.save(model, Path(tmp)/filename)
            receipt["skills"][skill] = {**metrics, "group": origin.name, "manifest":digest(origin/"manifest.json"),
                                        "sha256":digest(Path(tmp)/filename)}
        write(Path(tmp)/f"update_{n:03d}.json",receipt)
        for f in sorted(Path(tmp).glob("*")):
            os.link(f, weights_dir / f.name)
    print(receipt,flush=True)


def freeze(args):
    run=args.run
    group=run/args.group
    manifest=read(group/"manifest.json")
    summary=summarize(group,manifest)
    contract=read(run/"contract.json")
    pickup_seeds = [case["seed"] for case in manifest["cases"] if case["skill"] == "pick"]
    if not pickup_seeds:
        raise ValueError("The joint development panel requires both independent skills.")
    expected = schedule(contract, "dev", manifest["round"], 0, min(pickup_seeds))
    if (manifest["split"] != "dev" or not manifest["round"] or manifest.get("held_sources")
            or manifest["cases"] != expected
            or sources()!=manifest["code"]
            or manifest["observation"] != read(run/"observation_pose.json")):
        raise ValueError("Freeze the trained candidates evaluated on the current open development implementation.")
    for skill in ("pick","place"):
        panel=summary[skill]
        field="source" if skill=="pick" else "destination"
        if ({c[field] for c in panel["cases"]} != set(contract[field+"_slots"])
                or panel["success"]/panel["scheduled"] <= .90):
            raise ValueError(f"Full development did not meet the requested target for {skill}.")
    write(run/"frozen.json", dict(checkpoints=manifest["checkpoints"], code=sources(), contract=digest(run/"contract.json"),
                                  observation_sha256=digest(run/"observation_pose.json"), development=args.group,
                                  evaluation_seed=150000000 + secrets.randbelow(9000000)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("collect","fit","freeze"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--pick-group", help="Optional independently collected on-policy pickup batch for a PPO update.")
    p.add_argument("--split",choices=("train","dev","sealed"),default="train")
    p.add_argument("--round",type=int,default=0)
    p.add_argument("--cohort",type=int,default=0)
    p.add_argument("--size",type=int,default=0)
    p.add_argument("--skills", choices=("pick","place"), nargs="+", default=["pick","place"])
    p.add_argument("--observation", type=Path, help="Use a candidate observation pose in an open experiment.")
    p.add_argument("--held-sources", "--training-sources", dest="held_sources", nargs="+",
                   help="Physical pickup sources for open held-start experiments.")
    p.add_argument("--addresses", nargs="+", help="Rerun specific addresses from an open development schedule.")
    p.add_argument("--gpus",type=int,nargs="+",default=[0])
    p.add_argument("--lanes",type=int,default=1)
    p.add_argument("--first-lane",type=int,default=0)
    p.add_argument("--batch",type=int,default=6)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    args.run=args.run.resolve()
    if (len(set(args.gpus))!=len(args.gpus) or args.batch<1 or args.lanes<1 or args.size<0
            or Path(args.group).name != args.group or (args.pick_group and Path(args.pick_group).name != args.pick_group)):
        p.error("Use distinct GPUs and valid group and batch sizes.")
    {"collect":collect,"fit":fit,"freeze":freeze}[args.operation](args)
