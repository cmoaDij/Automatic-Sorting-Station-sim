"""Simulator-side transport. PhyAgentOS runs in its own Python environment."""

import base64
from dataclasses import asdict
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import select
import subprocess

from station_skills import StationError, check_call
from .progress import observed_facts, observed_regression, subgoal_plan


STATION = Path(__file__).resolve().parents[1]
PROJECT = STATION.parents[1]


def interpreter():
    python = Path(os.environ.get("SORTING_PAOS_PYTHON", PROJECT / ".venv-phyagentos/bin/python")).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise StationError("Install the PhyAgentOS environment as described in station_agent/README.md.")
    return python


def sample(observation):
    return {"state": observation.public(), "captured_at": observation.captured_at,
            "frames": [base64.b64encode(frame).decode("ascii") for frame in observation.frames_jpeg]}


class StationAgent:
    def __init__(self, selector, controller, config, report):
        self.selector = selector
        self.controller = controller
        self.config = config
        self.report = report
        self.invocation = None

    def __enter__(self):
        job = self.controller.job
        self.config = {**self.config, "job": {key: getattr(job, key) for key in
                       ("source_slot", "target_slot", "old_box", "new_box", "dock", "table")},
                       "subgoals": subgoal_plan(self.controller.phase.value, self.config["terminal"],
                                                transfer_only=job.transfer_only)}
        self.previous_guard = self.controller.checkpoint_guard
        self.verified = []
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        env.pop("PYTHONHOME", None)
        paths = [str(PROJECT / "end_to_end/src")]
        if self.config["plan"]:
            auth = importlib.util.find_spec("jh_arm")
            if auth and auth.submodule_search_locations:
                paths.append(str(Path(next(iter(auth.submodule_search_locations))).parent))
        env["PYTHONPATH"] = os.pathsep.join(paths)
        self.process = subprocess.Popen([str(interpreter()), "-m", "station_agent.worker"], cwd=STATION, env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            self.report.update(self.request("open", **self.config))
        except BaseException:
            self.close()
            raise
        self.controller.checkpoint_guard = self.check_fresh_view
        return self

    def close(self):
        self.controller.checkpoint_guard = self.previous_guard
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def request(self, op, **args):
        print(json.dumps({"op": op, "args": args}, allow_nan=False), file=self.process.stdin, flush=True)
        # Finalization includes the upstream reflection service's bounded model calls.
        if not select.select([self.process.stdout], [], [], 900 if op in {"open", "finish"} else 90)[0]:
            raise StationError(f"PhyAgentOS did not acknowledge {op}.")
        line = self.process.stdout.readline()
        if not line:
            raise StationError(f"PhyAgentOS exited during {op}. Inspect the simulator log.")
        reply = json.loads(line)
        if "error" in reply:
            raise StationError(reply["error"])
        return reply["result"]

    def check_fresh_view(self, phase, observation):
        if self.previous_guard is not None and (reason := self.previous_guard(phase, observation)):
            return reason
        job = self.config["job"]
        facts = observed_facts(observation.public(), phase.value, job, asdict(self.controller.acceptance))
        return observed_regression(phase.value, facts, self.verified, job)

    def select(self, instruction, observation, tools):
        guidance = self.request("prepare", observation=sample(observation), offered=tools,
                                phase=self.controller.phase.value)
        tools = [tool for tool in tools if tool["name"] in guidance["checkpoint"]["available"]]
        self.verified = guidance["checkpoint"]["verified"]
        if self.config["offline"]:
            call = self.selector.select(instruction, observation, tools)
            assessment = f"Offline selector chose the first offered skill, {call.name}."
        else:
            call = self.selector.select(instruction, observation, tools, guidance=guidance)
            assessment = self.selector.assessment
        check_call(call, tools)
        self.invocation = self.request("admit", name=call.name, arguments=call.arguments, assessment=assessment)
        return call

    def result(self, result):
        current = self.controller.current_observation
        measured = current is not None and current.observation_id == result.details.get("observation_id")
        self.request("result", invocation=self.invocation, result=asdict(result), phase=self.controller.phase.value,
                     observation=sample(current) if measured else None)
        self.invocation = None
        self.selector.result(result)

    def __exit__(self, kind, error, traceback):
        try:
            self.report.update(self.request("finish", phase=self.controller.phase.value,
                                            error="" if error is None else str(error)))
            if error is None and self.controller.phase.value == self.config["terminal"] and self.report["status"] != "succeeded":
                raise StationError("The station reached its terminal phase without a verified PhyAgentOS task.")
        except Exception as finish_error:
            if error is None:
                raise
            self.report["finalization_error"] = str(finish_error)
        finally:
            self.close()


def configuration(args, output, report, controller, terminal):
    workflow = ("green-transfer" if args.green_box_transfer else "box-replacement" if args.box_replacement
                else "lid-commissioning" if args.lid_commissioning else "vial-transfer")
    inputs = {name: sha256(path.read_bytes()).hexdigest()
              for name in ("box_replacement", "green_placement_plan", "grip_residual", "vision_torque_residual")
              if (path := getattr(args, name))}
    scope = {"workflow": workflow, "terminal": terminal.value, "scene_layer_sha256": report["source_sha256"],
             "acceptance": asdict(controller.acceptance), "placement_rule": report["skill_controller"]["placement_rule"],
             "plan_inputs": inputs,
             "green_placement": args.green_placement, "empty_fixture_slot": args.empty_fixture_slot}
    if not args.offline_selector:
        scope["model"] = report["skill_controller"]["requested_model"]
        if getattr(args, "agent_reflection_model", None) and args.agent_reflection_model != scope["model"]:
            scope["reflection_model"] = args.agent_reflection_model
    return {"run": str(output / "phyagentos"), "memory": str(args.agent_memory.resolve()), "scope": scope,
            "knowledge": str(PROJECT / "outputs/automatic_sorting_station/vlm_skills/knowledge"),
            "offline": args.offline_selector, "plan": str(args.chatgpt_plan) if args.chatgpt_plan else None,
            "instruction": args.instruction, "terminal": terminal.value, "max_rounds": 16}
