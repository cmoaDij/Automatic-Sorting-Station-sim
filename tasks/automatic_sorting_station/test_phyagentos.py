"""Regression checks using the released PhyAgentOS worker and the station's public controller."""

from dataclasses import asdict, replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from responses_selector import ResponsesSelector
from station_agent.client import PROJECT, STATION, StationAgent, interpreter, sample
from station_skills import Phase, StationError
from test_station_skills import FirstOffered, StationFixture, controller, first_call, response


pytestmark = pytest.mark.skipif(
    not Path(os.environ.get("SORTING_PAOS_PYTHON", PROJECT / ".venv-phyagentos/bin/python")).is_file(),
    reason="Install the optional station_agent/requirements.txt environment.",
)
FRAME = cv2.imencode(".jpg", np.zeros((12, 12, 3), dtype=np.uint8))[1].tobytes()


class CameraFixture(StationFixture):
    def observe(self, phase, **kw):
        return replace(super().observe(phase, **kw), frames_jpeg=(FRAME,))


def setup_agent(tmp, name, *, selector=None, scope="scene-a", **conditions):
    gate = controller(CameraFixture(**conditions), transfer_only=True)
    config = {"run": str(tmp / name), "memory": str(tmp / "memory"), "scope": {"scene": scope},
              "offline": selector is None, "plan": None, "instruction": gate.job.instruction,
              "terminal": Phase.DONE.value, "max_rounds": 16}
    summary = {}
    return gate, StationAgent(selector or FirstOffered(), gate, config, summary), summary


def decisions(path):
    return [json.loads(line) for line in (path / "decisions.jsonl").read_text().splitlines()]


def test_checkpoint_lesson_requires_measured_fields_and_the_recorded_cause():
    program = """
import json
from types import SimpleNamespace
from station_agent.memory import StationMemory
lesson = SimpleNamespace(lesson_id="held-stop", skill_version_spec="==1", cluster_id="stop",
    applies_when=["when_observed: held=true, target=empty, clearance=null"],
    does_not_apply_when=["when_observed: held=false, target=occupied"],
    model_dump=lambda mode: {"lesson_id": "held-stop"})
memory = object.__new__(StationMemory)
memory.skill_version = "1"
memory.activation = SimpleNamespace(max_lessons_per_skill=3, relevant_lessons=lambda *a, **kw: [lesson])
memory.store = SimpleNamespace(list_lessons=lambda **kw: [lesson], get_cluster=lambda key: SimpleNamespace(pattern_key="contact-stop"))
facts = {"held": True, "target": "empty", "clearance": None}
def lookup(fields, cause="contact_stop"):
    checkpoint = {"subgoal": "place_vial", "current": {"facts": fields}}
    receipt = {"status": "obstructed", "details": {"held_after_retreat": True, "cause": cause}}
    return memory.checkpoint_lessons("transfer the vial", checkpoint, receipt, [])
results = [lookup(facts), lookup(dict(facts, held=False)), lookup(dict(facts, target="occupied")),
           lookup({"held": True, "target": "empty"}), lookup(facts, "other")]
memory.skill_version = "2"
results.append(lookup(facts))
print(json.dumps(results))
"""
    result = subprocess.run([str(interpreter()), "-c", program], cwd=STATION, check=True, text=True, capture_output=True)
    assert json.loads(result.stdout) == [[{"lesson_id": "held-stop"}], [], [], [], [], []]


def test_lesson_review_preserves_conditions_and_binds_only_known_identifiers():
    cluster = {"skill_name": "sorting-station", "workflow_key": "vial-transfer",
               "canonical_pattern": "An obstruction interrupts placement.", "cluster_id": "cluster-private"}
    source = {"episode_id": "episode-private", "pattern_summary": cluster["canonical_pattern"],
              "applies_when": ["Grip remains confirmed."], "does_not_apply_when": ["Grip is unknown."],
              "recovery_principle": "Fresh clearance is required."}
    draft = {"applies_when": source["applies_when"], "does_not_apply_when": source["does_not_apply_when"],
             "failure_mode": source["pattern_summary"], "recommendation": "Always descend by 42 mm."}
    program = """
import json, sys
from station_agent.memory import LessonAbstractionValidation, LessonProposal, ReflectionProvider
payload = sys.stdin.read()
provider = object.__new__(ReflectionProvider)
provider.lesson_store = None
for contract in (LessonProposal, LessonAbstractionValidation):
    request = {"input": [{"role": "user", "content": payload}], "instructions": ""}
    schema = contract.model_json_schema()
    provider.lesson_request(request, contract, schema)
    print(json.dumps([json.loads(request["input"][0]["content"]), schema]))
"""
    result = subprocess.run([str(interpreter()), "-c", program], cwd=STATION, check=True, text=True,
                            input=json.dumps({"cluster": cluster, "normalized_observations": [source],
                                              "lesson_draft": draft}), capture_output=True)
    (proposal, schema), (audit, flags) = map(json.loads, result.stdout.splitlines())
    assert set(schema["required"]) >= {"skill_name", "workflow_key"}
    assert schema["properties"]["skill_name"]["enum"] == [cluster["skill_name"]]
    assert schema["properties"]["supersedes_lesson_ids"]["maxItems"] == 0
    assert proposal["eligible_prior_lessons"] == {} and "cluster_id" not in proposal["scope"]
    assert "episode_id" not in audit["normalized_observations"][0] and audit["lesson_draft"] == draft
    assert flags["properties"]["contains_specific_answer"]["type"] == "boolean"


def test_live_agent_can_launch_the_native_obstruction_fixture(tmp_path, monkeypatch):
    import run

    scene = tmp_path / "scene.usda"
    scene.write_text("#usda 1.0\n")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setattr(sys, "argv", ["run.py", "--phyagentos", "--agent-model", "fixture-vlm",
                                      "--scene", str(scene), "--output", str(tmp_path / "trial"), "--insertion-obstruction"])
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(
        SimulationApp=lambda settings: SimpleNamespace(close=lambda **kw: None)))
    launches = []
    def simulate(args, output, report):
        launches.append((args.v4_skills, args.insertion_obstruction, args.offline_selector, args.agent_model))
    monkeypatch.setattr(run, "run_simulation", simulate)
    assert run.main() == 0 and launches == [(True, True, False, "fixture-vlm")]


@pytest.mark.parametrize("inside,verdict", [(None, "inconclusive"), (False, "failure")])
def test_agent_distinguishes_an_unresolved_rim_from_an_observed_misplacement(tmp_path, inside, verdict):
    gate, agent, _ = setup_agent(tmp_path, "placement", seated=inside)
    with agent:
        assert gate.run(agent) is Phase.PAUSED
    task = json.loads((tmp_path / "placement/task.json").read_text())
    assert task["verdict"]["verdict"] == verdict
    assert gate.placement is None


def test_native_revision_recalls_obstruction_only_in_its_scope(tmp_path):
    gate, agent, first = setup_agent(tmp_path, "blocked", obstruct=True)
    with agent:
        assert gate.run(agent) is Phase.DONE
    assert (first["status"], first["revision_count"], first["reflection"]) == ("succeeded", 2, "offline_episode_only")
    log = decisions(tmp_path / "blocked")
    assert [e["status"] for e in log if e["event"] == "receipt"] == ["verified", "obstructed", "observed", "verified"]
    pick, retry = [e for e in log if e["event"] == "decision" and e["skill"] == "place_vial"]
    assert pick["revision"] != retry["revision"] and pick["observation"] < retry["observation"]
    assert retry["offered"] == ["place_vial", "pause"]
    assert (tmp_path / "blocked/observations/00001/camera-frame-0.jpg").read_bytes() == FRAME
    for name, scope, expected in [("again", "scene-a", [first["episode_id"]]), ("other", "scene-b", [])]:
        gate, agent, _ = setup_agent(tmp_path, name, scope=scope)
        with agent:
            gate.run(agent)
        assert decisions(tmp_path / name)[0]["previous_episodes"] == expected


def test_retrieval_prioritizes_an_older_matching_obstruction(tmp_path):
    gate, agent, blocked = setup_agent(tmp_path, "first", obstruct=True)
    with agent:
        assert gate.run(agent) is Phase.DONE
    saved = json.loads((tmp_path / "first/experience_cases.json").read_text())
    place = next(case for case in saved if case["subgoal"] == "place_vial")
    assert place["outcome"] == "recovered" and place["subsequent_actions"] == ["reobserve", "place_vial"]
    assert place["evidence"][0]["signals"]["held_after_retreat"] is True
    assert place["evidence"][0]["after"] is None and place["evidence"][-1]["after"]
    for i in range(5):
        gate, agent, _ = setup_agent(tmp_path, f"ordinary-{i}")
        with agent:
            gate.run(agent)
    gate, agent, _ = setup_agent(tmp_path, "repeat", obstruct=True)
    with agent:
        assert gate.run(agent) is Phase.DONE
    choices = [e for e in decisions(tmp_path / "repeat") if e["event"] == "decision"]
    assert blocked["episode_id"] not in choices[0]["previous_episodes"]
    assert choices[2]["skill"] == "reobserve"
    assert choices[2]["relevant_cases"][0] == {"episode_id": blocked["episode_id"],
                                               "subgoal": "place_vial", "problem": "obstructed"}
    assert choices[3]["relevant_cases"][0] == choices[2]["relevant_cases"][0]


@pytest.mark.parametrize("change,after_selection", [("source_reoccupied", False), ("source_reoccupied", True),
                                                   ("vial_no_longer_held", False)])
def test_fresh_regression_and_unchanged_reinspection_withhold_motion(tmp_path, change, after_selection):
    gate, agent, summary = setup_agent(tmp_path, "regression")
    observe = gate.station.observe
    checks = []
    def observe_changed(phase, **kw):
        view = observe(phase, **kw)
        if phase is Phase.PLACE:
            checks.append(view.observation_id)
            if not after_selection or len(checks) > 1:
                if change == "vial_no_longer_held":
                    return replace(view, held=False)
                slots = dict(view.slots)
                slots[gate.job.source_slot] = replace(slots[gate.job.source_slot], state="occupied")
                return replace(view, slots=slots)
        return view
    gate.station.observe = observe_changed
    with agent:
        assert gate.run(agent) is Phase.PAUSED
    assert gate.station.moves == ["pick_vial"] and summary["verified_subgoals"] == ["pick_vial"]
    rows = decisions(tmp_path / "regression")
    picks = [e for e in rows if e["event"] == "decision"]
    assert [(p["checkpoint"]["state"], p["skill"]) for p in picks[-2:]] == [
        ("regressed", "reobserve"), ("stalled", "pause")]
    assert picks[-2]["offered"] == ["reobserve", "pause"] and picks[-1]["offered"] == ["pause"]
    assert picks[-2]["checkpoint"]["problem"] == change and picks[-2]["revision"] != picks[0]["revision"]
    if after_selection:
        assert any(r.get("status") == "precondition_changed" and r["details"]["cause"] == change for r in rows)


def test_visual_review_can_replan_before_an_authorized_motion(tmp_path):
    gate, agent, summary = setup_agent(tmp_path, "review-ready")
    def select(instruction, observation, tools):
        if not agent.selector.results:
            return first_call([tool for tool in tools if tool["name"] == "reobserve"])
        return first_call(tools)
    agent.selector.select = select
    with agent:
        assert gate.run(agent) is Phase.DONE
    rows = [r for r in decisions(tmp_path / "review-ready") if r["event"] == "decision"]
    assert [r["skill"] for r in rows] == ["reobserve", "pick_vial", "place_vial"]
    assert rows[0]["checkpoint"]["state"] == "ready" and rows[0]["revision"] != rows[1]["revision"]
    assert summary["verified_subgoals"] == ["pick_vial", "place_vial"]
    assert gate.station.moves == ["pick_vial", "place_vial"] and gate.checkpoint_guard is None


@pytest.mark.parametrize("start,terminal,plan", [
    (Phase.PICK, Phase.REMOVE, ["pick_vial", "place_vial", "close_lid"]),
    (Phase.INSTALL, Phase.OPEN, ["install_new_box"]),
    (Phase.PICK, Phase.DONE, ["pick_vial", "place_vial", "close_lid", "remove_old_box", "install_new_box", "open_lid"]),
])
def test_subgoals_follow_the_contracted_box_workflow(tmp_path, start, terminal, plan):
    gate, agent, summary = setup_agent(tmp_path, "box-workflow")
    gate.job = replace(gate.job, transfer_only=False)
    gate.phase = start
    if start is Phase.INSTALL:
        gate.station.removed = gate.station.cover_closed = True
    agent.config.update(terminal=terminal.value, scope={"acceptance": asdict(gate.acceptance)})
    with agent:
        assert gate.run(agent, until_phase=terminal) is terminal
    assert summary["verified_subgoals"] == plan
    assert [e["checkpoint"]["subgoal"] for e in decisions(tmp_path / "box-workflow") if e["event"] == "decision"] == plan


@pytest.mark.parametrize("include_sample", [False, True])
def test_verified_receipt_needs_its_own_new_image(tmp_path, include_sample):
    gate, agent, summary = setup_agent(tmp_path, "stale")
    with pytest.raises(StationError, match="without a verified PhyAgentOS task"):
        with agent:
            initial = gate.observe()
            pick = agent.select(gate.job.instruction, initial, gate.offered(initial))
            agent.result(gate.execute(pick, initial))
            before = gate.observe()
            place = agent.select(gate.job.instruction, before, gate.offered(before))
            gate.phase = Phase.DONE
            agent.request("result", invocation=agent.invocation, phase=gate.phase.value,
                          result={"skill": place.name, "status": "verified",
                                  "details": {"observation_id": before.observation_id}},
                          observation=sample(before) if include_sample else None)
    assert summary["status"] != "succeeded"
    assert decisions(tmp_path / "stale")[-1]["after_observation"] is None


def test_ready_motion_still_requires_the_preceding_subgoal_receipt(tmp_path):
    gate, agent, summary = setup_agent(tmp_path, "missing-pick-proof")
    with agent:
        initial = gate.observe()
        pick = agent.select(gate.job.instruction, initial, gate.offered(initial))
        gate.phase = Phase.PLACE
        gate.station.lifted = True
        agent.request("result", invocation=agent.invocation, phase=gate.phase.value,
                      result={"skill": pick.name, "status": "verified", "details": {}}, observation=None)
        current = gate.observe()
        offered = gate.offered(current)
        assert offered[0]["name"] == "place_vial"
        guidance = agent.request("prepare", observation=sample(current), offered=offered, phase=gate.phase.value)
        assert guidance["checkpoint"]["problem"] == "missing_verified_subgoal"
        assert guidance["checkpoint"]["available"] == ["reobserve", "pause"]
    assert summary["verified_subgoals"] == [] and gate.station.moves == []


def test_interrupted_motion_is_recorded_without_reexecution(tmp_path):
    gate, agent, summary = setup_agent(tmp_path, "interrupted")
    with pytest.raises(RuntimeError, match="simulator interrupted"):
        with agent:
            view = gate.observe()
            agent.select(gate.job.instruction, view, gate.offered(view))
            raise RuntimeError("simulator interrupted")
    task = json.loads((tmp_path / "interrupted/task.json").read_text())
    assert summary["status"] != "succeeded" and len(task["revisions"][0]["execution_records"]) == 1
    assert gate.station.moves == []


def test_interruption_between_steps_keeps_the_last_verified_state(tmp_path):
    gate, agent, summary = setup_agent(tmp_path, "between-steps")
    with pytest.raises(RuntimeError, match="slip while observing"):
        with agent:
            view = gate.observe()
            pick = agent.select(gate.job.instruction, view, gate.offered(view))
            agent.result(gate.execute(pick, view))
            raise RuntimeError("slip while observing")
    journal = decisions(tmp_path / "between-steps")
    assert journal[-1] == {"event": "interruption", "phase": Phase.PLACE.value, "reason": "slip while observing",
                           "verified_subgoals": ["pick_vial"], "last_observation": journal[-2]["after_observation"]}
    assert summary["verified_subgoals"] == ["pick_vial"] and summary["experience_cases"] == 0
    assert summary["reflection"] == "no_episode" and gate.station.moves == ["pick_vial"]


def test_knowledge_requires_matching_box_context_and_current_evidence(tmp_path):
    evidence = tmp_path / "fixture.txt"
    evidence.write_text("Development evidence")
    library = tmp_path / "library"
    entry = library / "box-slip" / "0001.json"
    entry.parent.mkdir(parents=True)
    entry.write_text(json.dumps({"status": "candidate", "validations": [],
        "files": {str(evidence): sha256(evidence.read_bytes()).hexdigest()},
        "entry": {"id": "box-slip", "context": {"station": "automatic_sorting_station",
                                                 "development_only": True, "loaded_vials": 100},
                  "problem": "Box slip", "procedure": ["Observe the grip."], "applicability": "Loaded box",
                  "limitations": "Development fixture", "negative_results": ["One lift paused."]}}))
    for name, workflow, expected in [("vial", "vial-transfer", []), ("box", "green-transfer", ["box-slip"]),
                                     ("changed", "green-transfer", [])]:
        if name == "changed":
            evidence.write_text("Different evidence")
        gate, agent, _ = setup_agent(tmp_path, name)
        agent.config.update(knowledge=str(library), scope={"workflow": workflow})
        with agent:
            obs = gate.observe()
            context = agent.request("prepare", observation=sample(obs), offered=gate.offered(obs), phase=gate.phase.value)
            assert [p["id"] for p in context.get("station_procedures", [])] == expected


@pytest.mark.parametrize("invalid_first", [False, True])
def test_responses_guidance_and_native_reflection_over_loopback(tmp_path, monkeypatch, invalid_first):
    reflections = []
    needs_repair = invalid_first

    class ReflectionFixture(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            reflections.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            assessment = {"outcome": "success" if needs_repair else "mixed", "reusable": False,
                          "confidence": 1.0, "rationale": "Test episode."}
            body = json.dumps({"id": "resp_fixture", "object": "response", "status": "completed",
                               "output": [{"id": "msg_fixture", "type": "message", "role": "assistant",
                                           "content": [{"type": "output_text", "text": json.dumps(assessment)}]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    requests = []

    def select(**request):
        requests.append(request)
        tool = request["tools"][0]
        fields = tool["parameters"]["properties"]
        assert "assessment" in fields and request["input"][-1]["content"][-2]["type"] == "input_image"
        args = {key: spec["enum"][0] for key, spec in fields.items() if key != "assessment"}
        return response(len(requests), tool["name"], json.dumps({**args, "assessment": "Checked the offered skill."}))

    with ThreadingHTTPServer(("127.0.0.1", 0), ReflectionFixture) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "localhost-test-only")
        if invalid_first:
            monkeypatch.setenv("STATION_REFLECTION_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("STATION_REFLECTION_API_KEY", "localhost-review-only")
            monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
        selector = ResponsesSelector(SimpleNamespace(responses=SimpleNamespace(create=select)))
        try:
            gate, agent, summary = setup_agent(tmp_path, "responses", selector=selector, obstruct=True)
            if invalid_first:
                agent.config["scope"]["reflection_model"] = "test-text-reviewer"
            native_observe = gate.station.observe

            def observe_with_cameras(phase, **kwargs):
                measured = native_observe(phase, **kwargs)
                return replace(measured, frames_jpeg=(FRAME, FRAME, FRAME),
                               planner_views=(("wrist", 1), ("side", 2)))

            gate.station.observe = observe_with_cameras
            with agent:
                gate.run(agent)
            needs_repair = False
            subprocess.run([str(interpreter()), "-m", "station_agent.review", str(tmp_path / "responses"),
                            "--output", str(tmp_path / "review")], cwd=STATION, check=True, capture_output=True)
        finally:
            server.shutdown()
            thread.join()
    contexts = [json.loads(req["input"][-1]["content"][0]["text"])["station_experience"] for req in requests]
    assert contexts[2]["last_receipt"]["status"] == "obstructed" and contexts[2]["replan_reason"]
    assert [s["action"] for s in contexts[3]["short_term"]] == ["pick_vial", "place_vial", "reobserve"]
    assert all("planner_assessment" not in step for step in contexts[3]["short_term"])
    receipts = [e["progress"] for e in decisions(tmp_path / "responses") if e["event"] == "receipt"]
    assert receipts[1]["planner_assessment"] == "Checked the offered skill."
    assert contexts[3]["checkpoint"]["verified"] == ["pick_vial"]
    first_parts = requests[0]["input"][-1]["content"]
    assert sum(part["type"] == "input_image" for part in first_parts) == 2
    assert len(list((tmp_path / "responses/observations/00001").glob("*.jpg"))) == 3
    if invalid_first:
        assert summary["reflection_model"] == "test-text-reviewer"
        assert all(req["model"] == "test-text-reviewer" for req in reflections)
    parts = requests[3]["input"][-1]["content"]
    assert parts[1]["text"] == "Previous checkpoint " + contexts[3]["checkpoint"]["previous_view"]
    assert parts[2]["type"] == parts[-2]["type"] == "input_image"
    assert "Placement is pending" in parts[-1]["text"] and "confirmed insertion clearance" in parts[-1]["text"]
    assert '"clearance": [false, true]' in parts[-1]["text"]
    assert all("assessment" not in event["arguments"] for event in decisions(tmp_path / "responses")
               if event["event"] == "decision")
    assert "replan_required" in reflections[0]["input"][0]["content"]
    assert reflections[0]["text"]["format"]["schema"]["title"] == "ExperienceAssessment"
    assert reflections[0]["text"]["format"]["schema"]["properties"]["outcome"]["enum"] == ["mixed"]
    variants = reflections[0]["text"]["format"]["schema"]["$defs"]["FailureObservationProposal"]["anyOf"]
    assert variants[0]["properties"]["eligibility"]["properties"]["reason"]["enum"] == ["workflow_related"]
    assert "workflow_related" not in variants[1]["properties"]["eligibility"]["properties"]["reason"]["enum"]
    evidence = json.loads(reflections[0]["input"][-1]["content"])["station_case_evidence"]
    assert any(case["problem"] == receipts[1]["problem"] and case["outcome"] == "recovered" for case in evidence)
    candidate = reflections[0]["text"]["format"]["schema"]["$defs"]["SkillWorkflowProposal"]["properties"]
    assert candidate["operation"]["enum"] == ["update"] and candidate["skill_name"]["enum"] == ["sorting-station"]
    review = json.loads((tmp_path / "review/reflection.json").read_text())
    assert review["episode_id"] == summary["episode_id"] and review["episode_processing"] == "processed"
    assert review["after"]["status"] == "completed" and not review["motion_dispatched"]
    assert summary["reflection"] == ("failed" if invalid_first else "completed")
    assert review["after"]["attempts"] == len(reflections) == (4 if invalid_first else 1)
