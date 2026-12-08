"""PhyAgentOS task lifecycle over the local, synchronous Isaac skill transport."""

import base64
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from PhyAgentOS.config.schema import ForgeConfig
from PhyAgentOS.forge.evidence import ForgeEvidenceWriter
from PhyAgentOS.forge.observation import CapturedImage, CapturedState, ObservationSnapshot
from PhyAgentOS.forge.task import AgentTaskCoordinator, AgentTaskStatus
from PhyAgentOS.verification.contracts import (
    CriterionVerdict, RecoveryContext, TaskVerificationContract, VerificationAttempt, VerificationVerdict, utc_now,
)
from station_skills import ToolCall, check_call

from .memory import StationMemory, experience_workspace
from .progress import SubgoalProgress


RECOVERABLE = {"obstructed", "stale_observation", "precondition_changed"}
CONSTRAINT = "Use only the skills offered for the current observation. Recheck locally before motion."


@dataclass
class StationPort:
    """Admit once over stdio. The simulator executes only after receiving the admission."""

    tools: tuple = ()
    snapshot: ObservationSnapshot | None = None
    sequence: int = 0
    seen_ids: set[str] = field(default_factory=set)

    async def invoke_action(self, tool_id, arguments, *, caller_id, timeout_ms=None):
        check_call(ToolCall(tool_id, arguments), self.tools)
        return {"ok": True, "data": {"invocation_id": "sim_" + uuid4().hex, "attempt_id": "attempt_" + uuid4().hex,
                                     "phase": "accepted", "caller_id": caller_id}}

    def capture(self, observation, directory):
        state = observation["state"]
        jpeg = [base64.b64decode(encoded, validate=True) for encoded in observation["frames"]]
        if not jpeg or any(not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9") for data in jpeg):
            raise ValueError("The station observation requires intact JPEG images.")
        previous = self.snapshot
        if previous and state["observation_id"] == previous.state.payload["observation_id"]:
            old_images = list(previous.images.values())
            if (state != previous.state.payload or jpeg != [image.data for image in old_images]
                    or observation["captured_at"] != old_images[0].captured_at):
                raise ValueError("A station observation ID was reused with changed evidence.")
            return
        if state["observation_id"] in self.seen_ids:
            raise ValueError("A previous station observation cannot replace the current observation.")
        self.seen_ids.add(state["observation_id"])
        self.sequence += 1
        now = utc_now()
        images = {}
        for index, data in enumerate(jpeg):
            source = f"camera-frame-{index}"
            images[source] = CapturedImage(source, self.sequence, observation["captured_at"], now, "image/jpeg", data)
        self.snapshot = ObservationSnapshot(now, images, CapturedState(now, state))
        # Each selected or verified observation remains inspectable after later revisions.
        frame_dir = directory / "observations" / f"{self.sequence:05}"
        frame_dir.mkdir(parents=True)
        for image in images.values():
            (frame_dir / (image.source_id + ".jpg")).write_bytes(image.data)
        (frame_dir / "state.json").write_text(json.dumps(observation | {"frames": {
            image.source_id: sha256(image.data).hexdigest() for image in images.values()
        }}, allow_nan=False, indent=2) + "\n")


class IsaacCoordinator(AgentTaskCoordinator):
    """Capture the station's actual camera samples rather than a Gateway WebSocket."""

    def writer(self, task):
        return ForgeEvidenceWriter(self.workspace, task.task_id, task.active_revision_id,
                                   artifact_namespace=f"station/{task.active_revision_id}")

    async def _capture_before(self, task_id):
        task = self.get_task(task_id)
        ref = self.writer(task).write_snapshot("before", self.client.snapshot)
        self.store.update(task_id, lambda record: setattr(record, "before_snapshot_ref", ref),
                          event_type="station_before_observation")

    async def _capture_after(self, task_id):
        task = self.get_task(task_id)
        writer = self.writer(task)
        sample = self.client.snapshot
        before = writer.load_snapshot(task.before_snapshot_ref) if task.before_snapshot_ref else None
        after = None
        if before and sample and sample.images["camera-frame-0"].sequence > before.images["camera-frame-0"].sequence:
            after = writer.write_snapshot("after", sample)
        _, bundle = writer.write_bundle(
            before_ref=task.before_snapshot_ref, after_ref=after,
            terminal_observed_at=task.execution_records[-1].updated_at, required_sources=["camera-frame-0"],
            required_kinds=["rgb_image", "robot_state"], errors=[],
        )

        def save(record):
            record.after_snapshot_ref = after
            record.evidence_bundle_ref = bundle

        self.store.update(task_id, save, event_type="station_after_observation")

    def begin_revision(self, task_id, *, reason):
        super().begin_revision(task_id, reason=reason)

        def clear_current_refs(record):
            record.before_snapshot_ref = record.after_snapshot_ref = record.evidence_bundle_ref = None

        return self.store.update(task_id, clear_current_refs, event_type="station_revision_evidence_started")


class StationRun:
    def __init__(self, config):
        self.root = Path(config["run"]).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "contract.json").write_text(json.dumps(config, indent=2) + "\n")
        self.port = StationPort()
        self.coordinator = IsaacCoordinator(workspace=self.root, config=ForgeConfig(), client=self.port,
                                            verifier=self, max_replans=config["max_rounds"])
        self.target = config["terminal"]
        self.acceptance = dict(config["scope"].get("acceptance", {}))
        self.progress = SubgoalProgress(config["subgoals"], self.target, config["job"], self.acceptance)
        self.checkpoint = None
        if "placement_rule" in config["scope"]:
            self.acceptance["vial_placement"] = config["scope"]["placement_rule"]
        self.offline = config["offline"]
        self.memory = StationMemory(experience_workspace(config), self.coordinator, offline=self.offline, plan=config["plan"],
                                    model=config["scope"].get("reflection_model") or config["scope"].get("model"))
        self.coordinator.set_experience(self.memory)
        self.session = uuid4().hex
        self.history = self.memory.context_for(self.session, config["instruction"])
        self.initial_lessons = self.history["lessons"]
        if config.get("knowledge") and config["scope"]["workflow"] in {"green-transfer", "box-replacement"}:
            from astra_e2e.oversight.knowledge import lookup

            rows = lookup(config["knowledge"], {"station": "automatic_sorting_station", "development_only": True,
                                                 "loaded_vials": 100})
            self.history["station_procedures"] = [
                {**{key: row["entry"][key] for key in ("id", "problem", "applicability", "limitations", "procedure")},
                 "status": row["status"], "negative_results": row["entry"]["negative_results"], "record": row["path"]}
                for row in rows
            ]
        self.task = self.coordinator.create_task(
            task_description=config["instruction"], origin_session_key=self.session,
            verification=TaskVerificationContract(mode="recovery", goal=config["instruction"],
                success_criteria=[f"Reach station phase {self.target} with a verified native skill receipt."],
                constraints=[CONSTRAINT]),
        )
        self.pending = None
        self.selected_sequence = 0
        self.receipt = {}
        self.replan = False
        self.replan_reason = None
        self.finishing = False
        self.error = ""

    def event(self, event, **fields):
        with (self.root / "decisions.jsonl").open("a") as journal:
            print(json.dumps({"event": event, **fields}, allow_nan=False), file=journal)

    async def prepare(self, observation, offered, phase):
        if self.pending or self.port.tools or self.task.terminal:
            raise ValueError("Cannot select another skill before the previous admission is settled.")
        self.port.capture(observation, self.root)
        if not offered or any(tool["parameters"]["properties"]["observation_id"]["enum"]
                              != [observation["state"]["observation_id"]] for tool in offered):
            raise ValueError("The station offer must refer to the current observation.")
        view = self.progress.view(observation["state"], phase, self.port.sequence)
        self.checkpoint = self.progress.inspect(phase, view, [tool["name"] for tool in offered])
        self.history["lessons"] = self.memory.checkpoint_lessons(
            self.task.task_description, self.checkpoint, self.receipt, self.initial_lessons)
        cases = self.memory.matching_cases(phase, self.checkpoint["problem"], self.progress.job)
        guidance = {"current_phase": phase, "acceptance": self.acceptance, "last_receipt": self.receipt,
                    **self.history, "checkpoint": self.checkpoint, "short_term": self.progress.steps,
                    "relevant_cases": cases}
        if cases:
            outcomes = {case["episode_id"]: case["task_verdict"] for case in cases}
            guidance["previous_episodes"] = [{"episode_id": key, "outcome": verdict}
                                            for key, verdict in outcomes.items()]
        self.recalled_episodes = [case["episode_id"] for case in guidance["previous_episodes"]]
        self.recalled_cases = [{"episode_id": case["episode_id"], "subgoal": phase, "problem": case["problem"]}
                               for case in cases]
        if self.progress.steps and self.checkpoint["state"] in {"regressed", "stalled"}:
            self.replan = True
            self.replan_reason = ("no_progress_after_reobserve" if self.checkpoint["state"] == "stalled"
                                  else self.checkpoint["problem"])
        if self.replan:
            if self.port.sequence <= self.selected_sequence:
                raise ValueError("Recovery requires a fresh station observation.")
            self.task = await self.coordinator.finalize_task(self.task.task_id)
            if self.task.status != AgentTaskStatus.AWAITING_REPLAN:
                raise ValueError(f"PhyAgentOS stopped recovery with status {self.task.status}.")
            guidance["replan_reason"] = self.task.verdict.reason
        self.port.tools = [tool for tool in offered if tool["name"] in self.checkpoint["available"]]
        self.selected_sequence = self.port.sequence
        return guidance

    async def admit(self, name, arguments, assessment):
        if self.pending or not self.port.tools:
            raise ValueError("A skill admission requires an unused offer.")
        check_call(ToolCall(name, arguments), self.port.tools)
        if self.replan:
            self.task = self.coordinator.begin_revision(self.task.task_id, reason=f"{self.replan_reason}. {assessment}")
            self.replan = False
        self.memory.record_tool(self.session, name, arguments)
        response = await self.coordinator.start_action(self.task.task_id, name, arguments)
        self.pending = response["data"]["invocation_id"]
        self.assessment = None if self.offline else assessment
        offered = [tool["name"] for tool in self.port.tools]
        self.port.tools = ()
        self.event("decision", revision=self.task.active_revision_id, invocation=self.pending, skill=name,
                   arguments=arguments, assessment=assessment, observation=self.port.sequence, offered=offered,
                   checkpoint=self.checkpoint, relevant_cases=self.recalled_cases,
                   previous_episodes=self.recalled_episodes,
                   lessons=[lesson["lesson_id"] for lesson in self.history["lessons"]],
                   station_procedures=[row["record"] for row in self.history.get("station_procedures", [])])
        return self.pending

    def result(self, invocation, result, phase, observation=None):
        if not self.pending or invocation != self.pending:
            raise ValueError("Result does not belong to the pending station invocation.")
        expected = self.coordinator.require_action_invocation(self.task.task_id, invocation)
        if expected.tool_id != result["skill"]:
            raise ValueError("Result names a different station skill.")
        if observation is not None:
            if observation["state"]["observation_id"] != result["details"].get("observation_id"):
                raise ValueError("Result and measured observation IDs differ.")
            self.port.capture(observation, self.root)
        measured_after = observation is not None and self.port.sequence > self.selected_sequence
        self.receipt = {**result, "phase": phase, "after_observation": self.port.sequence if measured_after else None}
        status = result["status"]
        execution = "succeeded" if status in {"verified", "observed"} else "failed"
        self.coordinator.observe_action(self.task.task_id, invocation, {"data": {
            "phase": execution, "result": self.receipt,
        }})
        after = (self.progress.view(observation["state"], self.checkpoint["subgoal"], self.port.sequence)
                 if measured_after else None)
        step = self.progress.record(self.checkpoint, result["skill"], self.receipt, after, self.task.active_revision_id,
                                    self.assessment)
        self.event("receipt", invocation=invocation, progress=step, **self.receipt)
        self.pending = None
        visual_review = result["skill"] == "reobserve" and self.checkpoint["state"] == "ready" and status == "observed"
        self.replan = status in RECOVERABLE or visual_review
        self.replan_reason = (step["problem"] or status) if self.replan else None
        return {}

    async def verify_agent_task(self, task, **kwargs):
        receipt = self.receipt
        status = receipt.get("status")
        proof = task.evidence_bundle_ref
        evidence = json.loads((self.root / proof).read_text())
        refs = [proof, task.execution_records[-1].record_id]
        details = receipt.get("details", {})
        reason = str(details.get("reason") or details.get("cause") or status)
        if status in {"verification_failed", "verification_inconclusive"} and "target" in details:
            target = details["target"]
            reason = (f"Placement unverified. Gripper held={details.get('held')}, source={details.get('source_state')}, "
                      f"target={target.get('state')}, vial in opening={target.get('vial_in_opening')}, "
                      f"stable={target.get('top_stable')}, simulation confirmation="
                      f"{details.get('simulation_placement_confirmed')}.")
        if self.error:
            verdict, reason = "inconclusive", self.error
        elif status == "verification_inconclusive":
            verdict = "inconclusive"
        elif self.replan and not self.finishing:
            verdict = "replan_required"
            reason = self.replan_reason or reason
        elif receipt.get("phase") == self.target and status == "verified":
            fresh = (evidence["quality"]["complete"] and receipt.get("after_observation") == self.port.sequence
                     and details.get("observation_id") == self.port.snapshot.state.payload["observation_id"])
            if not fresh:
                verdict, reason = "inconclusive", "No fresh post-action observation supports this terminal receipt."
            elif self.progress.verified != self.progress.plan:
                verdict, reason = "inconclusive", "The terminal receipt lacks measured confirmation of the contracted subgoals."
            else:
                verdict, reason = "success", "The local controller reached the contracted phase with fresh measured evidence."
        else:
            verdict = "failure"
        criterion = task.verification.success_criteria[0]
        state = {"success": "satisfied", "inconclusive": "unknown"}.get(verdict, "unsatisfied")
        reason = f"{receipt.get('skill', 'station')}: {reason}"
        recovery = RecoveryContext(unmet_criteria=[criterion], preserved_constraints=[CONSTRAINT],
                                   guidance="Inspect the fresh observation and select only a currently offered skill.")
        decision = VerificationVerdict(verdict=verdict, criteria=[CriterionVerdict(
            criterion=criterion, status=state, evidence_refs=refs)], evidence_refs=refs, reason=reason,
            lesson=CONSTRAINT, recovery_context=recovery if verdict == "replan_required" else None)
        return decision, None, VerificationAttempt(attempt_id="verify_" + uuid4().hex, verdict=verdict)

    async def finish(self, phase, error=""):
        self.finishing, self.error = True, error
        if self.pending:
            action = self.coordinator.require_action_invocation(self.task.task_id, self.pending)
            self.coordinator.observe_action(self.task.task_id, self.pending, {"data": {"phase": "unknown"}})
            self.error = error or "Station disconnected before returning a native result."
            self.receipt = {"skill": action.tool_id, "status": "execution_unknown", "details": {"reason": self.error},
                            "phase": phase, "after_observation": None}
            step = self.progress.record(self.checkpoint, action.tool_id, self.receipt, None,
                                        self.task.active_revision_id, self.assessment)
            self.event("receipt", invocation=self.pending, progress=step, **self.receipt)
            self.pending = None
        elif error:
            self.event("interruption", phase=phase, reason=error, verified_subgoals=list(self.progress.verified),
                       last_observation=self.port.sequence or None)
        task = self.coordinator.get_task(self.task.task_id)
        if not task.terminal:
            if not task.execution_records:
                task = await self.coordinator.cancel_task(task.task_id, reason=error or "No admitted skill.")
            elif task.status == AgentTaskStatus.AWAITING_REPLAN:
                task = await self.coordinator.cancel_task(task.task_id, reason=error or "Recovery was interrupted.")
            else:
                if phase != self.receipt.get("phase"):
                    self.error = error or f"Controller ended in phase {phase}."
                task = await self.coordinator.finalize_task(task.task_id)
        (self.root / "task.json").write_text(task.model_dump_json(indent=2) + "\n")
        try:
            episode = self.memory.store.get_episode_by_root(task.task_id)
        except KeyError:
            episode = None
        summary = {"framework": "PhyAgentOS-ai 1.2.0", "task_id": task.task_id, "status": task.status.value,
                   "terminal_phase": phase, "requested_phase": self.target, "revision_count": len(task.revisions),
                   "episode_id": episode.episode_id if episode else None,
                   "episode_processing": episode.processing_status if episode else None, "reflection": "pending",
                   "experience_store": str(self.memory.store.path), "decision_mode": "offline" if self.offline else "model",
                   "verified_subgoals": list(self.progress.verified), "experience_cases": 0, "real_validation": "pending"}
        if self.memory.analyzer is not None:
            summary["reflection_model"] = self.memory.analyzer.model
        def save():
            draft = self.root / "summary.tmp"
            draft.write_text(json.dumps(summary, indent=2) + "\n")
            draft.replace(self.root / "summary.json")

        save()
        if episode is None:
            summary["reflection"] = "no_episode"
        else:
            cases = self.memory.remember_cases(episode, self.progress, self.root)
            (self.root / "experience_cases.json").write_text(json.dumps(cases, indent=2) + "\n")
            summary["experience_cases"] = len(cases)
            try:
                summary["reflection"] = await self.memory.reflect(task.task_id)
                summary["episode_processing"] = self.memory.store.get_episode_by_root(task.task_id).processing_status
                summary["reflection_job"] = self.memory.reflection_job(task.task_id)
            except Exception as exc:
                summary.update(reflection="error", reflection_error=type(exc).__name__)
        save()
        return summary
