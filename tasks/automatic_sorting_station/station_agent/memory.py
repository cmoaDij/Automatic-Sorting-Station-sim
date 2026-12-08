"""Use PhyAgentOS episodes, scoped lessons and reflection jobs across station runs."""

import asyncio
from contextvars import ContextVar
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

from PhyAgentOS.agent.experience.analyzer import (
    EVOLUTION_PROMPT, LESSON_SYNTHESIS_PROMPT, LESSON_VALIDATION_PROMPT, ModelExperienceAnalyzer,
)
from PhyAgentOS.agent.experience.coordinator import ExperienceCoordinator
from PhyAgentOS.agent.experience.contracts import (
    ExperienceAssessment, LessonAbstractionValidation, LessonProposal, TaskEpisode,
)


SKILL = "sorting-station"
REFLECTION_TIMEOUT_S = 180.0
REFLECTION_TYPES = {EVOLUTION_PROMPT: ExperienceAssessment, LESSON_SYNTHESIS_PROMPT: LessonProposal,
                    LESSON_VALIDATION_PROMPT: LessonAbstractionValidation}
_reflection_facts = ContextVar("station_reflection_facts", default=None)


def experience_workspace(config):
    scope = sha256(json.dumps(config["scope"], sort_keys=True, allow_nan=False).encode()).hexdigest()
    return Path(config["memory"]).resolve() / ("offline" if config["offline"] else "model") / scope


def recorded_condition(condition, facts):
    """Compare a learned when_observed clause with the actual typed checkpoint fields."""
    label, colon, field_list = condition.partition(":")
    if not colon or label.strip() != "when_observed":
        return None
    matched = True
    for field in field_list.split(","):
        name, equals, value = field.strip().partition("=")
        name = name.strip()
        if not equals or name not in facts or not value.strip():
            return None
        measured = facts[name] if isinstance(facts[name], str) else json.dumps(facts[name])
        matched = matched and measured == value.strip()
    return matched


def uses_recorded_facts(lesson):
    conditions = (*lesson.applies_when, *lesson.does_not_apply_when)
    return any(condition.partition(":")[0].strip() == "when_observed" for condition in conditions)


def bind_failure_observations(schema):
    """Express the upstream eligibility and normalization validators in the model's schema."""
    definitions = schema["$defs"]
    proposal = definitions["FailureObservationProposal"]
    eligibility = definitions["LessonEligibility"]
    reasons = eligibility["properties"]["reason"]["enum"]
    variants = []
    for related in (True, False):
        decisions = ["related"] if related else ["unrelated", "uncertain"]
        allowed_reasons = ["workflow_related"] if related else [r for r in reasons if r != "workflow_related"]
        fields = {**eligibility["properties"], "decision": {"enum": decisions}, "reason": {"enum": allowed_reasons}}
        properties = {**proposal["properties"], "eligibility": {**eligibility, "properties": fields}}
        required = list(proposal["required"])
        if related:
            for key in ("workflow_key", "pattern_key", "pattern_summary", "recovery_principle"):
                string = next(t for t in properties[key]["anyOf"] if t["type"] == "string")
                properties[key] = {**string, "minLength": 1}
                required.append(key)
            for key in ("applies_when", "does_not_apply_when"):
                properties[key] = {**properties[key], "minItems": 1}
                required.append(key)
        variants.append({**proposal, "properties": properties, "required": required})
    definitions["FailureObservationProposal"] = {"anyOf": variants}


class StationExperienceAnalyzer(ModelExperienceAnalyzer):
    """Bind each concurrent reflection to the native verdict and revision history."""

    async def assess(self, episode, **context):
        facts = episode.outcome
        if facts.successful:
            label = "mixed" if facts.has_failed_attempt else "success"
        else:
            label = "failure" if facts.learnable else "ignored"
        cases = self.station_cases(episode.episode_id) if getattr(self, "station_cases", None) else []
        token = _reflection_facts.set((label, episode.primary_skill, cases))
        try:
            assessment = await super().assess(episode, **context)
            if assessment.outcome != label:
                raise ValueError("The reflection disagrees with the verified task history.")
            return assessment
        finally:
            _reflection_facts.reset(token)


class ReflectionProvider:
    """Use the same Responses connection as the station for the upstream text analyzer."""

    def __init__(self, plan):
        from responses_selector import ResponsesSelector

        client = None
        if not plan and (endpoint := os.environ.get("STATION_REFLECTION_BASE_URL")):
            from openai import OpenAI

            key = os.environ.get("STATION_REFLECTION_API_KEY")
            if not key:
                raise ValueError("Set STATION_REFLECTION_API_KEY for the separate reflection endpoint.")
            client = OpenAI(base_url=endpoint, api_key=key, timeout=REFLECTION_TIMEOUT_S, max_retries=0)
        self.connection = ResponsesSelector(client, chatgpt_plan=Path(plan) if plan else None, deadline_s=REFLECTION_TIMEOUT_S)
        self.lesson_store = None

    def lesson_request(self, request, contract, schema):
        payload = json.loads(request["input"][-1]["content"])
        cluster = payload["cluster"]
        scope = {key: cluster[key] for key in ("skill_name", "workflow_key", "canonical_pattern")}
        fields = ("pattern_summary", "applies_when", "does_not_apply_when", "recovery_principle")
        sources = [{key: observation[key] for key in fields} for observation in payload["normalized_observations"]]
        evidence = {"scope": scope, "normalized_observations": sources}
        if contract is LessonProposal:
            prior = self.lesson_store.list_lessons(status="active") if self.lesson_store is not None else []
            eligible = {lesson.lesson_id: lesson.recommendation for lesson in prior
                        if lesson.skill_name == scope["skill_name"] and lesson.workflow_key == scope["workflow_key"]}
            evidence["eligible_prior_lessons"] = eligible
            properties = schema["properties"]
            for key in ("skill_name", "workflow_key"):
                properties[key] = {"enum": [scope[key]]}
                if key not in schema["required"]:
                    schema["required"].append(key)
            supersedes = properties["supersedes_lesson_ids"]
            if eligible:
                supersedes["items"] = {"type": "string", "enum": list(eligible)}
            else:
                supersedes["maxItems"] = 0
            request["instructions"] += (
                " Copy the scope's skill_name and workflow_key into the draft. Only name a superseded lesson"
                " from eligible_prior_lessons. Use an empty list when none applies."
                " Express the recovery principle as a condition for proceeding or withholding action."
                " Identify the observation that satisfies the condition. Avoid copying an action sequence."
            )
        else:
            draft = payload["lesson_draft"]
            evidence["lesson_draft"] = {key: draft[key] for key in
                                        ("applies_when", "does_not_apply_when", "failure_mode", "recommendation")}
            request["instructions"] += (
                " Audit every statement in lesson_draft. For contains_specific_answer, identify any concrete task"
                " answer or fixed action in that text. A conditional check describes what must be observed."
                " A fixed answer dictates a particular output or parameter regardless of that evidence."
                " The scope identifies the workflow for this audit."
                " Explain the flags in one sentence, quoting any offending detail. Express uncertainty in confidence."
            )
            properties = schema["properties"]
            properties["contains_specific_answer"]["description"] = (
                "True if the draft dictates a concrete answer or fixed action. False for a conditional evidence check alone."
            )
        request["input"] = [{"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}]

    async def chat_with_retry(self, *, messages, model, **settings):
        request = {
            "model": model, "instructions": messages[0]["content"], "input": messages[1:],
            "reasoning": {"effort": "medium"}, "store": False,
        }
        contract = REFLECTION_TYPES.get(messages[0]["content"])
        if contract is not None:
            schema = contract.model_json_schema()
            facts = _reflection_facts.get()
            if contract is ExperienceAssessment and facts:
                label, primary, cases = facts
                request["instructions"] += f" The verified episode classification is {label}. Explain that outcome."
                fields = schema["properties"]
                fields["outcome"]["enum"] = [label]
                if label in {"success", "ignored"}:
                    fields["failure_observations"]["maxItems"] = 0
                else:
                    bind_failure_observations(schema)
                    request["instructions"] += (
                        " A related observation requires workflow_related and both applicability lists."
                        " A different eligibility reason requires unrelated or uncertain."
                    )
                    if cases:
                        request["input"] = [*request["input"], {"role": "user", "content": json.dumps(
                            {"station_case_evidence": cases}, ensure_ascii=False)}]
                        request["instructions"] += (
                            " Use the recorded subgoal as the workflow key for a new station problem and the observed"
                            " cause as its hyphenated pattern key. Match a prior scoped cluster when the evidence agrees."
                            " Base recovery advice on the recorded actions and their observed outcome."
                        )
                if label in {"failure", "ignored"}:
                    fields["skill_candidate"] = {"type": "null"}
                if primary:
                    request["instructions"] += (
                        f" The existing primary skill is {primary}. A proposed change must update that skill."
                        " Leave the candidate null when the evidence supports no change."
                    )
                    candidate = schema["$defs"]["SkillWorkflowProposal"]["properties"]
                    candidate["operation"]["enum"] = ["update"]
                    candidate["skill_name"]["enum"] = [primary]
            elif contract in {LessonProposal, LessonAbstractionValidation}:
                self.lesson_request(request, contract, schema)
            if self.connection.oauth is None:
                request["text"] = {"format": {"type": "json_schema", "name": contract.__name__, "schema": schema}}
        response = await asyncio.to_thread(self.connection.create, request)
        return SimpleNamespace(content=response.output_text, finish_reason=(
            "stop" if response.status == "completed" else "error"
        ))


class StationMemory(ExperienceCoordinator):
    """Persist the native episode before processing jobs under a single reflection writer."""

    def __init__(self, root, coordinator, *, offline, plan, model):
        from responses_selector import MODEL

        skill = root / "skills" / SKILL / "SKILL.md"
        skill.parent.mkdir(parents=True, exist_ok=True)
        # Publish the baseline atomically. Later upstream skill revisions belong to the workspace.
        if not skill.exists():
            temporary = skill.with_suffix("." + uuid4().hex)
            temporary.write_bytes((Path(__file__).parent / "skills" / SKILL / "SKILL.md").read_bytes())
            try:
                skill.hardlink_to(temporary)
            except FileExistsError:
                pass
            finally:
                temporary.unlink()
        analyzer = None if offline else StationExperienceAnalyzer(provider=ReflectionProvider(plan), model=model or MODEL,
                                                                  timeout_s=REFLECTION_TIMEOUT_S)
        # Store initialization recovers interrupted upstream jobs. A different process may be reflecting now.
        self.lock_path = root / "reflection.lock"
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            super().__init__(workspace=root, analyzer=analyzer, task_coordinator=coordinator)
        if analyzer is not None:
            analyzer.provider.lesson_store = self.store
            analyzer.station_cases = self.episode_cases
        # Station-owned index points at native episodes in the same scoped database.
        with sqlite3.connect(self.store.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS station_subgoal_cases (
                       episode_id TEXT NOT NULL, subgoal TEXT NOT NULL, problem TEXT NOT NULL,
                       route TEXT NOT NULL, record_json TEXT NOT NULL,
                       PRIMARY KEY (episode_id, subgoal, problem))""")
            db.execute("CREATE INDEX IF NOT EXISTS station_case_query ON station_subgoal_cases(subgoal, problem, route)")
        self.processing = False

    def episode_cases(self, episode_id):
        with sqlite3.connect(self.store.path) as db:
            rows = db.execute("SELECT record_json FROM station_subgoal_cases WHERE episode_id = ? AND problem != ''",
                              (episode_id,)).fetchall()
        fields = ("subgoal", "problem", "outcome", "when_observed", "subsequent_actions", "last_observed")
        cases = [json.loads(record) for (record,) in rows]
        return [{k: case[k] for k in fields} for case in cases]

    def _schedule_job(self, root_task_id):
        # start() picks up persisted jobs, including interrupted runs, under the lock below.
        if self.processing:
            super()._schedule_job(root_task_id)

    def context_for(self, session_key, instruction):
        self.begin_turn(session_key, instruction)
        activation, workflow, lessons = self.activation.activate(session_key=session_key, name=SKILL, role="primary")
        self.skill_version = activation.skill_version
        # The upstream store exposes lookup by root ID, but no scoped recent-episode iterator.
        with sqlite3.connect(self.store.path) as db:
            rows = db.execute("SELECT record_json FROM episodes ORDER BY created_at DESC LIMIT 5").fetchall()
        cases = []
        for (record,) in rows:
            episode = TaskEpisode.model_validate_json(record)
            cases.append({
                "episode_id": episode.episode_id, "outcome": episode.outcome.final_verdict,
                "steps": [{"skill": step.action_semantics, "status": step.execution_status,
                           "verdict": step.semantic_verdict, "reason": step.reason}
                          for step in episode.outcome.lineage],
            })
        return {"workflow": workflow, "lessons": [lesson.model_dump(mode="json") for lesson in lessons
                                                  if not uses_recorded_facts(lesson)],
                "previous_episodes": cases}

    def checkpoint_lessons(self, instruction, checkpoint, receipt, initial):
        facts = checkpoint["current"]["facts"]
        if checkpoint["subgoal"] != "place_vial" or receipt.get("status") != "obstructed":
            return initial
        if facts.get("held") is not True or receipt.get("details", {}).get("held_after_retreat") is not True:
            return initial
        query = instruction + " Placement was interrupted by an obstruction. The payload is still held after retreat."
        lexical = {lesson.lesson_id: lesson for lesson in
                   self.activation.relevant_lessons(SKILL, query, skill_version=self.skill_version)}
        exact = []
        for lesson in self.store.list_lessons(skill_name=SKILL, status="active"):
            if not uses_recorded_facts(lesson):
                continue
            # Token overlap loses the distinction between held=true and held=false.
            lexical.pop(lesson.lesson_id, None)
            applies = [recorded_condition(condition, facts) for condition in lesson.applies_when]
            excludes = [recorded_condition(condition, facts) for condition in lesson.does_not_apply_when]
            if not applies or not excludes or None in applies + excludes:
                continue
            if not all(applies) or any(excludes):
                continue
            if self.skill_version and lesson.skill_version_spec not in {self.skill_version, f"=={self.skill_version}"}:
                continue
            cluster = self.store.get_cluster(lesson.cluster_id) if lesson.cluster_id else None
            cause = receipt.get("details", {}).get("cause")
            if cluster and cause and cluster.pattern_key == cause.replace("_", "-"):
                exact.append(lesson)
        matches = [*exact, *lexical.values()][:self.activation.max_lessons_per_skill]
        return [lesson.model_dump(mode="json") for lesson in matches]

    def remember_cases(self, episode, progress, run_dir):
        cases = list(progress.cases(episode, run_dir))
        with sqlite3.connect(self.store.path) as db:
            db.executemany("""INSERT INTO station_subgoal_cases (episode_id, subgoal, problem, route, record_json)
                              VALUES (?, ?, ?, ?, ?)
                              ON CONFLICT(episode_id, subgoal, problem) DO NOTHING""",
                           [(episode.episode_id, case["subgoal"], case["problem"] or "",
                             json.dumps(case["job"], sort_keys=True), json.dumps(case, allow_nan=False))
                            for case in cases])
        return cases

    def matching_cases(self, subgoal, problem, job):
        with sqlite3.connect(self.store.path) as db:
            rows = db.execute("""
                SELECT c.record_json FROM station_subgoal_cases AS c
                JOIN episodes AS e ON e.episode_id = c.episode_id
                WHERE c.subgoal = ?
                ORDER BY (c.problem = ?) DESC, (c.route = ?) DESC, e.created_at DESC, c.episode_id, c.problem
                LIMIT 5""", (subgoal, problem or "", json.dumps(job, sort_keys=True))).fetchall()
        return [json.loads(record) for record, in rows]

    async def reflect(self, task_id, *, retry_failed=False):
        if self.analyzer is None:
            return "offline_episode_only"
        with self.lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "queued"
            self.processing = True
            try:
                if retry_failed:
                    job = self.reflection_job(task_id)
                    if not job or job["status"] == "completed":
                        return job["status"] if job else "no_job"
                    if job["status"] == "failed":
                        self.store.record_event("station_reflection_retry", task_id, job)
                        self.store.fail_job(task_id, "Retry after station reflection correction", retry=True)
                    self._schedule_job(task_id)
                else:
                    await self.start()
                    # Upstream startup scans the queue once. A reused worker can receive another episode.
                    self._schedule_job(task_id)
                while self._tasks or self._cluster_tasks:
                    jobs = [*self._tasks.values(), *self._cluster_tasks.values()]
                    await asyncio.gather(*jobs, return_exceptions=True)
                    await asyncio.sleep(0)
            finally:
                self.stop()
                self.processing = False
        job = self.reflection_job(task_id)
        return job["status"] if job else "no_job"

    def reflection_job(self, task_id):
        with sqlite3.connect(self.store.path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT status, attempts, last_error FROM evolution_jobs WHERE root_task_id = ?",
                             (task_id,)).fetchone()
        return dict(row) if row else None
