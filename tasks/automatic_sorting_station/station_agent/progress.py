"""Task-local checkpoint observations and experience for the station skill planner."""

from station_skills import Phase


def subgoal_plan(start, terminal, *, transfer_only):
    sequence = [p.value for p in Phase if p not in {Phase.DONE, Phase.PAUSED}]
    if transfer_only:
        sequence = sequence[:2]
    end = len(sequence) if terminal == Phase.DONE.value else sequence.index(terminal)
    return sequence[sequence.index(start):end]


def observed_facts(state, phase, job, acceptance):
    """Categorical sensor readings. A new frame ID or a noisy coordinate is not progress."""
    facts = {"held": state.get("held")}
    if phase in {"pick_vial", "place_vial", "close_lid"}:
        slots = state.get("slots", {})
        source = slots.get(job.get("source_slot"), {})
        target = slots.get(job.get("target_slot"), {})
        facts.update(source=source.get("state"), target=target.get("state"),
                     in_opening=target.get("vial_in_opening"), stable_rim=target.get("top_stable"),
                     clearance=state.get("retry_alignment_clear"))
    if phase not in {"pick_vial", "place_vial"}:
        facts["dock_empty"] = state.get("dock_empty")
        for role in ("old_box", "new_box"):
            box = state.get("boxes", {}).get(job.get(role), {})
            angle = box.get("lid_deg")
            lid = None
            if box.get("lid_stable") and angle is not None and {"lid_closed_deg", "lid_open_deg"} <= acceptance.keys():
                if abs(angle) <= acceptance["lid_closed_deg"]:
                    lid = "closed"
                elif angle >= acceptance["lid_open_deg"]:
                    lid = "open"
                else:
                    lid = "intermediate"
            facts[role] = box.get("location")
            facts[role + "_stable"] = box.get("stable")
            facts[role + "_lid"] = lid
            if phase == "open_lid":
                contents = box.get("occupied_slots")
                facts[role + "_occupied_slots"] = sorted(contents) if contents is not None else None
    return facts


def observed_regression(phase, facts, verified, job):
    if phase == "place_vial" and "pick_vial" in verified:
        if facts["held"] is False:
            return "vial_no_longer_held"
        if facts["source"] == "occupied":
            return "source_reoccupied"
    if phase == "close_lid" and "place_vial" in verified:
        if facts["target"] == "empty" or facts["in_opening"] is False:
            return "vial_no_longer_in_target"
    if phase == "remove_old_box" and "close_lid" in verified and facts["old_box_lid"] == "open":
        return "old_lid_reopened"
    if phase == "install_new_box" and "remove_old_box" in verified and facts["old_box"] == job["dock"]:
        return "old_box_back_in_dock"
    if phase == "open_lid" and "install_new_box" in verified and facts["new_box"] == job["table"]:
        return "new_box_no_longer_docked"
    return None


class SubgoalProgress:
    def __init__(self, plan, terminal, job, acceptance):
        self.plan = plan
        self.terminal = terminal
        self.job = job
        self.acceptance = acceptance
        self.verified = []
        self.steps = []

    def view(self, state, phase, sequence):
        return {"observation_id": state["observation_id"], "sequence": sequence,
                "facts": observed_facts(state, phase, self.job, self.acceptance)}

    def inspect(self, phase, view, offered):
        previous = self.steps[-1] if self.steps else None
        same_goal = previous is not None and previous["subgoal"] == phase
        motion = [name for name in offered if name not in {"pause", "reobserve"}]
        facts = view["facts"]
        regression = observed_regression(phase, facts, self.verified, self.job)
        problem = regression or (previous.get("problem") if same_goal else None)
        remaining = self.plan[len(self.verified):]
        if remaining[:1] != [phase]:
            status, problem = "needs_observation", "missing_verified_subgoal"
        elif regression:
            status = "regressed"
        elif motion:
            status = "ready"
        else:
            status, problem = "needs_observation", problem or "precondition_unconfirmed"
        reviewed = (same_goal and previous["action"] == "reobserve" and previous["status"] == "observed"
                    and previous["after"] is not None)
        unchanged_review = reviewed and facts == previous["after"]["facts"] == previous["before"]["facts"]
        if unchanged_review and status != "ready":
            status = "stalled"
        allowed = list(offered)
        if status == "stalled":
            allowed = [name for name in offered if name == "pause"]
        elif status != "ready":
            allowed = [name for name in offered if name in {"reobserve", "pause"}]
        elif unchanged_review or (reviewed and view["observation_id"] == previous["after"]["observation_id"]):
            allowed = [name for name in offered if name != "reobserve"]
        if not allowed:
            raise ValueError("No locally offered checkpoint response.")
        return {"subgoal": phase, "verified": list(self.verified), "remaining": remaining,
                "state": status, "problem": problem, "available": allowed, "current": view,
                "previous_view": previous["before"]["observation_id"] if previous else None}

    def record(self, checkpoint, action, result, after, revision, assessment):
        phase = checkpoint["subgoal"]
        status = result["status"]
        details = result["details"]
        problem = checkpoint["problem"]
        if status not in {"verified", "observed"}:
            problem = details.get("cause") or problem or details.get("reason") or status
        elif action == "reobserve" and not problem:
            problem = "visual_review_requested" if checkpoint["state"] == "ready" else "precondition_unconfirmed"
        remaining = self.plan[len(self.verified):] + [self.terminal]
        expected_skill = "move_box_bimanual" if phase in {Phase.REMOVE.value, Phase.INSTALL.value} else phase
        advances = (status == "verified" and after is not None and remaining[:2] == [phase, result["phase"]]
                    and action == expected_skill)
        if advances:
            self.verified.append(phase)
        signals = {key: details[key] for key in ("reason", "cause", "held_after_retreat", "j2_slope_a_s",
                   "jaw_force_change_n", "retry_alignment_clear") if key in details}
        step = {"subgoal": phase, "action": action, "status": status, "checkpoint": checkpoint["state"],
                "before": checkpoint["current"], "after": after, "problem": problem, "signals": signals,
                "advanced": advances, "revision": revision}
        if assessment:
            step["planner_assessment"] = assessment
        self.steps.append(step)
        return step

    def cases(self, episode, run_dir):
        for phase in dict.fromkeys(step["subgoal"] for step in self.steps):
            steps = [s for s in self.steps if s["subgoal"] == phase]
            problems = list(dict.fromkeys(s["problem"] for s in steps if s["problem"]))
            resolved = steps[-1]["advanced"]
            outcome = ("recovered" if problems else "verified") if resolved else steps[-1]["status"]
            if resolved and problems and set(problems) <= {"visual_review_requested", "precondition_unconfirmed"}:
                outcome = "verified_after_review"
            if not resolved and outcome in {"verified", "observed"}:
                outcome = "unconfirmed"
            for problem in problems or [None]:
                first = next(i for i, step in enumerate(steps) if step["problem"] == problem)
                final_view = steps[-1]["after"]
                yield {"episode_id": episode.episode_id, "task_id": episode.root_task_id, "subgoal": phase,
                       "problem": problem, "outcome": outcome, "task_verdict": episode.outcome.final_verdict,
                       "job": self.job, "actions": [s["action"] for s in steps],
                       "when_observed": steps[first]["before"]["facts"],
                       "subsequent_actions": [s["action"] for s in steps[first + 1:]] if problem else [],
                       "last_observed": final_view["facts"] if final_view else None,
                       "evidence": [{"before": s["before"]["sequence"], "after": s["after"]["sequence"] if s["after"] else None,
                                     "status": s["status"], "signals": s["signals"]} for s in steps],
                       "journal": str(run_dir / "decisions.jsonl")}
