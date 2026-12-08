"""Ask the configured Responses VLM to choose recovery actions on a recorded native obstruction."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import sys

from responses_selector import ResponsesSelector
from station_skills import Acceptance, Box, Job, Observation, Phase, Result, Slot, StationController

source = Path(sys.argv[1]).resolve()
dest = Path(__file__).parent
config = json.loads((source / "contract.json").read_text())
rows = [json.loads(line) for line in (source / "decisions.jsonl").read_text().splitlines()]
events = iter(rows)
for row in events:
    if row.get("status") == "obstructed":
        previous = row
        break
else:
    raise ValueError("A measured obstruction is required.")
planner = ResponsesSelector(model=os.environ["STATION_REPLAY_MODEL"], deadline_s=50)
gate = StationController(None, Job("Rack_A/F1", "Rack_B/H2", config["instruction"], transfer_only=True),
                         Acceptance(**config["scope"]["acceptance"]))
gate.phase, gate.obstruction = Phase.PLACE, True
doc = {"type": "recorded_observations_model_replay", "model": planner.model, "source": str(source),
       "backend": "llama.cpp b12898, CPU", "weights_revision": "52d6c8ffea26cc873ac5ad116f8631268d7eb503",
       "real_validation": "pending", "motion_dispatched": False, "decisions": []}
try:
    for original, receipt in zip(events, events):
        bundle = source / "observations" / f"{original['observation']:05d}"
        frame = json.loads((bundle / "state.json").read_text())
        state = frame["state"].copy()
        state["slots"] = {k: Slot(**v) for k,v in state["slots"].items()}
        state["boxes"] = {k: Box(**v) for k,v in state["boxes"].items()}
        images = tuple((bundle / (k + ".jpg")).read_bytes() for k in frame["frames"])
        assert [hashlib.sha256(v).hexdigest() for v in images] == list(frame["frames"].values())
        observation = Observation(**state, captured_at=frame["captured_at"], frames_jpeg=images)
        offered = gate.offered(observation)
        guidance = {"current_phase": gate.phase.value, "last_receipt": previous,
                    "acceptance": config["scope"]["acceptance"]}
        if previous["status"] == "obstructed":
            guidance["replan_reason"] = previous["details"]["cause"]
        call = planner.select(gate.job.instruction, observation, offered, guidance=guidance)
        doc["decisions"].append({"observation": observation.observation_id,
            "frame_sha256": frame["frames"], "offered": [t["name"] for t in offered], "model_call": asdict(call),
            "assessment": planner.assessment, "previous_receipt": previous["status"]})
        if call.name != original["skill"]:
            break
        planner.result(Result(receipt["status"], receipt["skill"], receipt["details"]))
        previous = receipt
except Exception as exc:
    doc["error"] = str(exc)
    raise
finally:
    (dest / "report.json").write_text(json.dumps(doc, indent=2) + "\n")
