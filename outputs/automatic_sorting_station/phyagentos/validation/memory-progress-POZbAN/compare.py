"""Compare both planners against the same prescribed post-pick sensor changes. No robot motion."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from station_skills import Phase
from test_phyagentos import CameraFixture, decisions, setup_agent
from test_station_skills import FirstOffered, controller

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
root = parser.parse_args().output.resolve()
root.mkdir(parents=True, exist_ok=True)
out = root / "controls"
out.mkdir(exist_ok=False)
results = []
for change in ("ordinary", "lost_grip", "source_reoccupied"):
    for name in ("controller_only", "checkpoint_agent"):
        if name == "controller_only":
            gate = controller(CameraFixture(), transfer_only=True)
            events = []
            gate.event = lambda event, fields: events.append({"event": event, **fields})
        else:
            gate, agent, summary = setup_agent(out, change, scope=change)
        observe = gate.station.observe
        def views(phase, **kw):
            view = observe(phase, **kw)
            if phase is Phase.PLACE and change == "lost_grip":
                return replace(view, held=False)
            if phase is Phase.PLACE and change == "source_reoccupied":
                slots = dict(view.slots)
                src = gate.job.source_slot
                slots[src] = replace(slots[src], state="occupied")
                return replace(view, slots=slots)
            return view
        gate.station.observe = views
        if name == "controller_only":
            terminal = gate.run(FirstOffered())
            calls = [e["name"] for e in events if e["event"] == "call"]
            checkpoints = []
        else:
            with agent:
                terminal = gate.run(agent)
            choices = [e for e in decisions(out / change) if e["event"] == "decision"]
            calls = [e["skill"] for e in choices]
            checkpoints = [e["checkpoint"]["state"] for e in choices]
        results.append({"condition":change, "planner":name, "terminal":terminal.value,
                        "motion_calls":gate.station.moves, "reobservations":calls.count("reobserve"),
                        "calls":calls, "checkpoints":checkpoints, "placement_record":bool(gate.placement)})
(root / "control_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
for r in results:
    print(r["condition"], r["planner"], r["terminal"], r["motion_calls"], r["reobservations"])
assert all(r["placement_record"] == (r["condition"] == "ordinary") for r in results)
assert results[2]["reobservations"] > results[3]["reobservations"] == 1
assert results[4]["motion_calls"] == ["pick_vial","place_vial"] and results[5]["motion_calls"] == ["pick_vial"]
