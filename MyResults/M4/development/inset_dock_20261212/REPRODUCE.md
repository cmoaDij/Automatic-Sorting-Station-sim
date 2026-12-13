# Reproduce the measured development pair

Use the checked project, Isaac Sim 5.1 and a supported GPU. The archived runner pins the experimental supported vial release to the 74-vial station. The public campaign runner rejects that experiment without its measurement code. Run from the repository root.

The [checked plan](inset.json) was built with the station Python environment, its native motion dependencies and USD. The planning stage is the earlier loaded stage at the authored pose, before any motion. The resulting plan preserves the old box route. A fresh output is required.

```bash
study=MyResults/M4/development/inset_dock_20261212
work=$(mktemp -d)
python tasks/automatic_sorting_station/m3_exchange_plan.py \
    --scene MyResults/M4/development/shoulder_dock_20261212/policy/exchange_station.usda \
    --loaded-spare-from MyResults/M3/rack_b_route.json \
    --center-spare --spare-pitch-deg 24 --shoulder inset --output "$work/inset.json"
cmp "$work/inset.json" "$study/inset.json"
```

The [seven path comparison](paths.json) checks all nodes against the independently planned [inset route](../spare_beam_20261212.opCO7x/mid.json). Commands are compared per segment before composing any live approach. The [short check](../spare_lip_center_20261212/README.md) verifies the suspended inset grip over the table. The staged release with the earlier raised pose remains separate.

```bash
fresh=$(bash "$study/reproduce.sh" prepare)
gpu=0
bash "$study/reproduce.sh" preflight "$fresh" "$gpu"
```

The preparation step verifies the source archive, actor weights, schedule, controller, plan and supporting evidence before extracting the runner into a private directory. The preflight limits a single rendered initial-state check to 58 seconds plus two seconds for shutdown. Inspect the fresh log. The launcher requires the original initial state digest and a ready verdict. For a new development comparison, run each role once. Both use the same arm controller for exchange. The script requests zero policy residuals.

```bash
bash "$study/reproduce.sh" policy "$fresh" "$gpu"
bash "$study/reproduce.sh" scripted "$fresh" "$gpu"
bash "$study/reproduce.sh" review "$fresh"
```

Each transaction keeps one continuous physical world through scan, monitored release, inventory, parking and exchange. Check the first terminal verdict, solver logs, native support traces, full inventory and observed motion. The review verifies the fresh scan, measured support sequence, matched reset, actor replay and exchange command binding. Contact history can differ despite identical measured reset digests. No sealed case or hardware is selected.
