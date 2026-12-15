# M2 pickup and continuous RGB orders

Run from the leaf mujoco_sim directory with the existing registered M2 environment. This developer overlay leaves the original slim launchers unchanged. Use a fresh directory for every new series. Each forked CPU trial builds a new world with its own 55 s alarm and a parent watchdog. The survey uses the original wrist camera on GPU 0. No hardware or training commands are included.

The archived root is runs/pick_v2. The local delivery is outputs/m2_20261214_v2/pick. The archive source_v2 directory contains the first version of motion.py used for the 1,000 rows. The current run function also accepts an explicit motion subclass for paired controls. Source digests distinguish the revisions. The full grid uses the original cubic timing with six commands per 2 mm lift segment. The B derivative adds 25 µm of positive Y at launch on the facing branch only.

## Reproduction

```bash
source env.sh
work=$(mktemp -d -p runs pickup_repeat.XXXXXXXX)
mkdir "$work/delivery"
python -m vial_pick_v2.sweep "$work" --tips slim --workers 1 --rows 1 1
```

Inspect first grip, support, trace and warnings. The old four-command pilot is a negative control, with known stops at BE1 and BA1 in −Y. Its first eight nominal rows precede offsets. The original wrapper or sweep.py can run individual manifest ranges. Use motion.py for the six-command candidate. Inspect each batch before starting the next.

```bash
python -m vial_pick_v2.motion "$work/slow" --tips slim --samples 6 --workers 8 --rows 1 8
python -m vial_pick_v2.motion "$work/slow" --tips slim --samples 6 --workers 8 --rows 9 40
python -m vial_pick_v2.motion "$work/slow" --tips slim --samples 6 --workers 9 --rows 41 1000
python -m vial_pick_v2.collect "$work" "$work/delivery" slow
```

Use the exact phase order probe, pilot and expand with pulse.py. Probe includes the additional high-contact B/A4, so only 479 B cases remain after the pilot. Earlier rejected variants are gentle.py for the quintic, lead.py for the 45 µm test and pulse.py with 35 µm. Do not apply the B pulse to a quarter-turn pickup.

```bash
python -m vial_pick_v2.pulse "$work/pulse25" probe --tips slim --um 25 --workers 4
python -m vial_pick_v2.pulse "$work/pulse25" pilot --tips slim --um 25 --workers 8
python -m vial_pick_v2.pulse "$work/pulse25" expand --tips slim --um 25 --workers 10
python -m vial_pick_v2.design "$work" plan
python -m vial_pick_v2.motion "$work/stress" --tips slim --samples 6 --workers 2 --cases "$work/pilot.json"
```

Confirm intentional first faults on bounded repeats. Then use stress.json with the same command, run design.py with phase refine and run refine.json. Keep all three manifests in the same stress directory. compare.py produces additional matched points in fill and corrected. The two rib manifests select the previous straight asset only for their child processes. calibration.py uses the recorded reference view to generate a separate list of synthetic calibration errors. collect.py expects a parent containing the first control, plus an existing output directory. maps.py reads slow.csv and stress.csv. clips.py renders failed trials from state logs. The blue highlight in diagnostic videos never enters the controller.

## From a common view to release

On leaf, the detector version in runs/pick_v2/vision/grid.py is pinned independently of development. Its SHA-256 is d94562791f504307e4e2f1a53b81614e4d54caca241fe79b4386e17cf729bc1b. The same version is in the local pickup delivery. OpenCV 4.11 is available in the separate read-only bp interpreter. The RGB process sees five unmarked PNGs and the requested addresses. The scene name selects the reset, light and instruction through runs/rgb_eval_v2/SCENE/config.json. No score files are read. In-hand geometry and support remain privileged.

```bash
timeout -k 2 55 python -m vial_pick_v2.bridge "$work/first_order" centerAB --until pickup --tips slim --cv-python /opt/conda/envs/bp/bin/python
timeout -k 2 55 python -m vial_pick_v2.bridge "$work/orders/centerAB" centerAB --until place --tips slim --cv-python /opt/conda/envs/bp/bin/python
timeout -k 2 55 python -m vial_pick_v2.video "$work/orders/centerAB/result" "$work/centerAB.mp4"
```

The 16 scenes are listed in orders.csv. package.py audits this specific delivery, including the process logs, and preserves the source, reports and compact traces. The later residual experiment uses tail.json selected from adaptive fused occupied rows in rgb/score/cells.csv with max absolute axis error above 0.10 mm. Use motion.py with this manifest to repeat the original errors. For the B-only comparison use tail.py with a new output path two levels below the directory holding tail.json. All such probes keep the opposite center vacant.
