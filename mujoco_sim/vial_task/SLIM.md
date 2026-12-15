# M2 slim finger insert

This experimental tool handles edge and corner cells on the two open M2 racks.
Use `--tips slim` to select the new fingers and matching approach. Omitting
the option retains the original tool and registered routes. The station XML,
collision masks, contact checks, support model, robot limits, drives and parked
arm remain unchanged. These are CPU MuJoCo 3.17.0 development results on a
fixed layout, with offline GPU rendering. No hardware or sealed evaluation ran.

## Run on leaf or in the Linux bundle

From `mujoco_sim/` with its environment installed, use a new output directory
for each order. The first command runs A/F5 to B/F6. The second records both
a corner pickup and a corner placement in one continuous trajectory.

```bash
source env.sh
./vial.sh --tips slim
./vial.sh --tips slim --source A/A1 --destination B/A1 --record
./vial.sh --tips slim --source B/K10 --destination A/F5 --until pickup
./vial.sh --tips slim --orders A/K1,B/K1 A/F5,B/A1 --workers 2
python -m unittest -v vial_task.test_slim
python -m vial_task.rollout runs/narrow_tips_ctQLzB4i/sampler --envs 56 --workers 14
```

Pass `tips="slim"` to `VialEnv` or `VialBatch` in Python. The seven action
channels remain six joint positions in radians and the total commanded
slide opening in metres. The 8.4 mm slide opening is distinct from the
12.50 mm outside span of the working ends. A recorded run stores the
tool name and asset digest. Physics replay verifies the geometry, recorded
commands and measured states. Old recordings without a tool name use stock.
Use `python -m vial_task.replay <run-directory>` for an offline video.

## Geometry and motion

The nominal outer-wall distance from the A/A1 axis is 6.5475 mm on each
exposed side. At 8.4 mm opening, the original rigid profile extends
8.32 mm to each side of the closing axis. With the insert it extends
6.25 mm. The new profile retains a nominal 0.2975 mm to the wall, with
the cap centered. The [cross sections](../runs/narrow_tips_ctQLzB4i/media/fingers.png)
use the compiled meshes at a plane 2 mm above the nominal pinch point.
The cap circle shows the maximum envelope.

The insert keeps the upper mount, both proximal collision hulls and the
two load-bearing sectors of each of the four curved pad banks. The pad
layer remains 0.85 mm thick. The new ribs back those sectors, extend to
19 mm above the pinch point and join the mount at 25.5 mm. The visible
ribs and bridge are the physical meshes. The fixed 7 degree bend about
the closing axis is canceled by the wrist at pickup. This leaves the
working fingers vertical and permits the arm to reach the rear cells.
The mass and inertia remain those of the original 25 g moving assembly
per side for a controlled experiment. Manufacturing dimensions, bending
stiffness and pad compliance need independent validation.

A slide command of 8.4 mm opens the grasp. The original 7.0 mm command
closes it. Engagement is 11 mm from the nominal cap top. At four corners
and F5, the lower of the two minimum pad loads was 0.22 to 0.26 N with
7 mm engagement and 2.38 to 2.42 N with 11 mm in the prototype tests.
Both depths completed support and release. The selected depth preserves
more load under the same control law. A straight narrow insert with an
inclined wrist still drove A/A1 into the wall on lift.

The controller starts at pregrasp 24 mm above the seated pinch point. It
lifts 36 mm, holds for 0.5 s and rises one more rack pitch. It screens both
ends of the short wrist approach against joint limits and open lids in
separate simulation data. The actual dynamic path still checks collisions
at every tick. With both ends constrained the arm arcs forward to Y = -160 mm
and turns 359.5 degrees in world yaw. The unwrapped turn avoids jumping
the last joint across its stop. It is a tool rotation, not a command for
one motor to exceed its range. The 0.5 degree offset on rack B leaves room
for alignment at column 1. The original nominal facing left just 0.04 degrees
to the last joint limit. The final insertion uses the measured shaft pose,
so the fingers can lean slightly while the shaft is brought upright.
Only robot commands drive the free vial after reset.

## Results on 2026-12-13

Every order starts from a fresh inventory of 199 free vials and one empty
destination. A pass includes lift, sustained opposed pad contact, transit,
floor reaction before release, opening, withdrawal, 20 final observations
with support, an empty source and all 199 vials supported. The existing
negative-separation check for dividers is still active.

| Fixed 720 Hz development set | Passed | Maximum final base error |
| --- | ---: | ---: |
| Each A source to B/F6 | 100/100 | 0.01485 mm |
| A/F5 to each B destination | 100/100 | 0.01335 mm |
| Matching cell on A and B | 100/100 | 0.01334 mm |
| Each B perimeter source to A/F5 | 36/36 | 0.00926 mm |
| All four A corners to all four B corners | 16/16 | 0.01120 mm |

The rows overlap. The five sets contain **345 distinct orders**. Each
completed without a solver warning. Three forward grids account for 297
unique pairs. The 36 reverse orders and 12 additional corner combinations
complete this development sample. This does not test every pair, randomized
racks, continuous sorting without resets, perception or real-robot execution.
No outside-wall contacts were excused. Across these orders the maximum
in-grasp drift was 0.6284 mm and the lowest pad load was 2.242 N. The
largest final XY displacement was 0.01485 mm (values rounded up for error).
Short turns took 8.11 to 12.01 simulated seconds. The 24 distinct long
turns took 16.58 to 18.81 simulated seconds. The top-left corner to the
same corner took 18.175 simulated seconds.

An A/A1 pickup to B/A1 brought the fingers to 0.286 mm of the A wall and
0.157 mm of the B wall during their respective near-rack phases. The
camera housing stayed at least 49.67 mm from the two boxes and their lids
on that path. The palm approached a lid to 12.92 mm. These are trajectory
measurements for this order. With the approach to A/A1 deliberately shifted
toward either outside wall by 0.10 mm or 0.20 mm, transfer to B/F6 passed.
A shift of 0.30 mm on either axis produced finger contact at descent tick 226.
These probes do not define a universal positioning tolerance.

Eight 3840 Hz controls passed, including both directions at B/A1, four
A corners and the center to B/F6 and A/A1 to B/A1. The same control rate
was 120 Hz. At A/F5 to B/F6, the minimum pad load was 2.410 N at 720 Hz
and 3.505 N at 3840 Hz. The maximum relative drift was 0.532 and 0.262 mm.
The supported outcome agrees while the force histories differ. The existing
rate-dependent floor support settings remain enabled. Do not interpret
these simulated pad loads as measured hardware forces.

The 56-lane replay used 14 CPU workers and four different action sequences.
It delivered 2433 environment control steps/s (14600 physics steps/s,
20.28 times real time in aggregate) over 30.31 s of stepping. All 18424
sampled observations matched the single-world traces, with 42 indexed
resets and at least 20 terminal support checks per lane. The measurement
excludes loading, rendering, policy inference and training. The scripted
controller reads simulated object and rack poses. It does not estimate
them from images.

## Reproduction and evidence

```bash
source env.sh
work=$(mktemp -d -p runs slim_check.XXXXXXXX)
python -m vial_task.build_tips "$work/rebuilt.xml"
cmp vial_task/slim_tips.xml "$work/rebuilt.xml"
python -m vial_task --tips slim --source A/A1 --destination B/F6 --hz 3840
```

The builder derives both inserts from the registered active fingers and
refuses to overwrite its output. The checked asset is tied to the source
XML. The [summary](../runs/narrow_tips_ctQLzB4i/summary.json),
[per-order measurements](../runs/narrow_tips_ctQLzB4i/orders.csv) and
[offset controls](../runs/narrow_tips_ctQLzB4i/position_errors.csv)
refer to open development records. The first source grid used the same
A-to-B/F6 branch before adding the lid screen. Repeating A/A1, A/F5
and A/K10 to B/F6 after the change produced byte-identical traces.
The first attempted destination grid exposed palm collisions at B/C1,
B/D1, B/E1 and B/C10. The full destination grid above is the new run
after the lid screen. These negative controls are retained separately.
