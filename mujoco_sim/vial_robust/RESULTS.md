# M2 slim gripper and tolerance study

Development on leaf, 2026-12-13. The source checkout is 8407893 plus the
pre-existing MuJoCo port. The new code lives in `mujoco_sim/vial_robust`.
The complete evidence is in
`mujoco_sim/runs/tolerance_v1.ZHifhLIN/delivery_full` and the Windows copy is
under `outputs/mujoco_vials_20261213/M2-tolerance-v1`. See [usage](README.md).

## Decision

Keep the registered slim tool and original route available. Use the slower
v1 insert and the 8.2 mm supported release as a candidate for verification.
Prioritize planar rack registration and measurement of systematic error.
Do not further thin the rigid backing on this evidence. The current STEP is
suitable for packaging studies. Machining release is pending the checks below.

The reference CSV contains 345 distinct, passing 720 Hz orders. Local and
remote CSV and summary digests agree, as do the registered XML and finger
asset digests with the STEP manifest. Six nominal controls in the new harness
matched all original trace fields at 2,042 samples. Original station, geometry,
drives, contact settings, acceptance checks and launcher files were not edited.

## Mechanical findings

The ten STEP solids were reimported with Open CASCADE on Windows. They are
closed and valid. Measurements and assumptions are in `step.json`.

- The closest separation from each mounting face to the guide is 2.141 mm
  in the open reference. The STEP lacks the moving blocks and fasteners.
  Each side has four 2.40 mm bores on an 8 by 12 mm pattern through 6 mm
  of material and a 2.75 mm blind bore with a tapered 4.00 mm entry.
  No thread, fit, face datum, clamp stack or screw clearance is established.
  Obtain the actual carriage and verify both end positions, mounting datums,
  engagement, clearance and parallelism before changing the mount. The gap
  alone does not specify a spacer thickness.
- At 2 mm along the working axis the open envelope is 12.50 by 12.50 mm.
  The physical outer wall is nominally 6.5475 mm away from the centered axis,
  leaving 0.2975 mm. The bend is 7 degrees with opposite wrist compensation.
  The gripping depth is 11 mm. An unloaded command going from 8.4 to 7.0 mm
  would reduce only the closing-axis envelope to 11.10 mm. Loaded travel
  depends on actual contact.
- Four rigid prongs have about 2.702 mm² of material each at this plane,
  in approximately 2.05 by 1.81 mm bounds. Each pad section is about
  1.558 mm². The modeled contact layer is 0.85 mm. The nearest open pad is
  6.188 mm from the axis. Comparing with the maximum compiled cap radius
  of 6.050 mm leaves only 0.138 mm in that radial comparison. An unloaded
  closure would give a 5.778 mm nearest pad radius. These are geometric
  comparisons, not measured pad deflections or isotropic positioning limits.
  Validate the attachment, adhesive thickness, edge retention, root radii,
  tool access and flexure with the final material and measured pad compression.
  The segmented contact representation does not resolve bending or pad wear.
- One rigid jaw occupies about 10.651 cm³, its two pads another 0.054 cm³.
  Spreading the inherited 25 g uniformly over those solids gives a maximum
  principal inertia of about 5.34e-6 kg m². The model uses 7.75e-5 kg m²,
  about 14.5 times that comparison. The modeled moving assembly may include
  additional parts. Weigh the complete moving assembly and establish its
  center and inertia in the slide frame. The comparison does not identify
  replacement physics values. No inertial or contact parameter was tuned.

## Experimental design and outcomes

All worlds used 199 free vials, the second arm parked with collision active,
one empty destination, fresh starts and 120 Hz commands. CPU MuJoCo 3.17.0
ran at 720 Hz except the two explicit 3840 Hz controls. There were 32
limited-stage probes and 200 full-horizon attempts including negative controls
and ablations. Of the latter, 145 completed, 41 stopped at negative divider
distance, 11 at the seat/support check and 3 at the outside wall. No solver
warnings occurred. These counts mix different inputs and interventions and
do not estimate the success probability of a deployed system.

The pick tests use A/F5, A/F1 and A/A1 to B/F6. Placement tests use A/F5 to
B/F6, B/F1 and B/A1. Each offset row has four signed directions per site, one
axis at a time. A pass requires the entire transfer and all 20 terminal
observations. A divider event can occur at positive modeled separation.

| Single-axis error | Slim strict | v1 strict | Divider events, slim / v1 |
|---|---:|---:|---:|
| Pick ±0.10 mm | 12/12 | 12/12 | 4 / 4 |
| Pick ±0.15 mm | 7/12 | untested | 9 / — |
| Pick ±0.20 mm | 3/12 | untested | 9 / — |
| Place ±0.10 mm | 10/12 | 12/12 | 2 / 0 |
| Place ±0.16 mm | 5/12 | 5/12 | 9 / 9 |

At ±0.15 mm all six X pickups passed. Only one of the six Y pickups passed.
At ±0.20 mm the passing pickups were F1 and A1 toward negative X, and A1
toward positive Y. A1 at −0.30 mm X or +0.30 mm Y hit the wall at step 226.
A 0.12 mm inward inset rescued the −0.30 mm X example but added divider
contact at zero error and failed with +0.20 mm X. It is not a default.
The three v1 trials combining +0.10 mm on both axes at both endpoints
completed, all with divider contact. No continuous tolerance or arbitrary
combination is certified.

### Why the motion changed

The 12.095 mm slot and 11.800 mm shaft leave only 0.1475 mm per side when
upright. At about 6 mm immersion the nominal central move developed about
+0.088 mm of bottom displacement in world Y. With another +0.10 mm, the
shaft hit a divider at step 5109. The edge order showed the same direction.
The slower insertion alone reduced the central zero-offset displacement to
about +0.035 mm. At +0.10 mm, six commands per segment completed with 15
divider ticks. Eight completed with none, including with the original 8.4 mm
release. The change in insertion timing accounts for the recovered entry.

Reducing only the supported release to 8.2 mm improved the A/A1 to B/A1
minimum destination rib clearance from 0.157 to 0.196 mm. Together with the
slower insert it was 0.188 mm. A/F5 to B/A1 instead went from 0.213 to
0.201 mm with both changes, as a different wall limited it. All eight nominal
v1 controls passed including the long turn, K10 pair and one reverse order.
B/A1 with a −0.20 mm X placement bias had 0.231 N floor load, but a
−0.055 mm shaft margin relative to the accepted slot. The generic
`target_not_supported` label includes this containment failure.

### Divider contact and physical interpretation

The strict results are immutable. Each of the 41 full-horizon divider stops
was re-run independently from reset, matching its first stop and the prior
trace. All physical contacts remained active. Only the diagnostic reader
continued past negative tube-divider distance. It retained the other checks.
32 reached a supported target with all 199 vials accounted for, an empty
source and 20 supported samples. Nine stopped at a further support or
containment check. None received task credit. There were no detected payload
or robot contacts with another vial. Maximum measured neighbor movement in
these reviews was 0.00119 mm.

The original +0.10 mm Y placement failures at the center and edge both
finished in review. Each had 17 divider contact ticks (23.6 ms total),
including 2 negative ticks. Peak single-point loads were 0.408 and 0.420 N.
Those are candidates for investigating brief contact. In contrast, all five
v1 strict passes at 0.16 mm had 742–860 contact ticks each (1.03–1.19 s).
Even a completed review could involve 947 contact ticks. No hardware load or
wear limit was provided, so these cases are reported separately without
classifying sustained rubbing as acceptable.

### Rack pose, tilt and observability

A +0.20 mm X translation or +0.20 degree yaw was applied separately to each
rack at each of the three sites. The unregistered route completed 4/12.
At the corner the yaw alone shifts each coordinate by about 0.197 mm.
A planar rigid fit from the remaining 99 cap centers completed 12/12 for
each seed 0, 1 and 2 with synthetic 0.20 mm independent Gaussian standard
deviation per coordinate. Maximum predicted slot XY error was 0.0294 mm.
These use the original slim motion to isolate the fit. The 36 measurements
share three noise draws. They are not 36 independent camera trials. Two
common-mode controls added a residual 0.20 mm after fitting, one on pickup
and one on placement. Both failed. Camera calibration, biased or missing
centers, cap-to-shaft eccentricity and within-slot scatter remain open.

All six initial ±0.20 degree free-vial tilts self-righted to less than
0.00028 degrees after 125 ms and completed. A separate ±0.25 degree
persistent error in the desired insertion normal completed 4/6. Two negative
angles failed during withdrawal. The first test does not demonstrate a
sustained tilted grasp. The second is a commanded orientation error.

## Time, numerical sensitivity and next work

| Measurement | Slim | Tolerance v1 |
|---|---:|---:|
| A/F5 to B/F6, simulated s | 10.008 | 11.108 |
| Same, CPU episode wall s including controller and logging | 6.812 | 7.274 |
| Same, process wall s | 9.881 | 9.949 |
| A/A1 to B/A1, simulated s | 18.175 | 19.275 |
| Same, CPU episode wall s | 10.556 | 11.087 |

At 3840 Hz both versions passed the center +0.10 mm Y case without a
divider event. At 720 Hz only v1 passed. The v1 minimum opposed load and
maximum drift were about 2.41 N / 0.528 mm at 720 Hz versus 3.51 N /
0.252 mm at 3840 Hz. Contact-force predictions remain rate-sensitive.

A single native v1 replay completed 1,333 control steps in 5.940 s. The
56-lane, 14-worker native replay of four nominal recordings completed 81,144
commands in 33.114 s, or 2,450 environment control steps/s and 14,703
physics steps/s in aggregate. All 20,272 samples matched, including pad
forces, and 42 indexed resets succeeded. The batch process took 36.644 s.
This excludes inference, training and rendering from the stepping metric.
The four recorded starts were nominal. Perturbations use the single-world
harness. An A100 rendered offline clips only.

Keep the long turn and strict gates for now. The next checks are the mounting
stack, measured jaw mass and pad response, systematic vision and arm errors,
continuous orders and a timing study on the constrained wrist paths. No
training, all-pairs sweep, sealed evaluation or physical operation took place.

## Evidence

- `cases.csv` includes short and complete attempts, settings, verdict, timings,
  final support and video paths. `summary.json` lists the cases in each group.
- `contacts.csv` reports events, peak point loads and signed separations.
  `divider_review.csv` links the separate 41 diagnoses to the strict cases.
  `matched.json` links six zero-offset controls to the previous traces.
- `evidence.zip` contains the per-case JSON traces, timings and source versions.
  Full state arrays stay on leaf. The first two probe revisions differ in
  recording details. Each report identifies its source by hash.
- The 77 offline clips include all 55 full-horizon failures, six short failed
  controls, five successful comparisons and eleven extended diagnoses.
  All decoded successfully. The held final frame is for inspection only.
