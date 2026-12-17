# M2 Real2Sim2Real plan for a specified vial and a specified empty slot

**14 December 2026 · Development plan · Piper-X · MuJoCo · Wrist RGB only at inference**

The first deliverable is a single continuous transfer such as **A/F5 → B/F6**. From a common observation pose, identify the requested vial among its neighbors, confirm the requested empty slot, lift that vial, carry it upright, insert it, open only after seating, withdraw and check the result. Repeat in the reverse direction. Keep the second arm parked with its collisions active.

**Start by testing what the wrist can see.** In a saved center transfer, a 0.10 mm shift at the destination projected to less than half a pixel. Just before insertion, only one of 25 sampled lines of sight reached the slot mouth unobstructed. Confirm the vacancy earlier, follow its address using surrounding features, and retain the option to stop when the evidence is insufficient. Run the mechanical pickup map in parallel with this investigation.

**Training choice.** Keep the existing bounded planner for travel and wrist turns. Use a privileged simulated expert to teach two local RGB skills, pickup and placement. Compare each with a non-learned RGB controller. Start with imitation, then collect corrections on states reached by the student. Reserve reinforcement learning for a demonstrated control deficit. No large training run, production change, physical motion or sealed evaluation is part of this plan.

[Wrist evidence](#2-what-the-wrist-can-see) · [Next experiments](#4-first-experiments) · [Training](#6-train-the-smallest-useful-policy) · [Evaluation](#7-test-the-complete-skill) · [Reading record](#9-research-record)

## 1. Scope and evidence

An order names two addresses, for example `source=A/F5, destination=B/F6`. Rows run A B C D E F G H J K and columns 1–10. Each rack holds 100 slots. In the standard reset, a single specified destination is empty and 199 vials remain dynamic. The task identifies a vial by its **occupied address at the start**. Following a vial by serial number after an unseen rearrangement would require another source of identity.

A successful order preserves that same vial throughout. The source ends empty, the intended destination contains it, and the neighboring vials stay in their own slots. A wrong pick, wrong destination, unsupported release or unexplained loss of identity terminates the attempt. Exclude barcode reading, box handling, simultaneous dual-arm motion, sorting decisions, cycle-time optimization and production throughput from this milestone.

### Proposed sequence

| First question | Evidence to produce | Decision |
|---|---|---|
| Can the camera identify the requested tube and the actual vacancy? | Matched image pairs, visible landmarks and a wrong-target test | Keep the wrist view, change the observation pose or record a sensing gap. |
| Can the mechanics handle the remaining error? | Pickup maps, placement controls and measured camera and tool errors | Fix registration, motion or hardware according to the failing stage. |
| Can a student learn the correction from available pixels? | Matched RGB baseline and student rollouts with privileged inputs disabled | Keep the simplest solution that meets the agreed requirement. |
| Does the result survive a complete transfer? | Independent two-way orders, release decisions and real-image dry runs | Prepare a human review package or reopen the specific failing stage. |

### What has been measured

| Evidence | Actual coverage | Consequence for this plan |
|---|---|---|
| Original slim, registered 720 Hz development set | 345 distinct passing orders. All 100 A sources and 36 B perimeter sources appeared in fixed-center tests. | Reuse the approach planner. The grid does not establish all-source robustness for the new motions. |
| v1 destination map | B/F6 → all A slots and A/F5 → all B slots. 200 nominal and 800 single-axis biases, all 1,000 strict passes. | Only two source addresses. The agent was initialized at a pregrasp selected using the order. No RGB selection was tested. |
| v1 contacts | 48 placement touches at 44 slots, including 17 under −X and 31 under +Y. An additional 120 source-lift touches occurred at B/F6. | Separate source and destination contact events. A strict pass may contain positive-separation divider contact. |
| Refined motion with the original slim fingers | 597/597 passed, covering 121 destinations, all 48 prior placement events and 120 pickup events. No recorded side touches. | First candidate for local alignment. Repeat outside the two tested sources before using its corrections elsewhere. |
| Refined motion with straight relief | 393/393 passed across 101 destinations. The least outer wall gap across 360 perimeter trials rose from 0.103 mm on v1 to 0.152 mm. | Keep the 12.40 mm transverse profile experimental. Use the 12.50 mm slim reference until the physical tool is measured. |
| Earlier tolerance study | v1 passed 12/12 full transfers biased at pickup by ±0.10 mm across three A sources. At ±0.16 mm placement it passed 5/12. Three combined +X,+Y trials passed with contact. | Find the error boundary by direction, stage and location. A grid of passes cannot define a continuous tolerance. |

The reference uses the 7° compensated bend, 11 mm engagement, 0.85 mm pads, 8.4 mm entry, 7.0 mm clamp, eight control commands per insertion segment and 8.2 mm supported release. The registered 12.095 mm opening and 11.800 mm shaft give **0.1475 mm per side** for an upright centered shaft. A 0.10 mm translation leaves 0.0475 mm on that axis before tilt, grip drift or dimensional variation. This is a geometric illustration. The finger-to-outer-wall gap constrains a different surface.

The last placement baseline is in `mujoco_sim/runs/m2_v1_200.U82ZEUfH/` on leaf and `outputs/mujoco_vials_20261213/M2-v1-200/` on Windows. See `RESULTS.md`, `v1.csv`, `candidate.csv`, `straight.csv` and `reports.zip`. The [map guide](../vial_map/README.md) and [earlier tolerance results](../vial_robust/RESULTS.md) document the controls. Preserve every original run, default tool and launcher.

### Reuse the earlier vision work selectively

The repository has a [prior Isaac Sim wrist study](../../tasks/automatic_sorting_station/docs/goal_pick_ppo.md). Its upright actor lifted 120/124 instructed tubes on 62 occupied A addresses. A separate pickup-and-return test reported 117/124 and held placement 94/94. The latter used depth to confirm a vacancy. These are different scenes, observation paths and success conditions. None is an M2 RGB placement result.

Reuse the ideas of [tracking an observed rim](../../tasks/automatic_sorting_station/vial_learning/lk_circle.py) and [following nearby dividers](../../tasks/automatic_sorting_station/vial_learning/observation_ppo/slot_flow.py). Audit their dependencies before reuse. The [old vacancy check](../../tasks/automatic_sorting_station/vial_learning/observation_ppo/vacancy.py) explicitly reads depth. An old marked-image actor also depended on an external observer and execution feedback. A three-channel tensor alone cannot establish RGB-only deployment. For the historical counts, see the [upright study](../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_study_01/RESULTS.md) and the [independent skills report](../../outputs/automatic_sorting_station/runs/observation-pose-ppo/independent_skills_01/RESULTS.md).

## 2. What the wrist can see

These are unmarked 640 × 480 wrist renders from saved poses of **one** successful v1 A/F5 → B/F6 trial, `BF6_n`. No new dynamic episode was run. No target cap was recolored. The original task videos use a blue highlight and a moving review camera, so exclude them from all student inputs.

| Before pickup | After lift | After transit |
|---|---|---|
| ![Dense red caps in the source view](evidence/settle.png) | ![Held vial above the source](evidence/hold.png) | ![Destination while braking](evidence/brake.png) |
| [Before closure](evidence/pause.png) | The shaft is visible between the fingers. | Acquire the empty slot before the descending vial obscures it. |

| Just before insertion | Seated with jaws closed | After withdrawal |
|---|---|---|
| ![Adjacent caps obscure the slot](evidence/align.png) | ![Mouth occluded at support](evidence/support.png) | ![Return to a dense cap grid](evidence/dwell.png) |
| The neighboring cap hides the center. | The floor reaction is invisible. | A cap in the grid alone cannot establish seating depth. |

| Pose | Projected motion for +0.10 mm world X / Y | Clear rays to the nominal mouth |
|---|---:|---:|
| A/F5 pregrasp, cap plane | 0.489 / 0.348 px | — |
| A/F5 just before closure, cap plane | 0.575 / 0.352 px | — |
| B/F6 after transit | 0.322 / 0.392 px | 11/25 |
| B/F6 aligned | 0.335 / 0.428 px | 1/25 |
| B/F6 seated | 0.353 / 0.518 px | 0/25 |

**How to interpret the probe.** One NVIDIA A100 replayed seven archived poses with the native MuJoCo 3.17.0 visual model and the flange-mounted `wrist` camera. For each sampled point, project the nominal coordinate and the same coordinate displaced by 0.10 mm while holding the camera fixed. Pixel values are lengths of the projected shifts. Visibility used a 5 × 5 pattern at offsets −5, −2.5, 0, +2.5 and +5 mm along each axis of the mouth plane. Cast from the camera near plane to avoid counting the camera housing. A rendered depth and object-ID cross-check gave the same 1/25 at alignment. There, 17 rays met a neighbor cap and seven met the carried vial. The checks are offline diagnostics only.

These samples establish obstruction at selected points on a nominal plane. They cannot quantify visible area or localization accuracy. At 80 × 60, the same displacement would span about 0.04–0.05 px at alignment. Keep a native-resolution local crop alongside global context. Measure whether the valid image features predict the **sign** of an error before training a controller.

[Frame provenance and times](evidence/frames.json) · [Projection and occlusion measurements](evidence/visibility.json). The replay scripts and machine-readable probe outputs are in `mujoco_sim/runs/wrist_plan.2uidf40Y/` on leaf. Use `read.py` and `visibility.py` with a fresh output directory. Only the latter includes the near-plane correction.

## 3. Deployment contract

### How a command selects one of 200 similar caps

A single photograph of a full rack is consistent with many requests. **The address is an instruction. RGB is the only live sensory input for deciding what to do.** A deterministic selector uses the requested rack, row and column to extract the goal from visible pixels. The local network receives ordinary RGB crops. It never receives an address encoded as a simulator mask, a privileged coordinate or an extra sensor channel.

1. **Survey.** Start from a reproducible view independent of the requested address. Use one view per rack or a short sequence of known views if the wrist cannot frame both. Identify rack identity, orientation, boundary corners and repeated rows. Retain several plausible lattice fits until the row direction and index origin are resolved. Never choose a target from cap color alone.
2. **Ground the request.** Fit the visible grid in RGB. Use the known 12.545 mm pitch as a metric prior and separate the cap plane from the lower opening plane. In the registered model those heights differ by 15 mm. Predict the requested cell from other features and verify its content separately. Check for missing rows, a one-cell shift, a mirror flip and rack swaps. A visually unresolved address produces `unknown`.
3. **Confirm before moving.** Require positive evidence of an occupied source and an empty destination. Check visible dividers, opening appearance and parallax across registered views. A missing red detection is insufficient. Survey both racks before pickup and revalidate the destination during approach. Use an earlier unobstructed RGB view if carrying the vial blocks the opening. If the scene may have moved, reacquire it.
4. **Track through motion.** Track observed cap edges and local divider features with forward–backward optical flow, then refit the grid. Use multiple neighboring features as the target disappears. Avoid snapping to the nearest visible cap. Once the vial moves, track the vial and the stationary source grid separately.
5. **Verify the transaction.** Before travel, seek visual evidence of a held shaft and an empty source. Before opening, assess the visible height and pose relative to neighboring caps using recent views. After withdrawal, compare the registered source and destination with the pre-pick survey, including nearby cells. Reobserve if evidence is incomplete. A cap can sit high or hang on a divider. Report `unverified` whenever RGB cannot distinguish those states.

### Keep inputs and responsibilities separate

| Component | Allowed information | Output and restriction |
|---|---|---|
| Order selector | Requested addresses, fixed calibration, unmarked RGB history | Registered rack identity, observed target crop and a valid or unknown result. No live simulator poses, exact projected masks or hidden object IDs. |
| Two local student policies | Current and previous unmarked RGB images, including the selected native-resolution crop and wider context. A short image history can replace the pair if justified. | Local planar correction, a bounded movement or gripper request, or reobserve/stop. No joint vector, force, depth, state-derived phase flag, future image or teacher confidence. |
| Skill coordinator | Order, sequence of its own issued commands, RGB-derived evidence and uncertainty | Chooses pickup or placement and requests the next permitted motion. Phase transitions that decide task progress must work with the simulator disconnected. |
| Motion executor | Calibrated tool and camera transforms, approved trajectories, commanded reference and robot feedback for tracking, joint limits and protective stops | Converts the requested local motion into finite joint and aperture targets. Encoder and guard data stay out of the learned input and cannot certify task success. |
| Privileged teacher | True simulated tube and rack poses, in-hand axis, grip drift, robot state and contacts | Generates qualified targets and training labels. Runs in simulation only. |
| Independent judge | True identity, inventory, floor support, collisions and strict stage checks | Scores a proposed action or stops a violation. No success bit, release trigger or corrected coordinate is fed back into inference. |

**Implementation trap.** `vial_task/environment.py::initial_state` sets the requested pregrasp and assigns the detailed collision cap to body zero. The visual cap is shared across vials. Keep that reset for mechanical tests. For visual selection, add a separate common-view start and a real commanded approach. Keep the identity assignment hidden and check that swapping the designated body leaves the visual cue unchanged. `vial_task/motion.py::align` uses the actual carried shaft. `vial_robust/trial.py::Aim` biases a live mouth estimate. Remove both sources of truth from the student path, including the reference motion used for residual labels.

**Release is an explicit research question.** Today `require_support()` can directly test a simulated floor load. Train a visual readiness decision against seated, high, tilted, blocked and ambiguous examples. Log the proposed release **before** letting the hidden judge test it. A rejected proposal is a failed attempt. Do not let an oracle hold the vial for the student until support appears. If one RGB view cannot separate these states, test a second observation from the same wrist at a verified clear pose, a more repeatable fixture, or a separately agreed extra RGB view. Keep real release pending while the ambiguity remains.

## 4. First experiments

Run the first two tracks in parallel. Both use the M2 station as an open development task. Record the model, tool, camera, control settings, input hashes, seed, order and hypothesis before each run. Use new directories under `mujoco_sim/runs/` on leaf.

### Track A · Establish pickup tolerance

The [planned 1,000-case manifest](pick_plan.csv) contains **200 occupied sources × five command offsets**. A sources use the empty B/F6 cell. B sources use the empty A/F5 cell. This fixes the other rack and the route selection context. The episode ends at pickup. No place attempt is counted. All rows are planned.

| Stage | Cases | What to do |
|---|---:|---|
| First control | 1, included below | A/F5 with zero bias. Check physical support at reset, the 36 mm lift, 0.5 s loaded hold, contact trace, timing and replay. |
| Pilot | 40 total | A/F5, B/F6, A/F1, B/E1, A/A1, B/A1, A/K10 and B/K10, each at zero, ±X and ±Y. Inspect the eight nominal trials first. |
| Expansion | 960 additional | Repeat the exact procedure on the remaining 192 sources. The full map contains 640 interior, 320 non-corner edge and 40 corner cases. |
| Separate heading checks | Outside the matrix | Compare the same pickup with a different destination that changes the wrist branch, starting with B/F6 → A/A1. The center-only matrix cannot expose every source yaw. |

Use `--pick-mm` to bias the commanded pregrasp, descent and lift in world X or Y by 0.10 mm. Keep the tube, rack, friction and judge unchanged. The offset is a controlled command error, independent of camera accuracy. The v1 insertion and opening settings are included for traceability and do not affect a pickup-only stop.

**First runnable control on leaf**, from the existing checkout. Run only when beginning the experiment.

```bash
cd /mnt/cfs/users/leaf/Automatic-Sorting-Station-sim/mujoco_sim
source env.sh
work=$(mktemp -d -p runs rgb_pick_first.XXXXXXXX)
bash vial_robust/one.sh "$work/pick_AF5_n" \
  --source A/F5 --destination B/F6 --pick-mm 0 0 \
  --insert-samples 8 --release-mm 8.2 --until pickup --record
```

[The wrapper](../vial_robust/one.sh) passes `--tips slim` explicitly and guards the simulator with a 55 s timeout and 2 s kill grace. A direct launcher must supply the tool explicitly. [The current refined runner](../vial_map/refined.py) fixes pickup error to zero and accepts only two source centers. Extend it in a separate derivative for arbitrary orders, then reproduce the old controls before comparing the slower lift. Do not relabel the wrapper result as a refined-motion run.

Produce a strict outcome and independent contact record per case. Include identity, opposed pad force, tilt and slip during hold, clearance above the divider, rib-to-wall distance at exposed sides, and neighbor motion. Save a 10 × 10 map for each rack with the triggering direction and phase. For first-fault diagnostics stop at the failing sample, preserve a replay, and check the cause on a bounded reproduction before expanding.

### Track B · Establish visual feasibility

| Question | Smallest discriminating comparison | Decision |
|---|---|---|
| Does the command control identity? | Freeze the same raw survey and change A/F5 to A/F6. Repeat with an edge pair and a rack swap. Then move the grid in the image while keeping the order fixed. | Selection must change with the request and follow the observed grid. Reject fixed crops and one-cell indexing mistakes. |
| Can the observer identify a vacancy? | Pair an empty cell with an occupied cell at the requested address. Include a second visible vacancy in an isolated perception fixture and an occluded requested cell. Keep the dense transfer benchmark unchanged. | An occupied or unresolved destination must never trigger insertion. A wrong vacancy cannot substitute for the request. |
| Can RGB distinguish the needed correction? | For matched views, vary signed target-relative offset, illumination and occlusion independently. Compare a full-frame low-resolution baseline, a native crop and a short temporal sequence. | Plot error sign, absolute error, unresolved fraction and downstream touches. Resolve ambiguous labels by changing the view before increasing network size. |
| Does it survive occlusion? | Compare final-frame detection alone against early vacancy confirmation plus neighbor tracking. Repeat the seven saved phases at a center, exterior edge and corner on each rack. | Record last reliable observation and its age. If the tracked address changes or stale evidence is used, halt and reacquire from a clear view. |
| Can RGB distinguish supported from high seating? | Compare held, correctly seated, partly inserted and rim-supported examples with similar final cap appearance. Keep all collisions active. | Count premature open proposals and abstentions. If distinctions remain invisible, keep release supervised in simulation and block hardware handoff. |

### Track C · Map interaction effects after A and B

Use the center pair, B/A1 under +Y, B/C5 under −X, B/E2 under both separate critical directions, B/K5 and A/K9 under +Y, and reverse orders. Compare pickup-only bias, placement-only bias and a common registration bias affecting both endpoints. Retain the actual grasp in all placement trials.

- Test four diagonals at fixed 0.10 mm radial error first, using ±0.07071 mm per axis. Separately test ±0.10 mm on both axes, a 0.1414 mm radial error. Label these conditions separately.
- Probe previously weak directions at 0.15 and 0.20 mm, keeping the historical 0.16 mm placement control. Bracket between neighboring passing and failing inputs. Report non-monotone cases explicitly.
- Separate physical rack shifts, estimated rack-pose errors, free-vial tilt at reset, held-axis estimation error, tool height bias, and control delay. Record tilt after settling. A vial free to right itself may no longer have the requested tilt at grasp.
- Use measured correlations among error sources for combined trials. Larger synthetic stress cases belong in a separate table. Preserve failed trials, including wrong-address and ambiguous-vision stops. Expand only the direction or mechanism that changes the decision.

## 5. Real2Sim work that changes the decision

Use operator-supplied measurements, photographs and recordings. Separate calibration captures from reserved sessions before fitting. The historical [K8/K9 prompt example](../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_study_01/real_photo/rechecked.png) contains drawn markers and a different fill pattern. It illustrates the addressing problem. Keep the unmarked originals for calibration and validation.

| Evidence to collect | Fit in simulation | Independent check |
|---|---|---|
| Original color intrinsics, distortion, resolution, exposure, focus and camera-to-flange calibration | Match the delivered camera stream and image orientation. Verify transform direction with known landmarks. | Project unfit corners and cap edges in center, edge and corner views. Report signed pixel errors and local millimeter equivalents by view. |
| Timestamped wrist footage of dense racks, vacancies, several headings and a held vial | Match cap highlights, divider contrast, background, blur and occluders. Compare the actual mounted wrist to the nominal camera. | Manually label a reserved set of address pairs, vacancy visibility and last reliable frames. Evaluate tracker drift and false-empty calls independently of the policy. |
| Rack pitch, opening width, land height, actual shaft and cap dimensions, mass and seating height | Bound geometric uncertainty by measured lots. Preserve the support surface and free joints. | Compare settled upright poses, allowable tilt and the onset of divider contact. Check multiple positions on both racks. |
| Finger assembly, mounting blocks, fasteners, installed tool center, pad thickness and deflection | Resolve the reported 2.141 mm CAD mounting gap. Measure moving mass and inertia before replacing inherited values. | Check clearance across the actual stroke, strength and pad retention. Test the straight profile only as its own physical candidate. |
| Timestamped reference commands and measured response, when supplied | Model tracking lag, camera delay, aperture response, slip and repeatability. | Compare held-vial drift, closure and release timing on unseen recordings. Never use measured force or motor state as student features. |

Use [OpenCV camera and hand–eye calibration](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) as one implementation reference. Check alignment on a known metric plane at both the cap and mouth heights. Measure local scale across the field. A low average reprojection error can hide a one-cell association fault or an edge bias.

Start with native rendering and measured variation. Sample a coherent camera mount, rack pose, tool and light arrangement per episode. Add sensor noise, exposure drift, motion blur and dropped frames over time. Preserve correlations between common hand–eye error and both endpoints. Compare calibration only, appearance variation only, and measured appearance plus timing variation on identical reserved conditions. Add a reconstructed background only if failures on held-out real images implicate the background.

Freeze each physical revision separately. State the observation, proposed cause, changed parameter, physical source and paired control before fitting it. Recheck representative center and limiting contacts at 720 Hz and a supported finer step, keeping the documented floor model and command rate. Record force, drift and pass differences. Do not tune friction or stiffness to restore a score.

## 6. Train the smallest useful policy

### Local control sequence

```text
order + RGB survey → lock the two addresses → verify source and vacancy
    → planned approach → RGB pickup corrections → clamp and lift
    → inspect grasp → planned transit and wrist rotation
    → recheck the same slot → RGB alignment → guarded insertion
    → visual release proposal → withdraw → verify both addresses
```

Start with separate pickup and placement decisions. Keep constrained vertical orientation and the existing collision-checked heading family. Use a bounded nominal path generated from the RGB registration and calibrated tool model. Each student requests a correction in the local tool plane and one permitted primitive, such as advance, close, lift, lower, open, reobserve or stop. The controller owns the vertical path, gripper interpolation and wrist rotation. Fit correction bounds from the measured recovery region and actuator limits. Record every clipped or rejected proposal. Apply a correction once per valid observation to avoid integrating stale errors.

**Pickup.** Keep the nominated rim centered relative to the fingertip reference. If it disappears before alignment, request a new clear view. Confirm that the lifted shaft moves with the fingers and the nominated source is empty. Compare the measured tilt and bias after the loaded hold with the next stage's usable range.

**Placement.** Use the actual distribution of held-vial offsets produced by pickup. Track the mouth from the last unoccluded view using visible surrounding cap and divider features, and estimate the carried shaft relative to the tool. Learn whether to correct or pause before descent. Do not use a blind lateral search while deep in the cell. If the evidence no longer distinguishes alignment from a blocked insertion, abstain. Retain the unresolved outcome.

**Teacher labels for a local correction.** Compute the next feasible teacher waypoint and the RGB controller's nominal waypoint from the same timestamp and motion branch. Express their lateral difference in the same calibrated tool frame. Fit the two offsets with a robust regression loss on valid examples and the discrete decisions with a classification loss. Log disagreement by yaw and gripper phase. Never feed the privileged reference waypoint to the student at deployment. Use perturbed pickup commands to **test** tolerance. Require an independently verified correction before using a deliberately biased example for supervision.

### Development order

| Candidate | Procedure | What the comparison decides |
|---|---|---|
| T0 · Privileged reference | Start from the scripted slim controller. Reproduce v1, then test the refined lift and insertion separately on unseen source and yaw combinations. Use the same control limits and contact checks. | If T0 fails, isolate reachability, geometry, control or physics before blaming the images. |
| V0 · RGB baseline | Use a grid fit, observed outlines, [pyramidal optical flow](https://docs.opencv.org/4.13.0/dc/d6b/group__video__track.html) and bounded visual corrections. Exercise the complete observation-to-command path. | Determine whether calibration and geometric tracking already suffice. Keep this baseline for every later comparison. |
| V1 · Behavior cloning | Train a compact image encoder with temporal fusion and separate pick/place heads on expert corrections and permitted actions. Include visual uncertainty and stop examples. | Compare with V0 on the same held-out development orders, including wrong-address, contact and premature-release counts. |
| V2 · Correct student mistakes | If the student drifts into poorly covered states, roll it out in simulation. Query a qualified teacher at those exact states and aggregate corrective demonstrations using [DAgger](https://proceedings.mlr.press/v15/ross11a.html). | Compare matched errors before and after aggregation. Keep attempted student actions and expert labels separate. |
| V3 · Conditional reinforcement learning | Only if demonstrations cannot cover a repeatable, visually distinguishable control problem, evaluate a privileged critic with an RGB-only actor on local residual actions. | Require a closed-loop improvement on the implicated cases without weakening identity, contact or support checks. Retain the simpler controller otherwise. |

**Teacher qualification.** The current script can complete a planned trajectory. It has not been qualified to correct arbitrary student states. Before aggregation, test teacher queries from the student's actual displaced or tilted conditions. Label only physically demonstrated recoveries. If two equivalent RGB histories need opposite expert actions, label the ambiguity and seek an informative view. Averaging conflicting corrections can drive the vial into a divider.

### Data, timing and compute

For the first export, use one episode identifier across four records. A training sample must be reconstructible from these records. The exact serialization can follow the eventual trainer.

| Record | Minimum fields | Student access |
|---|---|---|
| Order and provenance | Source, destination, scene, tool and camera versions, reset family, split | Order selector only |
| Color frames | Frame ID, capture time, available time, raw RGB, preprocessing revision | Only current and past color pixels and crops derived from them |
| Decisions | Frame IDs used, issue time, proposal, teacher label, accepted command, clipping, reason | Supervision only. No previous teacher actions as inputs |
| Hidden evaluation | Body-to-address mapping, support, slip, contacts by stage, strict stop and final inventory | None |

- Use the existing 720 Hz physics and 120 Hz command path. Start with 30 Hz simulated color to match saved pose cadence, then reproduce measured camera timing. A student decision may span four command periods. The executor sends six absolute joint targets in radians and full jaw opening in meters. A new policy adapter must convert local actions to that exact seven-element representation.
- Save unmarked RGB frames, capture and availability time, camera identity, order, calibration revision, crop transforms and executed commands. Keep proposed actions, expert corrections, solver states, segmentation, forces, object identity, contact events and judge outcomes in separate fields with an explicit allowlist for the student. Store a complete sequence, including failures, per independent reset.
- The recorder saves a pose just before the last integration in a sampled command. At tick 24, the stored pose corresponds to time 23/720 s. Pair the image with the first decision **after** it becomes available. Never teach the student to predict the command that already produced its image. Test this by replaying a known action change through export, decoding and execution.
- First replay one transfer end to end. Then export a small paired pilot covering both directions, center, edge, corner, high-risk offsets and observed failures. Inspect actual crops, labels, units, command clipping and timing. Fit a tiny subset and check a short rollout before considering a larger collection. Keep invalid data and rejected proposals in an audit set. Training success examples and verified recoveries need separate provenance.
- Keep CPU MuJoCo for physics. Use a GPU for RGB rendering and learning after checking one-lane parity. The native batch returns state and simulation diagnostics. It needs an RGB renderer, a command adapter and the full task judge. A zero low-level failure code gives no placement credit. The generic station interfaces also lack a drop-in wrist-RGB contract. Validate the new interface before any formal station campaign.
- Measure scalar and batched trajectory agreement, physics control steps per second, rendered frames per second, observation-to-command delay, and simulated seconds per transfer separately. Recheck the previously used 56 lanes and 14 CPU threads with image capture enabled before choosing a training configuration. Respect the project ceiling of two concurrent GPUs. No training budget or large run is assumed.

## 7. Test the complete skill

### Preserve distinct claims

| Evaluation | Starting condition | Required evidence |
|---|---|---|
| Address selection | Same overview, different requested targets | Correct rack and index, occupied source, correct vacant destination, explicit refusal if ambiguous. Count wrong selections and abstentions separately. |
| Mechanical pickup | Known local pregrasp with controlled bias | Requested vial clears the divider under opposed grip, holds for 0.5 s and does not displace another vial from its slot. |
| RGB pickup | Common survey pose, target supplied only by address | Correct selection and actual pickup under live RGB decisions. Log wrong-object attempts even when the judge stops them early. |
| Placement in isolation | A physically acquired tube carried to the start view | Log preparation failures separately. Among valid held starts, record alignment, pre-release support, withdrawal and final seating. |
| Full transfer | Common start, one order, one dynamic episode | Same vial from source to destination, no reset between skills, all strict stages passed. Include failures before pickup in the denominator. |
| Transfer readiness | Frozen runtime on reserved real recordings with robot outputs disabled | Check identity, crop parity, uncertainty, latency, proposed actions and false release proposals. Recorded-video replay cannot establish physical success. |

**Strict scoring stays fixed.** The hidden judge checks initial inventory, sustained grip, neighbor integrity, containment and real simulated floor reaction before opening, finger separation, withdrawal, 20 supported terminal samples, the empty source and all 199 supported vials. Keep collisions active throughout. No rigid attachment, hidden assist, state jump, enlarged opening or reduced contact mask is allowed.

Report clean strict passes, positive-separation divider touches on strict passes, clear collisions and other failures. Store the original strict outcome alongside any engineering review. Record contact pair, stage, signed distance, peak point force and active ticks. A negative-separation stop remains a strict failure. A second diagnostic replay can explain it but cannot earn credit. Keep failure clips, first-fault state and exact commands. Include attempts, timeouts, missing observations, refusals, wrong picks and wrong placements in the report. Show conditional placement and complete-order rates separately.

**Measure the useful error budget.** For each direction and stage, compare the signed target-registration error, held-vial drift and execution error with the experimentally demonstrated capture region. Use synchronized samples to preserve correlations. Report median, tail errors, worst case and sample count, together with failures and unresolved views. As a timing check, multiply local lateral speed by measured image-to-command delay. For example, 2 mm/s during a 50 ms delay adds 0.10 mm of uncompensated motion. This example illustrates why final alignment should be evaluated at the actual operating latency.

### Split and compare

Treat every already inspected run and all examples here as **open development**. Assign training, validation and untouched scenarios before fitting preprocessing or collecting corrections. Group an episode and its replays, augmentations, repeated source recordings and related calibration captures together. Hold out combinations of order, scene perturbation, camera session and lighting. Separate interpolation among known addresses from testing a genuinely unseen address or pair.

Run the same orders and perturbations across candidates. Start with A/F5 → B/F6, B/F6 → A/F5, the B/A1 wall case, B/C5 and B/E2 alignment cases, A/K9 and a long-turn corner pair. After short checks, repeat the 200-source pickup and 200-destination placement matrices with the chosen policy from a common observation view. Add crossed source–destination pairs so a model cannot memorize a fixed center. Track coverage separately from the 10,000 possible pairs in each direction.

For every comparison, show attempted and completed counts, warnings, contact locations, error distributions by axis and zone, and time spent in sensing, movement and recovery. A lower tracking error with more wrong releases is a regression. Set deployment tolerances from measured hardware, task risk and agreed operating requirements before freezing. Do not invent a universal success-rate cutoff. Use validation for checkpoint selection, then the existing coordinator for a single sealed evaluation under its registered contract.

## 8. Delivery sequence and human handoff

| Priority | Deliverable | What permits the next step |
|---|---|---|
| P0 · First work session | One controlled pickup, the eight nominal pilot sources, raw camera export, and a same-image/different-address demonstration | Reproduce the original judge, select the requested cap, and show how a stale or occupied goal is refused. |
| P0 · Feasibility | 40-case pilot, then the remaining pickup map, two heatmaps, signed-error curves, an occlusion log and an error budget from real recordings | Identify the weak directions and decide whether the single-camera view supplies enough evidence. If measurement data are absent, retain a simulation-only conclusion. |
| P1 · Skills | Separate pick and place controllers, command and data replay tests, and V0 versus V1 on paired cases | The student can act without any simulator observation and the original judge still evaluates the actual motion. |
| P1 · Integration | Uninterrupted two-way transfers, combined perturbations, failure clips, leakage checks and runtime measurements | Evidence supports the selected motion, tool and viewpoint. Ambiguous release and wrong-address cases have explicit outcomes. |
| P2 · Handoff | Frozen package, one authorized evaluation report, calibration records, known limitations and operator review sheet | A human reviews mechanical readiness, sensing limits and operating authority. Physical performance remains unmeasured until independently tested. |

**Operator review sequence.** Begin with recorded RGB and commands disabled. Once authorized by the operator, progress from a supervised clear-space check to a single pickup, a separately observed placement, one center transfer, and then edges and corners. Use the actual manufacturer's limits and approved stop behavior. Loss of target identity, unexpected contact, an uncertain grip, stale imagery, excessive tracking error or uncertain release requires a stop and human review. No automatic retry after uncertain contact or release.

Archive camera intrinsics, camera-to-tool transform, physical gripper revision, robot and controller versions, policy weights, preprocessing, action decoder, command limits, time alignment, dataset manifests, seeds and measured latency. Include representative failures. If real observations contradict the simulator, open a new derivative with an explicit cause and matched controls. Retain the earlier result.

The intended code location for future work is an independent `mujoco_sim/vial_rgb/` module. Keep the existing `vial_task`, `vial_robust`, `vial_map` and original launchers unchanged. Follow the [station contract](../../policy_development/docs/station_harness.md) and [transfer rules](../../end_to_end/docs/transfer.md). Use a versioned file binding across repository parts. This document and its evidence are planning artifacts only.

## 9. Research record

Sources reviewed on 14 December 2026. The claims below explain why each proposed comparison is useful. Their published results do not establish a success rate for this station.

| Source and evidence | Decision for M2 and limitation |
|---|---|
| Wan, Kotaka and Harada, [Arranging Test Tubes in Racks Using Combined Task and Motion Planning](https://arxiv.org/abs/2005.03342), 2020 preprint, [2022 journal version](https://www.sciencedirect.com/science/article/pii/S0921889021002037). The authors combine 3D perception and planning to rearrange tubes. | Separate address selection, motion planning and physical verification. Test single-camera address recovery on dense racks because their sensing differs. |
| Torne et al., [RialTo](https://arxiv.org/html/2403.03949v3), RSS 2024, sections IX-A and IX-B. A state teacher is distilled into a point-cloud policy using demonstrations and online corrections. | Reuse the training sequence. Compare V1 and V2. Their point clouds, robot state and real demonstrations are outside the present student interface. |
| NVIDIA, [Distill a Student Policy](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/06-distilled-policy.html), Isaac Lab SO-101 vial tutorial, lesson 6. A camera student acts while a frozen teacher labels its states. | Useful example for paired histories and action labels. Their student also reads joint state, and their low image resolution requires an independent M2 comparison. |
| Ross, Gordon and Bagnell, [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html), AISTATS 2011. Student actions change the future observation distribution. | Aggregate data at actual visited states only where the teacher can supply a qualified answer. Test recovery separately from nominal accuracy. |
| James, Davison and Johns, [Transferring End-to-End Visuomotor Control from Simulation to Real World for a Multi-Stage Task](https://arxiv.org/pdf/1707.02267), CoRL 2017. Scripted trajectories, visual variation and auxiliary predictions help a multistage policy with joint-angle inputs. | Test scripted demonstrations and auxiliary image targets before full reinforcement learning. Their cube and basket task leaves M2 precision open. |
| Tobin et al., [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907), 2017. Randomized rendering supported object localization on real images. | Compare calibrated rendering and measured variation on reserved real images. Verify the subpixel correction requirement separately. |
| Pinto et al., [Asymmetric Actor Critic for Image-Based Robot Learning](https://arxiv.org/abs/1710.06542), 2017. A state-informed critic can train a visual actor. | Keep this as a conditional training alternative. The paper uses RGB-D observations. Verify RGB isolation in the actual exported actor. |
| Shen et al., [Learning-Based Visual Servoing for High-Precision Peg-in-Hole Assembly](https://www.mdpi.com/2076-0825/12/4/144), Actuators 2023. Their fine insertion combines visual alignment and force control. | Test coarse-to-fine alignment, then independently test RGB-only seating and release. Exclude force-guided insertion from the policy. |
| Tang et al., [IndustReal](https://arxiv.org/abs/2305.17110), 2023. The authors study contact-rich tasks, curricula and deployment-time command integration. | Use physically obtained held starts, progressive perturbations and action-decoder checks. Preserve the M2 contact solver and strict judge. |

**Search trail.** Queries included “robot test tube rack rearrangement precise insertion”, “RialTo privileged teacher distill point cloud”, “precision peg insertion wrist RGB visual servoing” and “Asymmetric Actor Critic Image Based Robot Learning”. The [RialTo reference code](https://github.com/real-to-sim-to-real/RialToPolicyLearning) describes an Isaac Sim and Orbit setup. The OpenCV API references above use version 4.13.0. The NVIDIA lesson is a rolling web edition. These sources inform the design only. No external code, assets or checkpoints were imported. Before reuse, pin any selected repository revision and verify its license, model rights, environment and controller compatibility.
