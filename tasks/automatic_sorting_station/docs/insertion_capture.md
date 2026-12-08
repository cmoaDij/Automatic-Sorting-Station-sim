# Wrist-only capture for vial insertion and recovery

Use the robot's existing wrist camera and arm and gripper feedback. Record continuously
from the last placement-servo correction through descent, any hold and retreat, lateral
correction, and retry. After initial placement, the hardware process uses a wrist
observation to confirm the correct cell, then performs one extra downward press to seat
the vial fully. Record that observation, the press, the withdrawal, and the final wrist
inspection in the same episode.

The current export contains seven groups and 19 attempts. Each group starts with an
automatic trial with an injected XY offset (`automatic_batch_noisy_xy`). After
`signal_test_detected_hold` and `vertical_retry_retreat`, the controller records an
automatic reference trial (`automatic_reference_xy`). Five groups also contain a manual
retry (`manual_xy`). The nominal adjustment plane is 0.220 m in robot-base flange height.
Record the measured pose because the arm arrives at a slightly different height.
Only the first blocked attempt in each group has a current CSV. Those traces begin about
two seconds into descent and end at the hold marker. The seven clear references have
precontact images and detector-inferred outcomes. The current export lacks the wrist
inspection and telemetry for the extra press. The existing diagnostic replay checks
settling and floor support after release and withdrawal. Replaying the hardware's
wrist-confirmed press is a separate simulator task. The legacy simulator press follows a
scripted move after withdrawal. The current hardware sequence requires the correct-cell
observation before pressing. [Example hardware export](../../../insertion_training/insertion_training/episode3/training/manifest.json) · [Existing replay and comparison](../../../outputs/automatic_sorting_station/insertion_replay_HlHkipgE/comparison/README.md) · [Legacy press implementation](../place_vial.py#L219)

## Record the actual sequence

Start the recorder before the last servo adjustment. Keep about one second of pre-descent
feedback when the existing motion allows it. Keep recording across retries and through the
final inspection. Use the commissioned motion sequence, limits, and grip and contact checks.

| Stage | What to capture |
| --- | --- |
| **Approach and final visual alignment** | Save a wrist frame with the target and surrounding cells visible. Keep the last servo frames, target slot, servo completion event, and commanded and measured flange pose. Where the servo exposes them, keep the target pixel and final image error. For a deliberate offset, record the signed commanded XY in the robot base and the actual start pose. |
| **Precontact and first descent** | Mark the last settled wrist frame before downward motion and the time of the first descent command. Record wrist video plus arm and jaw feedback through the complete descent for both clean and blocked attempts. Save the Z target, speed or controller speed setting, and detector configuration. |
| **Detector, hold, and retreat** | Save the detector decision, reason, and time. Mark when the controller commands hold and when the arm stops or starts retreating. Keep continuous frames around the event. On arrival at the retry plane, save a wrist frame, the measured flange pose, and grip feedback. If the images show movement of the vial relative to the jaws, keep the before and after frame IDs. |
| **XY correction and retry** | Record whether the correction was automatic or manual. Save the measured pose immediately before the command, the commanded XY delta or pose, the measured pose when it settles, and the next precontact frame. Continue logging the retry using the same fields as the first descent. Link each retry to its triggering attempt with the same group ID. |
| **Initial placement and correct-cell check** | Record the release or gripper state and withdrawal as executed. Save the wrist frames used to identify the intended hole and the vial in it. Record the correct-cell result (`correct`, `wrong`, or `unknown`) and the visible pre-press depth or tube-top height, when measurable. This observed correct-cell result is the prerequisite for the single press. |
| **Single seating press** | Save command start, end, and withdrawal times, the contact tool or jaw state, commanded and measured flange pose and Z travel, speed, six-axis current, and any dwell, stop, or abort reason. Record the existing press limits and whether the controller skipped, completed, or aborted the action. Keep the wrist frames even when the tool occludes the interface. |
| **Final wrist inspection** | After the press and normal withdrawal, save wrist frames that show the target cell and tube top or rim. Record whether the vial remains upright in the correct cell, its visible height relative to the divider or an already seated vial, and the operator's seating verdict. Link comparable pre- and post-press frames and their measured camera poses. Mark seating as `unknown` when the wrist evidence cannot resolve it. |

For first contact, record the detector event even if the vial is occluded. If the video
shows where it meets the rack, record the visible contact feature and frame IDs. If contact
is only visible between two frames, keep that interval. Record the initial descent detector,
the pre-press correct-cell result, the press execution result, and the final seating verdict
as separate fields. The station's wrist inspection uses repeated post-release observations
of the target cell. [V4 placement and inspection](v4_skills.md)

## Minimum data to keep

| Stream | Required contents |
| --- | --- |
| **Wrist video and frame index** | Original color frames at the existing camera setting, currently 640 × 480 at about 30 Hz. Store frame ID, device frame number and timestamp, host receipt time, and dropped-frame gaps. Store calibration ID, intrinsics and distortion, and `flange_from_color_optical` (maps color optical coordinates into the SDK flange frame). Keep exposure and gain if the camera reports them. If the current wrist stream already includes aligned depth, keep it with valid pixels, units, and the color frame ID. |
| **Arm and gripper feedback** | At the existing rate, about 100 Hz, save signed J1–J6 currents in A, measured joint position in rad and velocity in rad/s when available, measured flange XYZ and orientation in the robot base, and reported gripper width and force. Record source time and freshness for each channel. Keep any current-derived torque in a separate field and record its conversion factors. |
| **Commands and events** | Save the actual command type and values, its issue time, the commanded flange or joint setpoint, and the measured arrival event. Keep phase transitions, speed settings, hold or retreat reason, detector output, and controller version. For flange poses record the frame, metres, and the orientation convention, including angle order or quaternion order. |
| **Session and outcome** | Save session, episode/group, attempt, predecessor, and source and target slot IDs. Record the trial origin (`routine`, `natural_miss`, or `induced_offset`), controller outcome, and operator seating outcome. Record vial or rack variants, target-neighbor occupancy, lid position if known, and mounting or lighting changes. Keep a wrist overview at the normal observation pose for each changed setup, with the measured flange pose and visible rack grid or markers. |

Use one host monotonic timeline to align camera, telemetry, commands, and events. Retain
the original timestamps, clock domains, and mapping to host time. Store the time skew of
each frame-to-telemetry match and mark missing, repeated, and stale measurements. When
writing asynchronously, associate frames and feedback by their timestamps.

Keep one raw bundle per group, for example `manifest.json`, `events.jsonl`,
`arm_feedback.csv`, and `wrist_frames.csv` plus original frames or video. The frame index
must locate each original frame. Keep the existing version-5 `samples.jsonl` and
`pairs.jsonl` as derived exports where applicable, with references back to the raw group.
Retain clear-only attempts, failed retries, aborted runs, and missing-data reasons.

## Processing to reduce the simulation-to-hardware gap

1. **Align the timeline and reconstruct each attempt.** Join each wrist frame to the
   corresponding measured flange pose and fresh feedback. Use descent start, hold, retry plane,
   release, correct-cell observation, and the start and end of the press as event anchors.
   Compare the two domains at equivalent measured flange heights as well as elapsed times.
   Keep the uncertainty of any visually inferred contact time.
2. **Match the rack and wrist view.** Start with the measured base-to-rack relation, target
   slot, local occupancy, and lid position for that group. Register the simulated wrist camera
   using the saved calibration and corresponding rack dividers, corners, or markers. Compare
   where those features appear at matching flange poses and how far they shift between
   precontact and retry. After registration, measure brightness, saturation, glare, and noise
   in the task region and use those recorded ranges for simulated lighting and exposure.
3. **Match motion, contact, and seating.** Replay the measured start pose, commanded
   descent, and retry plane. Compare the commanded and measured trajectories to estimate
   tracking error and lag. Check the first contact feature and flange height where identifiable,
   then compare how the vial moves relative to the jaws and whether it remains held after
   retreat. Continue the replay into the observed pre-press state and run the single press
   only after a correct-cell observation. Compare pre- and post-press tube-top height relative
   to the rack, measured press travel, and whether the vial settles. Save simulated floor
   support as independent validation evidence. If the simulated vial seats before the press
   while hardware remains high, compare the initial release pose, vial and divider dimensions,
   and contact geometry before fitting friction or compliance. Make any change to geometry,
   compliance, or friction in a derivative simulator run, based on a stated physical
   hypothesis and supported observations. Compare clean and blocked controls to the original run with
   the existing checks. When the wrist view hides the contact or slip, retain that uncertainty.
4. **Calibrate the current comparison.** Start with normal loaded descents and the stationary
   pre-descent periods. If the commissioned cycle already offers a comparable empty-gripper
   move, retain it as an extra control. Use these data to estimate how normal current changes
   with pose, velocity, and load. Compare a blocked trace against that baseline, joint by
   joint. The existing simulator logs projected joint effort and its arm links have gravity
   disabled. Check gravity and sign conventions and use the known current-to-torque conversion
   before comparing amplitudes. Compare seating-press traces as their own phase, using the
   pre-contact segment of that motion as a local reference where available. Validate any
   fitted motor or load model against unused normal, blocked, and press traces. The observed
   current peak, the detector alert, and physical contact can occur at different times.
5. **Build matching observations and correction labels.** Use the same wrist view, image
   preprocessing, signal units, history, and timing for simulated and hardware policy inputs.
   For a correction at the retry plane, retain the commanded action, the measured XY movement,
   and the resulting insertion outcome. An operator-confirmed clear reference from a matched
   grasp can provide an additional target. Compute it as measured clear precontact XY minus
   measured blocked retry-plane XY, in base metres. Keep a retrospective target separate from
   the action actually taken. At the action time, use observations already available to the
   controller. Hold post-action verification for outcome labels. Split by complete group and
   reserve whole slots or sessions for transfer checks before fitting preprocessing or models.

## Learned observation adaptation

Calibrate geometry, wrist projection, motion timing, and the unloaded and loaded
joint signal baselines first. If paired traces still show a consistent gap after
calibration, compare a small neural model with a linear baseline. Start with simulated
current synthesis. Use the simulated joint effort, measured joint position and velocity,
and the motion phase to predict a correction to the physics-based current estimate.
Fit it against synchronized real current. Keep normal descent, blocked descent, and
seating press distinguishable in training and report error on entire unused real episodes.
Use the fitted model to generate realistic simulated current observations if it improves
the held-out fit and preserves the measured contact transients. The real robot supplies
its own measured current.

Use the matched wrist projection and measured appearance variation as the visual
baseline. If a gap remains in recognizing the hole and vial in matched crops, evaluate
feature alignment using paired real and simulated crops with the same projected
geometry. Check feature quality against held-out real images of slots and the vial.
The current seven groups lack complete normal and press traces and serve as a
diagnostic dataset for this step.

## Learned recovery policy

Start with a geometric baseline that tracks the divider grid in the wrist image and uses the
camera calibration to estimate the XY correction at the retry plane. Compare it with a small
convolutional network that reads the wrist crop, measured flange pose, and jaw state and
predicts a bounded `(delta_x, delta_y)` in the robot base. Evaluate a short six-axis
current-residual history as an optional input once its timing and baseline are calibrated.
The controller applies the correction within its commissioned limits and retains ownership of
descent, release, the correct-cell check, the single press, and the final seating check.

Use qualified simulated recovery demonstrations for initial training and mix in real
corrections with verified outcomes for fine-tuning. Keep each episode together and reserve
whole slots or sessions for evaluation. Compare the geometric baseline, simulation-only and
mixed-data policies, and RGB input with and without the current history under the same checks.
Report recovery alignment, the correct-cell result, and final post-press seating separately.

## First collection batch

Start with one slot where the replay reproduced both outcomes, such as J5. Record a routine
clear attempt and a complete blocked-to-retry group. Verify that the recorder includes the
normal current trace, the actual correction, the prerequisite correct-cell observation, and
comparable wrist evidence before and after the seating press.
Then spread the diagnostic batch across two sessions and four to six slots, including edge
and interior slots. Aim initially for about 12 routine clear attempts and 12 approved offset
groups, and retain natural misses whenever they occur. Treat these counts as a first capture
batch for checking data quality and the size of the remaining gap.
