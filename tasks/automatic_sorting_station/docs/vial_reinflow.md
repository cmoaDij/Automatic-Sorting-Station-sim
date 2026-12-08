# Learned vial pickup and placement

The phase-free, on-policy implementation for instructed pickup is documented in [Instructed vial pickup with PPO](goal_pick_ppo.md).

The station trains one conditional flow policy for an occupied source cell and another for an empty destination cell. Each policy reads a newly rendered wrist image after a waypoint finishes. The station handles the initial rack survey, upright clearance transport, inverse kinematics and insertion interlock. The policies choose Cartesian waypoints and jaw widths for alignment, descent, grip or release, and lift or retreat. Phase order comes from the station. Neither policy calls the visual-servo expert during execution.

## Camera and actions

The wrist input is a 160 × 120 RGB image. The marker is drawn at 640 × 480 before resizing. Cyan indicates a visually registered target. Green tracks join accepted pairs of features in consecutive frames. Orange keeps the nominated cell marked using surveyed rack markers, the calibrated support plane and measured joint positions when the close camera loses the feature. For glass pickup the tracker starts on the inner rim. For placement it starts on the four dividers of the nominated opening. Lucas–Kanade tracking uses the V4 forward/backward 1-pixel consistency check.

The original checkpoints use 15 additional values covering the phase, target pixel displacement, camera-calibrated lateral displacement, encoder-derived flange height, jaw gap, jaw force, a J2 motor-current estimate, slot address and image detection status. The full-rack atomic checkpoints use 19 values. The extra four encode the commanded wrist yaw as sine and cosine, and the two lateral coordinates of the registered grasp point on the tool. A calibrated static fixture map and the optical occupancy survey select a yaw about the upright tool axis during setup. The robot holds this orientation throughout the local trajectory. Both gravity-relative tilt and base-relative tilt appear in the episode report.

The actor predicts two lateral waypoint displacements, a flange height and a jaw width in millimetres. The placement height is represented relative to the release plane registered for the selected cell. The local executor uses the waypoint components for motion phases and the jaw component for grip/release. The synchronous current/force interlock monitors the entire insertion. After the controller executes each command the actor receives the next sensor observation. The simulator records achieved positions and feedback independently.

A place checkpoint stores its lateral action frame. The default frame is the flange at the decision time. The optional opening frame locates its origin by intersecting the marked RGB ray with the calibrated rack plane. A fixed tool-center registration locates the assumed parallel tube relative to the jaws. The network predicts the lateral waypoint in this frame, and the SDK converts it to base coordinates. The same transform encodes expert waypoints and decodes sampled waypoints. The hardware needs its own hand-eye, support-plane and held-tool registrations.

## Learning and evidence

The existing V4 visual-servo pickup script aligns the rim to its taught pixels. The placement expert uses aligned wrist depth to locate dividers and the visible shaft. These measurements provide expert action labels. The deployed networks need neither that depth fit nor a simulated tube pose. The independent placement reset establishes a physical bilateral grip with gravity restored. A separate chained test starts placement with the actual grasp produced by the pick policy.

Imitation training fits a time-weighted conditional flow-matching loss on successful demonstrations. Additional recorded start views can share the final alignment waypoint in the same expert episode. Each policy integrates four internal steps per robot decision. Online training starts from its imitation weights, adds state-dependent Gaussian noise during integration and stores the entire sampled path. PPO recomputes the four conditional log densities, sums them, then clips a single old/new joint probability ratio. GAE uses rewards and the critic across robot decisions. The encoder, velocity network and noise network all receive actor gradients. The critic has separate parameters. Evaluation turns off the injected transition noise and draws the initial Gaussian from a seeded generator. Failed and successful on-policy actions both enter training.

Rewards are +0.05 for a completed intermediate phase and +1 or −1 at termination. The grasp judge checks bilateral grip, the wrist view of the shaft, at least 47 mm physical lift of the specified vial and neighboring vial displacement. Placement requires the source to be empty and the vial to be released, inside the requested cell, supported on its floor and settled, with neighboring vials still within the V4 displacement limit. Physics state appears in the native collision and slip guards, the reset and the independent judges. Access to those simulator guards needs an appropriate hardware implementation for real deployment.

New atomic pickup policy rollouts subtract one aperture cost from the last completed alignment before descent. The cost uses the measured jaw gap, the optical neighbor survey and the calibrated finger outlines at the selected yaw. A shortfall below the commissioned 7.2 mm entry gap or a loss of neighbor clearance incurs a penalty. The clearance requirement is the smaller of the optical registration uncertainty and the clearance attainable at 7.2 mm. For a full-gap error of 0.6 mm the cost is 0.25, and it stays below 0.5. A roomy position can accept multiple widths at zero cost. Each pickup report records the charged decision, measured gap, clearance and cost under `entry_width_reward`. The PPO trainer reads the resulting transition reward. The physical success judge still scores the lift and neighboring vials independently.

For a pickup policy that samples too narrow a range of entry widths, the trainer accepts `--next-pick-entry-std-mm`. The saved checkpoint specifies additional Gaussian aperture exploration for each flow step during alignment. The collector and PPO likelihood use the same checkpoint setting. The trainer uses the preceding checkpoint's setting to score its batch and applies the requested setting to subsequent collection. Older checkpoints default to zero. Evaluation uses the flow means.

On 20 paired simulation starts the original actor completed 17 pickups. The penalty-only continuation and the subsequent wider-exploration continuation each completed 16. [Aperture PPO experiment and checkpoints](../../../outputs/automatic_sorting_station/runs/vial-reinflow/pick_width_ppo_v2/README.md)

The room look is a derivative of the existing station. It uses the directional work light and milky divider appearance seen in the seven V4 insertion groups. Real images guide appearance. The records lack independent physical success labels. The authored light intensities are a visual fit. The derivative USD inherits vial physics, rack dimensions and contact geometry from the commissioned scene.

## Running a campaign

### Full-rack atomic skills

Use `vial_learning/atomic_cases.py` for position-by-position collection and evaluation. Supply a JSON array of cases with `skill`, `seed`, `source` and `destination`. For independent placement set `skill` to `place` and `place_start` to `expert-grasp`. The station physically picks the vial and moves to the nominated opening before recording the first placement decision. A `both` case saves two separate local buffers. Each successful buffer contains five actions with fresh wrist images: align, reobserve and align, descend or insert, close or release, lift or retreat. Survey, high-clearance transfer and the setup grasp have no training rows.

The pickup expert measures the rim from wrist RGB-D and RGB, and ranks upright wrist angles with the surveyed neighboring caps and calibrated fingertip outlines. It starts with a 7.8 mm entry opening where the estimated clearance exceeds the metric uncertainty of the optical survey. In narrow rows it checks a 7.2 mm opening and the actual commanded approach. The closed grasp command stays at 5.9 mm. The place expert measures visible divider centers and the held shaft before insertion. The rack-marker reprojection error limits the influence of a partially occluded divider on the measured center. The actor receives the marked RGB image and measured or registered robot inputs. Full-stage physics contacts and pose-based success checks belong to the simulator guard and outcome recorder.

```bash
runner=real2sim/envs/isaac51/bin/python
skills=tasks/automatic_sorting_station/vial_learning
run_dir=outputs/automatic_sorting_station/runs/vial-reinflow/my_atomic_run
"$runner" "$skills/atomic_cases.py" --run "$run_dir" --group demonstrations \
  --schedule "$run_dir/train_cases.json" --mode expert --gpus 1 2 --single-cuda
for skill in pick place; do
  "$runner" "$skills/train_reinflow.py" --mode bc --skill "$skill" \
    --data "$run_dir/demonstrations" --output "$run_dir/weights/$skill/il" \
    --steps 1400 --device cuda:1
done
```

Use `--mode sample` with the two imitation checkpoints to collect the first online batch. Train each skill with `train_reinflow.py --mode ppo`, its own preceding `--checkpoint` and that batch. Repeat with fresh seeds for the next round. Use `atomic_cases.py --mode eval` with frozen checkpoints and the independent test schedule. Each group's `schedule.json` pins the cases, source hashes and weights. The per-case `report.json` retains initialization and physical failures. `pick/transitions.npz` and `place/transitions.npz` are the only episode files the trainers ingest.

### Original fixed-slot campaign

From the repository root, choose a fresh output directory and available native RTX GPU indices. The station requires the Isaac 5.1 interpreter and the EAIK installation used by the V4 expert. The campaign finds the existing local dependency directory.

```bash
runner=real2sim/envs/isaac51/bin/python
campaign=tasks/automatic_sorting_station/vial_learning/campaign.py
run_dir=outputs/automatic_sorting_station/runs/vial-reinflow/my_run
"$runner" "$campaign" appearance --run "$run_dir" --gpus 1
"$runner" "$campaign" experts --run "$run_dir" --gpus 1 2
"$runner" "$campaign" train --run "$run_dir" --gpus 1 2
"$runner" "$campaign" development --run "$run_dir" --gpus 1 2
"$runner" "$campaign" heldout --run "$run_dir" --gpus 1 2
```

The default campaign performs 900 imitation updates per skill. Each of two online rounds collects eight fresh native episodes per skill, checks their behavior checkpoint hashes, warms up the critic and makes five actor updates. Development compares imitation and online policies on the same four seeds. The final run pins weights, scene, code and case assignments before the independent and chained evaluations. Re-entering the same schedule reads completed receipts.

For an opening-frame study, train a separate run using `train --skills place --place-frame opening --place-start mixed` and the recorded expert directories via `--expert-dirs`. Mixed starts alternate a staged physical grasp and an actual grasp by the V4 source expert. In the latter case the expert finishes before the first place decision. `heldout --final-place <checkpoint>` can pin a place actor selected in a separate development run. After the final tests, run `summarize.py <run-directory>` to produce the count table and per-case CSV.

Each skill's `weights/<skill>/il` and `weights/<skill>/ppo_02` directories contain a deployable PyTorch state dictionary and a training receipt. Each episode keeps raw and marked RGB, the native trajectory, sampled actions, achieved poses, physical outcomes and failure reasons. A valid run can complete with an unsuccessful grasp or placement. Use the per-skill `success` and full-episode `task_success` fields when counting outcomes.

The learner's probability model and PPO objective follow the original paper. Local episode counts, action parameterization and success rates belong to this station. [ReinFlow paper](https://arxiv.org/html/2505.22094v3)
