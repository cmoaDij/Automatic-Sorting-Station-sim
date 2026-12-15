# Instructions for the RTX workstation

Take over the Isaac Sim port of my current dual Piper-X workstation. Execute the work on this computer. Report in plain Chinese. Write source code, comments and documentation in English. Start with the local checkout of cmoaDij/Automatic-Sorting-Station-sim on branch codex/isaac-stock-center-v1. No SSH access to the previous host is required.

**First session** — Complete I0 and I1 below. When the checks pass, proceed to I2 for a single uninterrupted A/F5 to B/F6 transfer. Diagnose failures, implement the smallest relevant correction and rerun the failed case. Do not launch a sweep, policy training or any real device operation in this first session. If RTX or physics fails, finish independent checks and leave a concrete reproduction.

## Read before running

- Read AGENTS.md, skills/sim-test-short-first/SKILL.md, isaac_stock_center/README.md and station.py. Confirm the current commit and working tree. Do not overwrite older scenes, experiments, evidence, checkpoints or local modifications. Use a new task module and outputs/isaac_stock_center_v1/<run-id>/.
- Use isaac_stock_center/station.usdc as the default derivative. The registered pre-shift USD, old stock-center launch profiles and historical slim PPO scene are unsuitable starting points. Inspect the actual composed stage, assets and screenshots.
- Review tasks/automatic_sorting_station/{README.md,m2_layout.py,m2_physics.py,m2_startup.py,m2_sort.py,m2_retention.py,m2_jaw.py} and the matching MuJoCo reference in mujoco_sim/vial_stock_center_v4, vial_stock_center_v1 and vial_task/{environment,transfer,checks,contacts}.py. Inspect reference/layout.json, camera.json, mujoco_af5_bf6.json and transfers.csv under isaac_stock_center.
- Preserve the project's partitions and existing strict judge. Work only in simulation. No robot, hardware camera, production controller, sealed evaluation or unrelated refactor. Do not install into a shared environment. Keep Isaac's Python and the offline USD or MuJoCo environments separate.

## Scope throughout the port

Only pick and place a single vial between interior slots. Both endpoints must pass the order validator. Rack A and rack B each retain a full 10 by 10 grid. Permitted rows are B C D E F G H J, columns 2 through 9. Exclude rows A and K and columns 1 and 10 from task selection only. Preserve all outer occupants, 199 independent dynamic vials, one empty destination, two articulated lids, both arms and the original stock fingers. Park the opposite arm. Use --tips stock for the new entry points. No scanning step, box handling, lid manipulation, two-arm coordination or outer-ring targets.

Never disable collisions, weld a vial, teleport an object during execution, insert hidden assistance, change geometry to gain clearance or loosen checks. Generate inventory before simulation. Preserve errors and physical history during a complete transfer. Keep strict success independent from rewards. Report any slight contact separately. Legacy MuJoCo 140/140 used privileged state. Establish new denominators in Isaac Sim.

## I0 — Load and register the scene

1. Inventory OS, GPU and VRAM, driver, RTX support, Isaac Sim and its Python, CUDA and PhysX. Reuse a compatible installed version where possible. The repository's existing Isaac entry points target 5.1.0. Verify an actual RTX RGB frame and active PhysX GPU execution separately. If the release differs, check the matching NVIDIA documentation and isolate necessary API changes.
2. Check the Git LFS CAD object, run the offline command in README.md and load the exact USD in Isaac with one station. Inspect meters per unit, Z-up, world-space transforms, joint anchors, contacts and cameras before and after the first reset. Save front, side, overhead, wrist and SideD415 RGB frames with timestamps. Never count black, stale or missing frames as a successful render.
3. Compare the shifted active base and adapter (+75 mm Y, +13 mm Z), the whole scanner (-50 mm Y toward the arm), seam Y -171 mm and one mounting pad on each plate. Check both tops at Z 773 mm, both 145° lids, the unchanged opposite arm, all slots, gripper collision geometry and clearances of the D415 stand. Watch for a second application of any translation or lid rotation.
4. Preserve the overhead D455. The existing generic Overhead camera is uncalibrated. Do not replace it with SideD415 or label it as a calibrated D455. Recover a genuine TopCamera layer only if available. The extra D415 is for observation. Match its RGB view to the supplied pose and compare wrist intrinsics, principal point, orientation and RGB timing.
5. Use the explicit scene with single-station GPU PGS, 480 Hz physics, 120 Hz control and 30 Hz observation. Confirm the *live* rates, device, collision setup, gravity and contact buffers. The source MuJoCo runtime uses 720/120/30 Hz. Convert durations by time. For example, a half-second hold is 240 PhysX ticks at 480 Hz. Do not copy 360 MuJoCo steps into the GPU runner. Verify all 199 supported bodies after settling and inspect the first solver faults or unintended motions.

## I1 — Central single pick

Implement a reproducible stock-only Isaac entry point with explicit source, destination, scene, output, fixed seed and stage cutoff. Use A/F5 with B/F6 vacant. Recompute the common observation pose, arm-base transform and IK after moving the base. Do not replay old joint paths or use the missing registered_sort_route.json. The reference survey joints and trajectory metrics can seed a diagnostic comparison. Verify frame conventions, joint order and signs, gripper total opening, controller limits, fingertip clearance and the wrist camera.

Use a contact-driven controller first to establish a mechanical reference. Clearly label all privileged state. Check approach, alignment, descent, close, opposed pad loads, extraction and a half-second stable hold. The reference uses a nominal 8 mm grasp depth and 36 mm programmed lift. Preserve original slip, tilt, loaded-motion, support, divider and neighbor checks. Reject empty, wrong or transient grips. Save a deliberate failure control as well as the positive trial. Stop the diagnostic at the first divergent phase and inspect the corresponding frame and contact trace.

## I2 — Central placement and continuous transfer

Carry the physically grasped vial to B/F6, align, insert, establish support before opening, withdraw and verify stable seating over the existing 20 terminal observations. Ensure the correct vial is in the destination, the source is empty and all 199 vials are supported. Keep one continuous simulation. Check for early release, mis-seating, stuck jaws and movement of neighboring tubes. Keep failures and rejected starts in the attempted count. A successful process exit alone is insufficient. Separate the motion baseline from any deployable policy.

## Later sessions

- I3. After successful short tests, check the reverse order, then B/G7, B/J5 and inner corners such as A/B2 and B/J9. Expand to the 128 matching-address and 12 mixed development orders, then new interior combinations. Freeze the candidate and partitions before evaluation. Record breakdowns by direction and failure phase. Do not claim coverage of all address pairs.
- I4. After establishing physical parity, implement and smoke-test separate recurrent asymmetric PPO Pick and Place policies. No BC, DAgger, teacher actions or residual control. The actor sees wrist RGB, a crop from actual RGB recognition, image history and structured address commands. Keep joints primarily in motion execution. No depth, point clouds, fixed target pixels, ID, target pose, simulator phases, grip forces, slip, support or collision truth in the actor, planner, preprocessing or switching. Use privileged state only for the critic, reward and independent scoring. Treat calibrated D415 fusion as a later ablation. Keep gross transit and yaw with a deployable planner.
- I5. Move policy handover earlier, test signed and diagonal XY errors, then test calibration, exposure, latency, dropped frames and occlusion separately. Verify common-pose, uninterrupted operation. Prepare actor-only exports and offline comparisons against supplied real recordings. No real actuation.

## Close each session

Save code, exact commands, environment, hashes, event traces, videos, frame timestamps, per-stage outcomes, representative failures, timing and RUN_STATE.md. Compare measured differences against the MuJoCo reference in physical units. State whether each check ran in static OpenUSD, RTX, PhysX GPU, MuJoCo or on recorded data. Report the first cause of failure, the change tested and the next reproducible action. Never claim a real-robot result from simulation.
