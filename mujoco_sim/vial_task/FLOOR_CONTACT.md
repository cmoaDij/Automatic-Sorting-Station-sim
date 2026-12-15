# M2 slot-floor contact correction

Measured on leaf, 2026-12-13. The 720 Hz CPU simulation now starts with the
vial weight shared by the support contacts. The 120 Hz command interface and
six solver steps per command are unchanged. No control, geometry, friction
coefficient, collision margin or acceptance threshold was changed. The two
floors use a different numerical impedance at reduced rates. This is a
simulation correction with no physical robot or policy validation.

## Run and inspect

```bash
cd /mnt/cfs/users/leaf/Automatic-Sorting-Station-sim/mujoco_sim
source env.sh
python -m unittest -v vial_task.test_task
./vial.sh
python -m vial_task.rollout runs/m2_floor_20261213_orders --envs 56 --workers 14
```

Each report records the reset gap and floor solver settings in `floor_contact`.
Use [the new four orders](../runs/m2_floor_20261213_orders/) for physics
replay. Keep older recordings for historical comparison. Replaying their
actions against the new contact model cannot reproduce the original states
exactly, so the sampler rejects an incompatible recording before stepping.

![Stops and signed separation](../runs/floor_n5hoXOjI/floor-contact.png)

## What caused the failure

The registered contact margins add to 17 micrometres. Initializing exactly
at this distance placed the free foot on the contact activation boundary.
With A/A1 as the payload, one step of rack motion opened the contact and
there was no support force on tick 2. At 720 Hz one unloaded gravity step
can move about 18.92 micrometres. Tick 3 showed a signed distance of
-2.181 micrometres. The fingers had not touched the tube. At A/B1, the first
negative distance occurred on tick 791 under finger load. A single fine
startup interval cleared the first transient but did not fix squeezing.

The [environment](environment.py) implements a fixed-rate correction for both
floors, shared by the scalar and native batch resets. The registered flat
foot produces four points at rest. For a single point, estimate deflection
as `g * (1 - d0) * (T * damping_ratio)^2`, with `T = max(tau, 2 * dt)`.
For reset only, subtract one quarter of that amount from the 17 micrometre
gap. The 720 Hz result is 16.054 micrometres. No pose is written after reset.

For loaded contact, keep the original low-load impedance. Transition over the
estimated single-point deflection to `1 - (1 - d0) * (tau / T)^2`. This
compensates for timestep-dependent softening under compression. The transition
length and equal load sharing are modeling approximations for this particular
foot. The exported 3840 Hz profile stays unchanged. The [material check](../runs/floor_n5hoXOjI/invariants/log)
compares model arrays and all 796 initial support contacts. Only the two floor
priority and impedance rows changed. Actual contact friction, dimension and
margins matched the source-rate simulation.

## Results and limits

[Per-order comparison](../runs/floor_n5hoXOjI/floor-checks.csv) and
[summary](../runs/floor_n5hoXOjI/summary.json) cover independent development
orders with 199 free vials. We checked 299 fresh invocations. The fixed-source
and matching-address series share the order A/F5 to B/F5. Each series tests
each address once and cannot estimate reliability across disturbances.

| Workload | Floor stops before / after | Task passes before / after |
| --- | ---: | ---: |
| A pickup with B/F6 empty | 34 / 0 | 64 / 64 |
| From A/F5 to each B cell | 0 / 0 | 43 / 43 |
| Matching A and B addresses | 34 / 0 | 33 / 33 |

All 100 A pickups had 199 supported vials at reset and in a separate awake
solve after 125 ms. The minimum active floor distance during settling was
15.714 micrometres. The smallest active floor distance over all three series
was 10.769 micrometres. Every case stopped at its first failure or requested
end. A/A10 hit a neighboring cap on descent before clamping. The other 99 A
pickups completed closure. Of the 36 incomplete pickups, 33 had a wall or
divider overlap on lift, one lost opposed pad load, one exceeded grip drift
and one hit that cap. A/A5 cleared the slot at 3840 Hz but hit the outer
wall at 720 Hz. Lift contact remains rate-sensitive.

The [A reset](../runs/floor_n5hoXOjI/batch_a/log) and
[B reset](../runs/floor_n5hoXOjI/batch_b/log) checks each covered 100
parallel worlds and 19,900 supported bodies. They only cover the start.
The deliberate penetration control in [the tests](test_task.py) still
fails in both scalar and batch readers. All four central transfers passed
with 20 supported samples after withdrawal. [56-world mixed replay](../runs/floor_n5hoXOjI/rollout56/log)
matched 16,800 reference samples at 2,959 control steps/s, compared with
2,975 in the earlier single run. Both exclude loading, rendering and learning.
An A100 rendered the [new A/F5 to B/F6 video](../runs/m2_floor_20261213_orders/001_AF5_BF6/transfer.mp4)
offline. Dynamics used CPU only.

## Sources and alternatives checked on 2026-12-13

* Queries `time constant` and `margin` in [MuJoCo 3.17.0 modeling](https://mujoco.readthedocs.io/en/3.17.0/modeling.html#solver-parameters)
  cover parameter mixing and constant-impedance static deflection. The
  four-contact initialization and nonlinear transition are local approximations.
* Query `mjDSBL_REFSAFE` in the [3.17.0 solver](https://github.com/google-deepmind/mujoco/blob/3.17.0/src/engine/engine_core_constraint.c#L1758-L1764)
  confirms the time constant floor for the installed implicitfast integrator.
  This work needs no new library or copied engine code.
* [Original startup](../runs/floor_n5hoXOjI/aa1_720/log),
  [reduced-rate correction](../runs/floor_n5hoXOjI/fix_AA1/log)
  and [3840 Hz control](../runs/floor_n5hoXOjI/cross_dense_AA1_3840/log)
  separate floor clearance from grip loss on lift. At A/A1 the minimum
  loaded gap in the post-clamp hold was 13.34 micrometres after correction
  and 13.98 at 3840 Hz. Both lost pad load during lift.
* [Startup-only refinement](../runs/floor_n5hoXOjI/AB1_ref/log) still
  failed at A/B1. [Switching rates under load](../runs/floor_n5hoXOjI/AF5_adaptive/log)
  produced a floor force peak above 1 N at A/F5 compared with 0.080 N in the
  [source-rate comparison](../runs/floor_n5hoXOjI/ref_AF5_3840/log).
  These controls favor a fixed timestep for sampling. Real contact forces
  and generalization to other feet or materials remain unverified.
