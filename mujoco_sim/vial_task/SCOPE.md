# MuJoCo vial task decisions, 2026-12-13

Work in the leaf checkout under mujoco_sim only. Preserve existing models, routes,
other workflows and prior runs. The parent task revision is 8407893. These are
open development simulations, with no acceptance, partition, hardware, publication,
training or scanner claim. The nominal dual Piper-X installation retains both
articulations and the opposite arm's collision geometry. Use the registered
11.8 mm M2 fixture, segmented pads and measured joint routes for the cross-rack
case A/F5 to B/F6. Retain the V1 J6 to F6 entry. Use fresh inventories.
Compare native stepping, contact monitoring, planning, loading and optional
rendering separately. Report simulated seconds per wall second and start-to-exit
time on leaf, CPU dynamics, optional rendering on one GPU. No invented speed gate.

Drive the primary six joints in radians and command full jaw width in metres.
Begin M2 at the selected pregrasp. Use simulated state explicitly for scripted
motion and scoring. Never impose a payload trajectory, weld or edit live poses
after reset. Check bilateral loading, lift and hold, transport of the same free
body, support at the correct floor, opening, withdrawal, and seating independently.
Keep the existing contact and motion criteria. Distinguish sparse development from
dense stock, and MuJoCo integration from the 480 Hz PhysX GPU profile. Test on
one fixed route first, with negative controls before end-to-end checks.

Hypotheses: inactive stock, repeated model compilation and per-step Python work
can cost more than the active contact solve. Compare the same case before and
after optimization. Investigate measured in-hand drift and arm tracking before
ascribing a placement failure to collision geometry. Keep mechanisms and scoring
unchanged during timing comparisons.

## User-selected training direction

Prioritize M2 A/F5 to B/F6 and preserve the older launcher. Optimize many
concurrent tasks for later training. Measure CPU sampling of real loaded motions
with rendering off, distinguish control commands from integrator steps and
exercise independent resets with different orders. One shared read-only model,
per-lane dynamics, a 120 Hz action interface and separate simulator diagnostics
serve this purpose. No new policy, reward or dataset split was requested.

The selected sampling rate is 720 Hz with the original 120 Hz control rate.
The 480 Hz replay exceeded the grip displacement boundary in full stock.
The 1,920 Hz comparison and the numerical tradeoffs are in RESULTS.md.
