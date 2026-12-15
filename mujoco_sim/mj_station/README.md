# MuJoCo development station

## Scope and decision record

This is a new, local simulator derivative. Keep all Isaac results, reviewed paths, frozen records and evaluation partitions intact. Use the nominal installation and the M1 visual revision inherited by the M2 registered 11.8 mm scene. Use the default segmented inner pads as the reference and the later continuous-pad layer as a separate experiment. Keep the original opposite gripper. Its reach alone does not qualify it to pinch a vial.

Exercise both 10 by 10 racks in M2 order (A through H, J and K, columns 1 through 10). Evaluate one local extraction and return to the vacated slot per fresh full inventory. Separate placement-only controls from cycles. Start local motions from a checked approach posture, keep the other arm parked and include its collision geometry. Use joint targets in radians, full jaw opening in metres and 30 Hz observations. Keep simulated contact feedback separate from camera and encoder measurements. Simulated state is available to reset and scoring, never as a substitute for a detected wrist target. Sorting, scanning, box exchange, training, sealed evaluation, external publication and real execution are outside this run.

Cloud CPU processes own independent MuJoCo states. Use the cloud GPU for rendering where available. Use only the assigned leaf instance. Check loaded pickup for 0.5 s and seating for 0.6 s with the existing geometric and contact criteria. Never count a skipped insertion or an unobserved release as a successful placement. MuJoCo contact geometry and solver behavior require independent checks against the source. The Isaac continuous-contact gate remains in force for its own results.
