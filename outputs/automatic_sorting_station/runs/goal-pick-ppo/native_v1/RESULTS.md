# Instructed vial pickup

The frozen sensor-only actor correctly grasped the nominated tube in **123/124 native simulation trials (99.19%)**. The panel covered all 62 occupied Rack A addresses twice. Both instructions succeeded on 61/62 paired starts. Each pair shared the commanded start pose, lighting and lateral jitter.

0 trials lifted a wrong tube and 0 failed to initialize. The largest measured start-position difference between paired instructions was 0.295 mm.

Successful physical lifts ranged from 51.20 to 52.06 mm. The largest simulated displacement of another vial in successful trials was 0.000492 mm. The station requires at least 47 mm target lift, confirmed bilateral grip and at most 0.6 mm displacement of any other vial. The actor stopped on encoder height, jaw feedback and a wrist depth observation of the held shaft.

Successful decision counts were 123 episodes with 3 decisions.

The station stopped the attempt at H8. Collision predicted between /World/Tubes/Rack_A_R08_C08/Body and /World/Workstation/Rack_A/Dividers/Y_07. [Episode record](sealed/pick_72825131/report.json).

## On-policy training

| PPO batch | Full native episodes | Policy decisions | Successful exploratory pickups |
|---|---:|---:|---:|
| 1 | 20 | 70 | 2 |
| 2 | 30 | 116 | 0 |
| 3 | 30 | 177 | 4 |
| 4 | 30 | 158 | 7 |

The selected round-three actor learned from its first 80 native episodes and 363 sampled decisions. No demonstration actions or teacher interventions were used. Rewards and the separate critic saw the simulated identity, positions, contact and motion of the vials. Open training retained failed attempts. Round four was an exploratory continuation.

| Open deterministic check | Correct / scheduled |
|---|---:|
| Round 2, standard panel | 0/20 |
| Round 3, standard panel | 20/20 |
| Round 3, whole rack | 62/62 |
| Round 4, standard panel | 8/20 |

The open results selected round three before the final seed draw. The exported TorchScript actor ran directly in the final panel. Every scheduled case has a receipt. The unused contact-start training probe is archived separately and supplied no transitions to these four updates.

## Inputs, actions and transfer

Two wrist views register printed rack fiducials. The address selects the tube, and aligned D435 color/depth refine its cap center while visible. A colored mark identifies a measured rim or the optically registered cell during occlusion. The actor reads the marked 80 x 60 RGB image, calibrated target displacement and robot feedback. It uses no simulated object IDs or poses. The station's separate judge and collision/slip guards use native state.

The wrist stays upright. Each decision selects a horizontal displacement relative to the visually observed mark, an engagement/clearance height (0, 14 or 52 mm offset) and a calibrated aperture (5.9, 7.2, 7.8 or 13 mm in CAD coordinates). The actuator applies width before executing its waypoint. The policy has no phase input or fixed phase order.

The same archived real wrist photo marked two different instructed tubes using printed fiducials and calibration. The photo contains no aligned depth, so this check exercises the public projected-cell fallback. It involved no robot motion. Real grasp performance is pending. [Real-photo target swap](real_photo/paired_marks.jpg) and [receipt](real_photo/receipt.json).

The result is for one commissioned rack occupancy, native CPU PhysX and RTX imagery on RTX 5880 Ada GPUs, with randomized lighting and shared-start offsets up to 1.25 mm per lateral axis. Real-robot validation and different rack layouts remain unmeasured. The PPO fitter ran on CUDA. The deployment package passed an isolated CPU inference check.

## Artifacts

- [Deployable package](instructed_pick.zip) and [frozen actor](weights/actor.ts)
- [PPO checkpoint for continued research](weights/ppo_003.pt) and [training receipt](weights/ppo_003.json)
- [Selection](selection.json), [freeze](frozen.json) and [all final cases](sealed/summary.json)
- [Real-image check](real_photo/receipt.json), [public CPU replay](deployment_check.log) and [PPO fit replay](provenance/replay_fits/comparison.json)

Frozen actor SHA-256 is `9d4b7e1c2b00df1800344fad212d33bd8253169d1c4a4b3a46c14a4639b0e382`.
