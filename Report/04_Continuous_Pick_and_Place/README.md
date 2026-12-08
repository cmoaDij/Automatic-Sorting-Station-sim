# Continuous pickup and placement

One upright heading had to connect the requested source, the shared observation position, and the target hole for each trajectory. The robot picked the requested tube, returned to the observation point holding it, then placed and released it in the requested hole. These results come from the fourth development round in Isaac Sim. [Development audit](development_results.json) · [Scheduled trials](scheduled_trials.json)

| Result | Trials |
| --- | ---: |
| Complete source-to-destination runs | 37/47 (78.72%) |
| Verified placements after reaching the observation point with the tube | 37/37 |
| No observed heading connected the source and target | 4/47 |
| Pickup stopped on collision or contact checks | 6/47 |

The representative Rack A/B4 to Rack B/B1 run used a 95° heading. The tube was released, settled on the target floor, and ended 0.050 mm from the hole center. Two other receipts show a pickup collision stop and a disconnected heading stop. [B4-to-B1 receipt](b4_to_b1_report.json) · [H9-to-B10 collision stop](h9_to_b10_contact_stop.json) · [A1-to-K8 heading stop](a1_to_k8_heading_stop.json)

![Marked wrist view during insertion at Rack B/B1](b1_insertion.jpg)

[B4 grasp](b4_grasp.jpg) · [B1 after release](b1_outcome.jpg) · [Video assembled from seven snapshots of that single trial](b4_to_b1_keyframes.mp4) · [Original experiment note](../../outputs/automatic_sorting_station/runs/observation-pose-ppo/independent_skills_01/RESULTS.md)
