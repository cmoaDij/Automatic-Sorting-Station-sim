# Automatic Sorting Station Experiment Report

Nine sections summarize the workstation reconstruction, policy tests, and station trials recorded through 2026-12-05. Each section includes its setup, key results, still images, and an MP4. The notes identify continuous recordings and sequences assembled from saved keyframes. [Media and data sources](sources.csv)

| Topic | Main result |
| --- | --- |
| [Workstation setup](01_Workstation_Setup/README.md) | Dual Piper-X scene with 200 slots. Gripper contour error on the fitting image dropped from 44.18 to 3.59 px. |
| [Fixed-wrist PPO](02_Fixed_Wrist_PPO/README.md) | Sealed tests passed 117/124 pickup-and-return trials and 94/94 held-placement trials. |
| [Free-wrist PPO](03_Free_Wrist_PPO/README.md) | Matched RGB pickup passed 111/124 with free orientation and 120/124 with upright orientation. |
| [Continuous pickup and placement](04_Continuous_Pick_and_Place/README.md) | One upright heading per trajectory. The development round completed 37/47 source-to-destination pairs. |
| [ReinFlow pickup and placement](05_ReinFlow_Pick_and_Place/README.md) | Frozen policies passed 16/20 pickup and 19/20 separate placement trials. |
| [Scripted sorting, scanning, and inventory](06_Scripted_Sort_Scan_and_Inventory/README.md) | The J6-to-F6 run decoded A0906 on its tenth observation and updated inventory after seating. |
| [Insertion obstruction and visual correction](07_Insertion_Obstruction_and_Visual_Correction/README.md) | Four of seven hardware-derived replays measured divider contact in simulation. Two recovered and seated on a centered retry. |
| [Dual-arm transport and residual reinforcement learning](08_Dual_Arm_Transport_and_Residual_RL/README.md) | Yellow-box transport was verified. Two staged full-load green-box installations passed. Complete original-start replacement passed 0/2. |
| [PhyAgentOS skills and experience](09_PhyAgentOS_Skills_and_Experience/README.md) | Two independent Qwen runs verified F1-to-H2 placement. Their episodes supported one workflow candidate in collection. |

The station trials ran in Isaac Sim 5.1. The hardware evidence covers scene calibration and archived insertion recordings. Real-robot validation of the policies and integrated workstation is pending. Original run files remain available through the links in each section.
