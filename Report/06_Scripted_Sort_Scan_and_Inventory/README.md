# Scripted single-vial sorting, scanning, and inventory

The scripted controller inspected the racks, picked from Rack A/J6, turned the vial in front of the EW-3200 scanner, and placed it in Rack B/F6. It used wrist color and depth views to align with the slots and updated inventory after verifying seating. [Run report](sorting_run.json) · [Inventory receipt](inventory.json)

| Stage | Recorded result |
| --- | --- |
| Scanner search | The first nine observations missed. The tenth decoded A0906 at about −108°, using approximately 12° between observations. |
| Placement | J6 was empty after transfer. The vial ended 0.228 mm from the F6 center. |
| Inventory | A0906 was recorded at F6 with status `placed_verified`. |
| Separate scanner scene checks | 12/12 behaved as expected, including cases expected to return no code. |

![Pickup, scanner view, and placement in the same J6-to-F6 run](pick_and_scan.jpg)

[Scanner image sequence](scanner_search.jpg) · [Ten scanner observations](scanner_observations.csv) · [Scanner scene checks](scanner_cases.json) · [Continuous run recording with inventory update](j6_to_f6_sorting_cycle.mp4) · [Original perception notes](../../outputs/competition_materials/station_competition_writing_20261201/02_perception_skills/README.md)
