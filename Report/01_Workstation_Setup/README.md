# Workstation setup and calibration

Four site photographs established the camera views. STEP CAD parts supplied the camera mount, fingers, marker holders, rack docks, and tube boxes. The V4 scene adds a second Piper-X arm and uses two racks with 200 slots in total. The CAD slot pitch is 12.545 mm and the clear opening is 12.095 mm. [CAD checks](cad_checks.json) · [V4 scene evidence](v4_scene_evidence.json)

| Check | Result |
| --- | --- |
| Four photo-based camera views | Marker-corner root mean square error of 0.443, 0.588, 0.676, and 0.739 px, measured on 1200 × 900 comparison images |
| Gripper contour fit, same wrist photograph | 44.18 px before adjustment and 3.59 px after adjustment |
| Separate F6 wrist photograph, 40 mm gripper opening | Tip projection differences of 6.97 and 2.98 px |
| CAD revision 6, wrist camera | 0.917 px marker-corner error relative to the recorded 640 × 480 image |

The photo-stage marker size was assumed for the initial camera solve. The contour figure reports the fitting image. The separate F6 figures report individual tip differences. [Per-view camera measurements](camera_review.json) · [Gripper fit and F6 check](jaw_fit.json)

![Site view beside the matching simulated view](scene_comparison.jpg)

[Gripper overlay before and after calibration](wrist_calibration.jpg) · [Setup video assembled from the site photo, render, and gripper overlay](setup_review.mp4) · [Original reconstruction notes](../../outputs/competition_materials/station_competition_writing_20261201/01_real2sim/README.md)
