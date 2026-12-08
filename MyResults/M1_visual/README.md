# M1 visual revision

The default M1 environment uses the clean room and the calibrated sorting station in one stage. The backpack and folding chair have been removed from the scene at every camera pose. The wall and floor continue into the area they used to cover. Those hidden surfaces are inferred. [Open the scene](station.usda) · [Compare the SDGS photos, original M1 and revision](comparison.jpg) · [Watch the wrist approach F6](wrist_approach.mp4)

The bench, transfer table, lamp and perforated plate have explicit surfaces and silhouettes. The wood grain, white laminate, oak door, floor and printed spare-box lid use rectified pixels from the original phone images. The arm housings use a graphite finish. The station retains 1,316 of the original 199,672 Gaussians for the door hardware, with depth occlusion against the live meshes. On the tested Isaac Sim 5.1 installation the plain RTX pass omits the NuRec door hardware. The supplied environment composites it into the complete sensor view. [Texture sources and sampling coordinates](appearance.json) · [Parent scene and calibration](../M1/REPORT.md)

The 19 photographs share one real lamp setting. Reset defaults to that reference. A randomized reset varies the simulated lamp intensity and sensor exposure. The wrist renders at 1280 × 960 and averages down to the existing 640 × 480 RGB observation. The RGB and depth render uses the current physical transforms of the arms, vials, boxes and mounted camera. [Fixed-light wrist](review/wrist_start.png) · [Simulated lighting variation, seed 19](review/wrist_randomized.png) · [Environment interface](../M1/USE.md)

## Visual evidence

Read the comparison from left to right. The columns are the registered photograph, original M1 and revision. The upper row uses SDGS 229 and the lower row uses SDGS 238. Both phone images were excluded from Gaussian fitting and texture extraction. They were inspected during revision, so this is a same-view comparison. The simulation keeps the two task arms and the configured vial inventory. Arm poses, vial counts and some local shadows differ from the phone images. [View 229 at 1600 × 1200](review/sdgs_229.png) · [View 238 at 1600 × 1200](review/sdgs_238.png)

The wrist movie uses the normal 30 Hz control interface and plays back at half speed. The flange moves 99 mm in X, −30 mm in Y and −66 mm in Z. The central plate marker moves from (321, 204) to (143, 130) pixels across the 37 actor frames. The plate and yellow rack grow in the image as the wrist descends. This is an observation approach with an empty gripper. [First wrist frame](review/wrist_start.png) · [Last wrist frame](review/wrist_end.png) · [Measured motion and marker track](review/motion.json)

At view 238 the mean display RGB of a rear-wall patch is (192, 194, 193) in the photo and (192, 195, 196) in this render. A floor patch reads (112, 112, 112) and (110, 112, 111). At view 229 the side wall and the plate remain darker in the render. The review record contains the coordinates and values for all five sampled regions. [Image and physics checks](review/validation.json)

## Contact verification

The composed USD matches the parent for 676 colliders, 145 rigid bodies and 27 joints. The comparison covers transforms, collider geometry, effective physics materials, drive settings and joint connections. Isaac Sim 5.1 ran the 3,840 Hz CPU PhysX controls and rendered the cameras on an RTX 5880 Ada GPU. A release into the wrong cell failed. A tube deliberately intersected with a divider and then recentered also failed. A clean release into F6 passed after a continuous 0.6-second dwell. The earlier 19 recorded attempts are documented in the parent calibration. This visual revision exercised the three controls in simulation. [Runtime measurements](review/runtime.json) · [Original 19-attempt calibration](../M1/REPORT.md)

## Run from the repository root

Use a new output directory for each run. The first command renders the two registered viewpoints and the wrist sequence. The second runs the standard M1 environment and its contact controls. The packaged scene resolves its geometry and calibration through the original M1 in this checkout.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
station=tasks/automatic_sorting_station
"$station/run_m1.sh" verify --visual-frames 36 --output real2sim/sessions/my_clean_m1_views
"$station/run_m1.sh" verify --output real2sim/sessions/my_clean_m1_controls
```

To regenerate the appearance layer from the original SDGS photographs, use the host Python environment with OpenUSD, OpenCV, pycolmap and plyfile. The builder reads the registered capture in `real2sim/sessions/m1_sdgs/capture`, the parent scene and its Gaussian PLY. It invokes the project's 3DGRUT exporter with the NuRec dependencies from `real2sim/.tools/m1-nurec-export`. Pass the new USD to the reviewer with `--scene`. [Builder](../../tasks/automatic_sorting_station/build_m1_visual.py) · [Parent reconstruction instructions](../M1/USE.md)

```bash
.venv/bin/python tasks/automatic_sorting_station/build_m1_visual.py MyResults/my_clean_m1
```
