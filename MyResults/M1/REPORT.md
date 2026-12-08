# M1 — unified sorting station and penetration calibration

**Simulator result.** The integrated station reproduced all 19 obstruction labels and all nine geometric controls. The probe reached the floor in all seven no-alert reference replays without a negative native contact separation. None of the twelve offset attempts reached the floor. The tests cover the published approach and release fixtures. The hardware exports contain obstruction alerts and reference commands. All 19 physical seating labels are unknown.

[Open the station](station/station.usda) · [Run or rebuild it](USE.md) · [Compare the two held-out views](comparison.jpg) · [Inspect the 19 attempts](evidence/attempts.csv)

## One scene in the December V2 frame

The station combines the two Piper-X arms, physical fingers, perforated plate and raised dock rails, two loaded boxes, a green spare on the white staging table, three independent passive hinges, 115 free tubes and the EW-3200. Each box has a 10 × 10 array, 18 internal divider strips cut at the CAD coordinates, a separate floor and a hollow shell. The dock stays on the plate when the box moves. The green spare uses the triangulated center of the photographed box on the white table. A and B each have an independent lid. The green box starts closed. Stocking follows the December parent. The live gray V2 arms differ in color and posture from the dark arm in the photos. The box occupancy also differs. Those are explicit foreground differences in the comparison.

The 12.095 mm square opening has 0.0475 mm of clearance on each side of a vertical, centered 12.000 mm shaft. The 12.100 mm cap stays above the mouth in a seated pose. The local CAD controls that clearance. The registration error of the phone reconstruction is larger than the clearance. [Parent dimensions](../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/open/v4_scene_evidence.json) · [Scene parameters](station/scene.json)

The A lid moved 2.02° under 0.065 N·m for 0.2 s. Its maximum hinge anchor error was 0.78 µm. A 1.2 N horizontal push for 0.1 s moved the spare box 33.00 mm in X. The unpushed docked box moved 0.022 mm in X. This is a simulator mobility check with both arms parked. Full box handling belongs to the later manipulation milestone. [Hinge and spare-box measurements](evidence/mechanisms.json)

## Fixed-light appearance

The 19 original SDGS photographs share one real lamp setting. All 19 camera poses registered with 1,972 sparse points and 0.879 px mean feature reprojection error at 1600 × 1200. The large 52.5 mm printed markers provide metric scale. The eight fitted corner residuals span 0.137–0.732 mm. Mean held-out corner error was 0.741 px for the large ID 4 in view 229 and 0.804 px for ID 3 in view 238.

The CUDA fit used the masked RGB of 17 photos, 5,000 optimizer updates and 199,672 retained anisotropic Gaussians. The fit withheld RGB and seed colors from views 229 and 238. Their features still helped estimate the camera poses. Masked-background PSNR was 18.49 and 21.91 dB, respectively. The comparison uses the fitted viewpoints and the actual live simulated foreground. The door, walls, chair, lamp and tables appear in the fused images. Holes and smeared edges remain around the formerly occluded table and plate. The phone fit does not establish the wrist sensor's real photometric response. [Original image hashes](evidence/photos.json) · [Registration](evidence/registration.json) · [Foreground masks](evidence/masks.jpg) · [Appearance fit](evidence/appearance.json)

The wrist sensor uses camera intrinsics from V2, encoder-based flange kinematics, RTX mesh RGB and depth, and a depth-sorted CUDA pass that stops at the nearest opaque mesh per pixel. The delivered USD references both the NuRec export and the original PLY used by this pass. A plain RTX RGB annotator on this Isaac 5.1 installation did not reproduce the observed room when the volume was toggled. Use the supplied sensor path for the integrated view. NVIDIA also documents the limitations of synthetic-data passes for NuRec. [Renderer documentation](https://docs-prod.omniverse.nvidia.com/materials-and-rendering/latest/neural-rendering.html)

The default reset uses the fixed reference setting. Randomized reset samples side-light intensity uniformly from 0.85–1.15 times the reference and exposure from −0.25 to +0.25 EV. The exposure applies to the whole composite. The side lamp illuminates the live foreground. Captured background shadows stay baked into the field. Both ranges are simulation design choices. Seed 19 uses 0.9761× side light and +0.2129 EV. [Reference wrist frame](evidence/wrist.png) · [Seed-19 randomized frame](evidence/wrist_randomized.png)

## Contact calibration

The operating profile is 3,840 Hz (0.2604 ms per physics step), temporal Gauss–Seidel with 32 position and 8 velocity iterations, and continuous collision detection. The predictive contact distance is 90 µm per shape. The rest offsets are 2 µm on the shaft and dividers, 5 µm on the contoured foot and 12 µm on the flat supporting floor.

Each comparison uses the same CAD aperture, shaft and archived obstruction labels. The rigid divider contact uses an initial effective stiffness of 44,309 N/m and damping of 29.77 N·s/m. A fixed-ended strip approximation uses a 0.45 mm wall, 30 mm height, 12.545 mm span and an assumed 2 GPa modulus. Halving the wall stiffness in the 480 Hz run changed the largest reported overlap from 94.31 to 167.76 µm with identical obstruction outcomes. The 3,840 Hz E9 sensitivity run is listed below. These comparisons support retaining the engineering prior as a fixed simulator parameter. The available endpoint and current data do not identify a unique wall load–deflection curve.

The axial fixture holds tube XY and attitude, starts the tip 24 mm above the target rim, approaches at 50 mm/s with a 170 N/m spring and a 0.25 N force cap, and releases the axial drive at 1.1 s. Native gravity acts throughout. It records 1.35 s per case. These are diagnostic inputs. The compact hardware export has no measured descent speed or axial force. For hardware-relative replays, the group's no-alert precontact pose defines the center. The other attempts use the observed difference in flange translation. Local neighbor caps visible in the source include D9 in group 5 and E7 in group 6. Occluded neighbors are left vacant in the comparison. The full environment separately tests a free release. The fixture does not execute a robot insertion policy. [Archived wrist images for all 19 attempts](evidence/precontact.jpg)

| Fixture | Position / velocity iterations | Expected outcomes reproduced | Blocked probes reaching floor | Peak native overlap, µm |
|---|---:|---:|---:|---:|
| 480 Hz · 2 µm foot · 19 hardware records | 32 / 8 | 19/19 | 0 | 94.31 |
| 960 Hz · 2 µm foot · same 19 records | 64 / 16 | 19/19 | 0 | 44.01 |
| 480 Hz · half divider stiffness · same 19 | 32 / 8 | 19/19 | 0 | 167.76 |
| 3,840 Hz · 5 µm foot · same 19 | 32 / 8 | 19/19 | 0 | 21.87 |
| 480 Hz · 2 µm foot · 9 edge/corner controls | 32 / 8 | 9/9 | 0 | 0.00 |
| 3,840 Hz · 5 µm foot · same 9 controls | 32 / 8 | 9/9 | 0 | 0.00 |
| 7,680 Hz · 5 µm foot · E9/J2 retries | 64 / 16 | 2/2 | 1 | 5.94 |
| 7,680 Hz · 5 µm foot · K10 offset 40 µm | 64 / 16 | 0/1 | 0 | 5.13 |
| 3,840 Hz · half stiffness · E9 retry | 32 / 8 | 1/1 | 0 | 51.33 |
| 1,920 Hz · 5 µm foot · J2 retry and K10 offset | 32 / 8 | 2/2 | 0 | 25.02 |
| 7,680 Hz · temporarily clamped box · J2 retry and K10 offset | 64 / 16 | 2/2 | 0 | 5.61 |

The six traversable edge/corner controls ended 17.0–17.1 µm above the CAD floor, consistent with the 17 µm combined floor and foot rest offsets. The tightest submerged shaft clearance in the nine controls was 7.4 µm. An earlier 36 µm rest offset on the full foot suppressed reported overlap but jammed valid 40 µm lateral offsets; that profile was rejected. A thin-band foot decomposition stopped about 0.74 mm above the CAD floor despite reported floor contact. The delivered scene uses the original unsegmented foot. [Insertion depth versus time](contact_depth.png)

**Limit of the time-step check.** At 7,680 Hz with the freely docked box, the locked-XY probe at K10 moved from a relative Y offset of about 1 µm to 57 µm and jammed. At J2 the registered bias changed from −149 µm to −38 µm and the tip reached the floor. Its previous 5.88 µm contact overlap disqualified that insertion. Repeating these two tests with the target box kinematically fixed gave clear at K10 and blocked at J2. The shipped box remains free in its dock. The operating lock applies to the tested 3,840 Hz configuration. The support state in a freely movable box does not converge monotonically under further refinement.

“Overlap” in the table means a negative native signed contact separation on the probe. The geometrical floor and shaft checks use the moving box frame. The delivered axial fixture checks four quantities for a clear approach: positive floor support, final tip within 47.5 µm above the floor, a shaft inside the CAD aperture and no negative contact separation. Earlier profiles logged support and geometry separately. The floor column counts contact even when the geometry or overlap history disqualifies the case. Nine edge/corner controls use A1, K10 and C10, each centered, offset 40 µm within the nominal clearance, or centered on a physical divider. [Per-trial traces and native contact pairs](evidence/contact_traces.zip) · [Machine-readable calibration](evidence/calibration.json)

At the operating step, 5 blocked attempts had transient contact overlap. The largest was 21.87 µm. All seven no-alert references had positive floor support, final floor clearances of 16.9–17.1 µm and at least 41.4 µm submerged shaft clearance. The seven no-alert references are centered by construction. The twelve other attempts carry the independent offset information. Agreement is conditional on the registered fixture. It does not measure hardware insertion success or guarantee a collision-free result at other speeds, tilts, loads or slots.

## Primary-arm joint response

The lower insertion fixture supplies 12 retry endpoints with six issued joint targets and a subsequent measured flange pose. The simulation evaluated the corresponding postures under gravity with a 3.5 g carried-tube mass. A single multiplier was fitted on eight endpoints from groups 1–5. Four endpoints from groups 6–7 were held out together by group. The common primary-arm proportional gain multiplier is 3.11987. Native damping and the opposite arm's drive settings follow V2. The source lacks continuous measured joint angles during contact, so a per-joint stiffness or damping fit is unsupported. Seven first-obstruction current traces are retained in the source evidence. They supply alert timing and current changes. They do not measure normal force at the slot wall.

| Primary drive | Fit, 8 endpoints (mm) | Held out, 4 endpoints (mm) |
|---|---:|---:|
| December parent, gravity disabled | 0.736 | 0.630 |
| Gravity enabled, parent gain | 1.480 | 1.264 |
| Gravity enabled, fitted gain, delivered time step | 0.283 | 0.300 |

The error is the RMS Euclidean difference between simulated and observed flange endpoint errors in the robot base frame. It includes endpoint kinematics and load assumptions. [Fit data](evidence/drive_gravity.json) · [Final simulated endpoints](evidence/drive_fitted.json)

## Interface and hand-over

The actor receives only 640 × 480 wrist RGB and both arms' measured joint angles, velocities, target tracking errors and jaw opening. The independent evaluator reads the bound tube and movable target box. In the release fixture F5 carried the tube but failed the F6 request. F6 passed after 0.6 s of continuous rest and 1.4 µm measured tip/cap excursion. The randomized reset restored the original tube tip within 0.97 µm and returned a false result. The two 1/30 s control ticks took 3.75 and 3.66 s of wall time on this machine. A separate negative control deliberately intersected the wall and then recentered the tube on the correct floor without lifting it. The evaluator retained the 147.4 µm overlap and rejected the dwell. Lifting above the rim cleared that history for the subsequent clean release.

 The room fit and live camera rendering ran on an RTX 5880 Ada. PhysX contact and joint dynamics ran on CPU. GPU parallel rollout speed, the 200-slot survey, trained policies and physical-robot success remain pending. Rebuilding from the packaged field, registered cameras and drive-fit source reproduced the delivered USD and parameter file byte for byte. This is an M1 station derivative of the supplied December V2 CAD. It has no S0–S6 freeze or sealed policy-evaluation result. [Interface test](evidence/runtime.json) · [Executable environment](../../tasks/automatic_sorting_station/m1_env.py) · [Asset and source hashes](evidence/provenance.json)
