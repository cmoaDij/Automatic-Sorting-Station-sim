# Piper-X | V4 stock gripper in Isaac Sim

[Handoff prompt](PROMPT.md) · [OpenUSD scene](station.usdc) · [Generator and checks](station.py) · [Side elevation](reference/Side.jpg)

This branch carries the registered 11.8 mm Isaac workstation forward from Git revision `8407893`. It adds the V4 layout and side camera as an independent USD layer. **Open `isaac_stock_center/station.usdc` inside the checkout.** Keep its relative dependencies. This is a composed starting scene for A/F5 to B/F6. Its physical motion still needs an Isaac Sim run on the target GPU.

![V4 MuJoCo reference view of the two racks and side camera](reference/Oblique.jpg)

## Get the scene on another machine

Use Git with Git LFS and access to the original repository. The following commands select only the LFS object needed for this scene. In PowerShell replace the first environment assignment with `$env:GIT_LFS_SKIP_SMUDGE='1'` before cloning, then clear that variable with `Remove-Item Env:GIT_LFS_SKIP_SMUDGE` before pulling LFS.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch codex/isaac-stock-center-v1 https://github.com/cmoaDij/Automatic-Sorting-Station-sim.git
cd Automatic-Sorting-Station-sim
git lfs pull --include="RealScene/**/assets/baseline/cad_revision_06/automatic_sorting_station.usdz"
```

The CAD package SHA-256 is `ec76b99a5d1da7228d343c16eb6fed4fa8d4cf901f088d6492c386895fad9b19`. The repository ZIP alone may leave pointer files. No submodule is needed for the scene check. Other historical experiments use additional LFS assets.

Use a **separate** Python environment with NumPy and OpenUSD for the following commands. The offline authoring check used Python 3.12 and OpenUSD 26.11. Keep pip usd-core out of the Isaac interpreter. The existing [Isaac dependencies](../tasks/automatic_sorting_station/requirements-isaac.txt) target Isaac Sim 5.1.0 on Linux. Check the actual installation, driver, RTX rendering and PhysX device on the destination machine.

```bash
python -m pip install numpy usd-core
python isaac_stock_center/station.py --tips stock --check
python isaac_stock_center/station.py --tips stock --source B/F6 --destination A/F5 --out outputs/isaac_reverse.usdc
```

The second order creates a separate initial inventory before simulation. The generator refuses to overwrite a USD. Use a fresh path on the same drive as the checkout. The source address identifies the requested target, the destination determines the one vacancy. Runtime task dispatch must also call `station.order` before executing any order.

## What changed

| Item | V4 reference in table coordinates |
| --- | --- |
| Workstation | Z up, metres. Preserve the base tilt and the parked opposite Piper-X. Active base and adapter move +75 mm in Y and +13 mm in Z. The world-side fixed joint anchor moves with the base. |
| Scanner | Translate its whole hierarchy by -50 mm in Y toward the active arm. ReadingView ends at (545.5, -171, 888) mm. Keep X unchanged. |
| Plates | Original 602 × 902 × 13 mm plate shifts +16 mm in Y. Added 602 × 302 × 13 mm perforated plate. The top is at Z 773 mm. Seam Y -171 mm passes between the scanner pads, one pad per plate. The new footprint and 14 mm rear overhang are nominal. |
| Gripper and lids | Stock registered fingers. Both lids start 145° open with the original pivots. Joint travel is -20° to 125° in the original hinge convention. No additional lid lock. |
| Inventory | Two 10 × 10 racks, 199 dynamic vials, one vacancy. Only rows B C D E F G H J and columns 2–9 are eligible on either end. Keep the 72 outer-ring vials in place. |
| Wrist RGB | `/World/Workstation/Robot/flange_link/SDKFlange/WristCamera/OpticalView`. Compare the 640 × 480 render with the calibrated wrist settings in the source XML. |
| Side D415 | `/World/Cameras/SideD415`, 1280 × 720 RGB, 42° vertical field of view. Optical center (413.175, -362.209, 1105.975) mm. 300 mm post and 30° downward pitch. Eleven static collision envelopes come from the V4 XML. [Pose](reference/camera.json) |
| Overhead | Preserve `/World/Cameras/Overhead`. The [historical TopCamera record](../MyResults/M2/top_camera_20261210/README.md) references a missing `station_top_camera.usda`. No calibrated D455 was supplied. If recovered, use the full registered top-camera stage as `--base` with a fresh `--out`, and check that its camera transform is unchanged. |

## Two different simulation paths

**Isaac Sim** — Inspect the composed USD first. The inherited Physics scene uses the old CPU profile. Pressing Play does not configure the M2 GPU runner. For GPU work reuse `prepare_sort_world` in [m2_sort.py](../tasks/automatic_sorting_station/m2_sort.py) and the existing [GPU PGS configuration](../tasks/automatic_sorting_station/m2_physics.py) at 480 Hz physics, 120 Hz control and 30 Hz observation. Inspect contact buffers and runtime collider conversion after reset. Use an explicit scene path and a single environment first.

The older defaults in `m2_layout.CURRENT_SCENE` and `m2_startup.run` reference a missing overhead layer and `registered_sort_route.json`. Some old runners expect 115 vials. Do not reuse those defaults, recreate the vacancy twice, or replay old joint routes. Recompute the survey and IK in the relocated base frame. The initial authored robot pose is not a newly validated survey. The V4 reference [station.json](../mujoco_sim/models/m2_registered/station.json) contains the updated `geometry.base_from_rack`. An independent static comparison of the plate, base, 200 slots and stand does not prove dynamic parity.

**MuJoCo reference** — The complete mounted V4 model and meshes live under `mujoco_sim/models/m2_registered`. The source snapshot contains the gripper, task, RGB, tracker, parallel sampler, legacy PPO and D415 CAD code. Use the command below in a private Linux Python 3.11 environment. The old V4 profile would select a separate archive without the D415. Older PPO modules and pick plans used slim tips. Their private run directories and checkpoints are excluded.

```bash
cd mujoco_sim
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
source ./env.sh
timeout -k 2s 56s python -m vial_stock_center_v4 --tips stock --source A/F5 --destination B/F6 --out "../outputs/mj_stock_$(date +%s)"
```

The normal stock wrapper selects 720 Hz physics, 120 Hz control, 30 Hz observations and opens the lids at reset. Loading the XML by itself skips these steps. The GPU PGS time base is different. Preserve durations, contact checks and terminal sample counts when porting.

## Evidence and limits

- OpenUSD static inspection passed A/F5 → B/F6, B/F6 → A/F5 and A/B2 → B/J9 with no unresolved dependencies. Order validation across 200 × 200 strings accepted 16,256 distinct interior pairs including same-rack pairs. This only tests the selector.
- The [fresh Linux MuJoCo check](reference/mujoco_af5_bf6.json) from the packaged sources completed A/F5 → B/F6. Lift was 35.921 mm, hold was 360 physics ticks, divider contact was zero and all 199 vials were supported at the end.
- [Previous MuJoCo results](reference/transfers.csv) cover 128 matching-address and 12 mixed cross-rack orders using the privileged controller. These trials do not measure Isaac, PPO or real hardware performance.
- RTX images, PhysX dynamics, controller transfer and real camera calibration remain unverified. Use [the next-machine instructions](PROMPT.md).
