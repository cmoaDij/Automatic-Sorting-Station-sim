# Running the M1 station

Open a shell at the repository root. The working sensor combines the live RTX foreground with the fitted SDGS field on CUDA. The stage names its Gaussian PLY through `/World/SDGS.station:gaussianSource`. Its relative references also resolve the December V2 geometry and an optional NuRec volume export. Keep the station in this checkout with its parent assets.

## Exercise the complete interface

Use the local Isaac Sim 5.1 and CUDA environments. Choose a new output directory per run.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
station=tasks/automatic_sorting_station
"$station/run_m1.sh" verify --output real2sim/sessions/my_m1_review
```

This command takes wrist images, moves each arm through `step`, renders both held-out camera views with and without the field, and exercises the success detector with an actual gravity release into two different cells. It also deliberately intersects a divider, recenters the tube without a retreat, tests that the supported tube still fails and resets the same environment to its source. The review fixture places the tube above each floor. It does not exercise an autonomous grasp or insertion policy.

Start Isaac's `SimulationApp` before importing the runtime. On the station task's Python path, the environment has this calling convention.

```python
from m1_env import SortingStation

env = SortingStation()
try:
    obs = env.reset(source="A1", destination="F6", seed=19, randomize_lighting=True)
    q = obs["primary"]["q_rad"].copy()
    q[0] += 0.01
    obs = env.step("primary", q, 0.014)
    pixels = env.observe()["wrist_rgb"]
    result = env.measure()
finally:
    env.close()
```

The actor receives a `uint8[480,640,3]` RGB image and each arm's six joint angles, six angular velocities, six target-minus-encoder errors and scalar jaw gap. Joint quantities use radians and seconds. Jaw gap uses metres. `step` takes a six-joint target and jaw gap for one selected arm. `measure` reads the bound vial and moving target box in the simulator. Its results are evaluator-only. It checks the requested cell, floor support, release, both grippers' withdrawal, the contact history of the insertion, and actual tip and cap displacement during a continuous 0.6 s dwell.

The launcher uses the project's local Isaac 5.1 and Isaac Lab 2.3 installations. It puts `real2sim/.tools/m1-gsplat` on the Python path for gsplat 1.5.3. On another installation with the same Isaac and CUDA versions, install gsplat into that directory using `real2sim/.tools/bin/uv pip install --no-deps --target real2sim/.tools/m1-gsplat gsplat==1.5.3`. The first use can compile its CUDA extension. On the test workstation the installed NVIDIA user libraries differ from the loaded kernel module. The launcher can use the matching process-local libraries cached in `real2sim/.tools/m1-nvidia-580.178.04` during that mismatch.

## Reproduce the photo fit and the station derivative

The host interpreter needs OpenUSD, OpenCV, SciPy and pycolmap. The reconstruction environment needs PyTorch, gsplat and plyfile. The locally checked-out 3DGRUT exporter needs its NuRec export dependencies. Run these commands from the repository root. The output directories are new derivatives.

```bash
source env.sh
agent=real2sim/configs/automatic_sorting_station/m1/agent
run=real2sim/sessions/my_m1_fit
mkdir -p "$run"
.venv/bin/python "$agent/register_sdgs.py" SDGS场景图片 "$run/capture"
.venv/bin/python "$agent/prepare_background.py" "$run/capture" "$run/masked"
real2sim/envs/recon/bin/python "$agent/train_background.py" "$run/masked" "$run/field"
PYTHONPATH="real2sim/third_party/3dgrut:$PYTHONPATH" real2sim/envs/recon/bin/python \
  -m threedgrut.export.scripts.transcode "$run/field/background.ply" \
  -o "$run/field/background.usdz" -f nurec --max-sh-degree 1
.venv/bin/python tasks/automatic_sorting_station/build_m1.py "$run/station" \
  --cameras "$run/masked/cameras.json" --background "$run/field/background.usdz" \
  --splat-source "$run/field/background.ply" \
  --drive-fit MyResults/M1/evidence/drive_gravity.json
```

Use the packaged assets to reproduce the contact results without repeating the image fit. The delivered scene authors 3,840 physics steps per simulated second, with 32 position and 8 velocity iterations. One control tick advances 128 physics steps. The report gives measured wall time for that tick. The refined solver check doubles the rate and iteration counts.

```bash
scene=MyResults/M1/station/station.usda
runner=tasks/automatic_sorting_station/run_m1.sh
"$runner" controls "$scene" real2sim/sessions/my_edge_controls
"$runner" attempts "$scene" real2sim/sessions/my_hardware_replay
"$runner" drive "$scene" real2sim/sessions/my_endpoint_check --gain-scales 1
"$runner" mechanisms "$scene" real2sim/sessions/my_box_check
"$runner" controls "$scene" real2sim/sessions/my_refinement \
  --hz 7680 --position-iterations 64 --velocity-iterations 16 --only K10_inside_gap
```

The published operating scene leaves all three boxes movable. For the refinement diagnostic only, add `--clamp-target-box` to hold B fixed and isolate rack movement from the prescribed probe trajectory.

Every contact trial saves the rack-relative motion trace and the pairwise PhysX contact summary. The latter stores sample count, most negative signed separation (zero when no negative sample occurred) and summed impulse magnitude. A nonzero contact count can include predictive contacts without supporting load. The axial fixture counts a clear approach only when the target floor carries load, the final tip is within the 47.5 µm floor tolerance, the submerged shaft fits in the opening and all reported contact separations are nonnegative. The evaluator in the full environment also checks current floor support, continuous rest and gripper withdrawal.
