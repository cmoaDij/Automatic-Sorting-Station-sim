# V4 station skills and model selection

Run the commands from the repository root. [Station guide](../README.md)

## Independent V4 skills

Use `run.py --v4-skills` to let the local station controller offer pickup and placement as separate
operations. The default selector calls Responses with `gpt-6.2-sol` at medium reasoning effort. Each
request contains a checked D435 keyframe, the current slot observations and the prior function result.
The oldest contributing D435 frame sets the observation age. The controller reacquires expired
observations and rechecks the selected skill against a fresh observation before moving. Placement
aligns the held vial above the opening and monitors J2 current and measured jaw force during descent.
An empty target requires a view into the cell. The median aligned depth inside its projected
opening must lie below the rack rim. A covered opening or missing depth leaves the target unknown.
When a cap occludes the divider middles, the held-vial inspection and post-placement survey can
use their visible ends. The color estimate must agree with the independently measured depth opening.
When the hole remains unresolved, the drive can take additional views 2 mm to either side at the
clearance height. The measured hole must agree in color and depth before descent.
The native fixture uses a 0.20-second window for the two threshold crossings because the jaw response
can lag the current transient. A threshold trip stops the arm inside the motion callback. The jaws stay
closed if the transport supplies incomplete or stale feedback. The simulated H2 fixture uses a 188 mm
base-relative release height to shorten the fall, with a collision check of the full jaw opening sweep
before it removes the holding force. After retreat the gripper must be empty and the source slot clear.
Two D435 frames must show the vial still in the previously empty target cell. The camera locates the
upright rim between the observed dividers and uses the calibrated vial length to check that the
shaft extends below the opening. Each frame records the lateral offset and height error for diagnosis.
In Isaac Sim an independent check follows the picked rigid body, verifies that it spans the target
opening and has settled in contact with its floor, and checks that neither finger touches it.
Only verified transfers write `vial_placement.json`. The `--real-sequence` entry point records the scanner transaction
in SQLite. After scanning, it also measures the held vial and the destination again before invoking
the shared insertion motion. An unresolved post-release observation pauses the skill and leaves the
transfer unconfirmed. An observed wrong slot or lack of physical support fails the simulation check.

Use the Isaac Python environment and the EAIK installation in the [V4 vial run instructions](vial_workflows.md#v4-vial-sequence). The following example uses the white-table development fixture.

```bash
vial_demo=outputs/automatic_sorting_station/bench_v2_development/white_table_vial_station
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py --scene "$vial_demo/automatic_sorting_station.usda" \
  --v4-skills --source F1 --destination H2 --empty-fixture-slot --offline-selector --video \
  --output outputs/automatic_sorting_station/v4_skills_next
```

`--insertion-obstruction` adds a physical stop beneath the target opening for a V4 simulation trial with either selector.
Its simulated reset is recorded in the report when the controller reobserves after a withdrawal.
The pickup gate uses the encoder trial-lift distance, held-gripper feedback, and a D435 depth
measurement of the shaft at the gripper. The run keeps the shaft keyframes for replay.
Offline simulation measures observation age in physics time. Online selection and physical drives
measure it with a monotonic clock.
`skills.jsonl` contains every offered call, observed state and result. The video includes the wrist
and overview views and shows the active skill and the terminal result. `report.json` records the
simulation current model, grip settings and placement evidence under `outcome`. The hardware adapter
uses the commissioned camera, vial dimensions and gripper feedback. The wrist view cannot directly
observe contact with the hidden floor.

For an API key, install the OpenAI SDK in the runtime and provide `OPENAI_API_KEY` through the environment.
For ChatGPT plan usage, authorize the station in the browser with the sibling workspace's `GPT6-Control`
login tool. The workstation waits for a completed Responses stream. [Sign in with ChatGPT inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

```bash
PYTHONPATH="$PWD/../GPT6-Control/src${PYTHONPATH:+:$PYTHONPATH}" \
  ../GPT6-Control/.venv/bin/python ../GPT6-Control/scripts/chatgpt_login.py \
  --app-name 'Automatic Sorting Station' --config-dir "$HOME/.config/automatic-sorting-station"
```

Run `run.py` with `--chatgpt-plan` after the station has been granted plan usage. Keep the sibling
project's `src` directory on `PYTHONPATH` and add the credential directory to the option when using a
nondefault location.

`station_handover.prepare_station` binds the commissioned Piper/D435 transport to the same local
controller. The complete workflow additionally needs calibrated box motion, D435 body and lid
views, and the replacement load manifest. The default V4 skill invocation exercises the vial stages.
`RgbdCapture` carries the D435 exposure time and the synchronized encoder sample on the local
monotonic clock. Set `rgbd_encoder_max_skew_s` to the commissioned camera/encoder alignment limit.
`InsertionCalibration.release_height_m` is the base-relative flange height for guarded placement.
The transport binding defaults to the V4 193 mm height. A commissioned value requires clearance
for the held-vial descent, the jaw opening sweep, and the vertical retreat at that station.
During box motion the station checks D435 capture times and the earliest of the arm encoder and grip
feedback timestamps against `box_sample_max_age_s`. The timestamp check applies to support readings used
before releasing the box. For a move with `BoxMove.min_grip_force_n=None`, supply both signed vertical load
estimates in `BoxTelemetry.arm_vertical_forces_n`. The release gate uses their absolute sum, so an upward
load on one side cannot mask a downward load on the other.
Once D435 and the measured load confirm the destination support, the native drive adjusts the two
hand heights independently to reduce residual vertical force. It holds the supported box for a
second observation before opening the grip.
