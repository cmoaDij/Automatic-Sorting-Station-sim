# Stock V4 transfer and wrist / overhead alignment for MuJoCo

This archive is for local simulation only. Unpack in a writable directory. It contains the registered D415 runtime, four TorchScript inference files, their Python wrappers and dependencies from this checkout, two example CSVs and SHA-256 digests. It does not control hardware. Keep the private station assets inside the authorized workspace.

## Run a fresh episode

Use Linux, Python 3.11, the compatible NVIDIA driver and EGL, with the package versions listed in `versions.txt`. On the training host the existing private environment works. No environment is relinked or installed by the runner. From the unpacked directory, choose a new output path for each execution.

```bash
sha256sum --quiet -c SHA256SUMS
timeout -k 2s 56s bash replay.sh direct AB2 BJ9 results/direct
timeout -k 2s 56s bash replay.sh scan AB2 BB2 results/scan 152.75
```

An address contains the rack, row and column. Both racks have interior rows B C D E F G H J and columns 2 through 9. The final scan argument is an initial printed-label yaw in degrees for the simulator. The policy cannot see that argument. The first start unpacks a local runtime under `cache`. Run the first invocation alone. The wrapper never retries with another policy. Any rejection returns a nonzero exit. Inspect `report.json` for the original station decision, including the first failure. The control interval is 1/120 s. Physics runs at 720 Hz. Recurrent actions are sampled at 30 Hz. Reported time in trajectories is simulation time.

## Four inference modules

Use the direct Place actor after direct transport. Use the post-scan Place actor after overhead inspection and reading. Their tilt actions have different scales. Both operate with wrist RGB, side D415 RGB, order, issued commands and recurrent state. The source address chooses a learned seating correction. The wrist survey registers both racks and the side view confirms the lift. The planner uses known pitch, cap plane and tool and camera geometry.

The separate scanner actor receives only two crops of synchronized RGB at a specifically commanded pose. Use `vial_scan_wt_v2.bearing.plan` with the two full uint8 RGB frames. The input order is wrist then Overhead, both 640 by 480. The script crops a 52 by 45 wrist region and a 24 by 27 top region. The exported module uses the tube outline to register the 12 by 9 top crop within a four-pixel search radius before predicting a heading. The actor picks a relative joint 6 angle for the original fixture. It does not output an absolute real robot command. Never feed the command to a robot. The entire short list of candidate headings is chosen before descending into the read plane.

The simulator includes a virtual barcode device with private optics. The supervisor can see only a string or an empty receipt, can accept a matching string, try a precomputed offset or stop. The device's internal pixels and features never enter the learned policy. Any returned wrong identity stops the transfer. Only `wrist.png` and `top.png` are saved as scan exposures. Other logs include physical state for audit.

The printed ID is synthesized from the source address. The two racks are densely occupied with one intended vacancy. Each order is a new simulation. The overhead pose, lens and lab illumination have no verified real calibration. The camera crops, gripper slip and decoder model all require validation against real measurements. This archive includes no robot driver or deployment authorization. Preserve all notices with the registered station assets.
