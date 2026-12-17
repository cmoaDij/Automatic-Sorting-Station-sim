# Stock V4 policies for MuJoCo

This archive is for local simulation only. Unpack in a writable directory. It contains the registered D415 runtime, four TorchScript inference files, their Python wrappers and dependencies from this checkout, two example CSVs and SHA-256 digests. It does not control hardware. Keep the private station assets inside the authorized workspace.

## Run a fresh episode

Use Linux, Python 3.11, the compatible NVIDIA driver and EGL, with the package versions listed in `versions.txt`. On the training host the existing private environment works. No environment is relinked or installed by the runner. From the unpacked directory, choose a new output path for each execution.

```bash
sha256sum --quiet -c SHA256SUMS
timeout -k 2s 56s bash replay.sh direct AB2 BJ9 results/direct
timeout -k 2s 56s bash replay.sh scan AB2 BB2 results/scan 152.75
```

An address contains the rack, row and column. Both racks have interior rows B C D E F G H J and columns 2 through 9. The final scan argument is an initial printed-label yaw in degrees for the simulator. The policy cannot see that argument. The first start unpacks a local runtime under `cache`. Run the first invocation alone. The wrapper never retries with another policy. Any rejection returns a nonzero exit. Inspect `report.json` for the original station decision, including the first failure. The control interval is 1/120 s. Physics runs at 720 Hz. Recurrent actions are sampled at 30 Hz. Reported time in trajectories is simulation time.

The four exports must keep their separate roles. Use the direct Place actor for transport between racks, and the post-scan Place actor after the longer transport via the reader. They use different tilt units. Reader images are confined to the separate Scan behavior. The two transfer actors receive RGB, the ordered slot pair, their own command history and recurrent memory. The planner uses known pitch, cap plane, tool and camera calibration. It uses a wrist survey to register both lattices and compares two D415 frames before transfer. The reader actor uses a horizontal ink profile from actual reader RGB plus issued turns. Full simulator state is reserved for dynamics, rendering, training supervision, inspection and rejection.

The archived matching and mixed-order tests each use one fixed simulated cell, with the target vacancy already present and no domain perturbations beyond the printed azimuth. Accuracy in a physical setup, camera timing, lens behavior, cap friction, motor feedback and the scanner interface remain untested. Do not infer real-world placement tolerances from the simulated distances. The runtime includes its original license and notices.
