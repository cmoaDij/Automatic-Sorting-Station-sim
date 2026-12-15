# Wrist motion replay

Run on leaf under mujoco_sim. Keep each test in a fresh directory. These commands operate on an archived strict transfer and capture no new dynamics. Run the single-order probe first. Use the same guard for each additional destination.

```bash
source env.sh
export PYTHONPATH=.m2_deps:$PYTHONPATH MUJOCO_EGL_DEVICE_ID=0
work=$(mktemp -d -p runs/track_v2 replay.XXXXXXXX)
timeout -k 2 55 python -m vial_track_v2.render BF6 "$work/pilot" --tips slim --probe
timeout -k 2 55 python -m vial_track_v2.render BF6 "$work/BF6" --tips slim
timeout -k 2 55 python -m vial_track_v2.evaluate "$work/results" "$work/BF6"
```

The two endpoint clips are scored separately from the full moving-cap track. See tracker.py for image processing, render.py for the offline labels and evaluate.py for metrics. The survey module comes from vial_rgb_eval_v2. The demonstration above uses the current adaptive detector. The previous version and its recheck are documented in runs/track_v2/delivery/RESULTS.md.

The media and flow-comparison scripts package the original experiment directory layout and intentionally require fresh output filenames. Under runs/track_v2, each destination is named directly, with results in probe_eval/{BF6,AK10} and probe_eval2/{AF5,AF1,BF1,BK10}. Pass those relative results directories to videos.py, compare_flow.py and then flow_video.py. The summary script expects a flat delivery directory with one destination subfolder per order. Its video checks decode the complete unmarked and primary annotated recordings. The separate flow comparison videos were also decoded in full during delivery.
