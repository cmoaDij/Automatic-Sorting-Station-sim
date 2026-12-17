# Collision workspace for 192 replicas

The first 192-station single-context control ran out of PhysX narrow-phase collision stack storage during warmup. The GPU still had free memory. The scene's default stack was 67,108,864 bytes. The first [native error](../../outputs/isaac_stock_center_v2/047_rate192_material/run.log) requested at least 69,461,904 bytes and explicitly reported lost contacts. That run was stopped. None of the 192 assignments was credited.

The [patch](stack.patch) reserves the next power of two, 134,217,728 bytes, on the physics scene before the first reset. It prints the original and requested capacity and checks the live API attribute after settling. The other contact capacities retain their existing per-station scaling. The change affects temporary storage only. Geometry, active collision shapes, contact response, solver settings, control, scoring and motion records retain their original implementations. The five native counters in the v2 throughput table do not include the collision stack. A native overflow message invalidates a run regardless of those counters.

The base is the same 24-file snapshot used for the other timing controls. Generate a new directory with the script or use the exact archived copy under `intake/stack_v1/code`. See the [evidence](../../outputs/isaac_stock_center_v2/intake/stack_v1/README.md).

```bash
v=isaac_stock_center/v2
out=outputs/isaac_stock_center_v2
m="$out/intake/material_v1"
export STATION_GPU=0
export STATION_VERSION="$out/intake/replay_stack"
isaac_stock_center/v2_3/prepare.sh "$STATION_VERSION"
cmp "$STATION_VERSION.sha256" "$out/intake/stack_v1/code.sha256"
"$v/trial.sh" short repeat_stack_lift --scene "$m/BG7_AG7.usda" --source B/G7 --destination A/G7 \
  --seed 0 --until liftoff --start grasp
"$v/offline.sh" audit "$out/repeat_stack_lift"
"$v/trial.sh" short repeat_stack_16 --scene "$m/visual.usda" --orders "$out/orders/rate16.csv" \
  --seed 0 --until survey
"$v/offline.sh" audit "$out/repeat_stack_16"
```

After verifying the probes, use the same 192 orders, [shared material definitions](../v2_1/README.md), seed and full horizon as 047. Monitor the native log from startup. A single dropped contact is enough to stop the experiment.

```bash
"$v/trial.sh" acceptance repeat_stack_192 --scene "$m/visual.usda" --seed 0 --until place \
  --orders "$out/orders/rate192.csv"
f="$out/repeat_stack_192"
"$v/offline.sh" verify "$f" > "$f/verification.json"
"$v/offline.sh" review "$f" > "$f/readback.json"
"$v/offline.sh" stand "$f" > "$f/stand_cad.json"
"$v/offline.sh" timing "$f"
```
