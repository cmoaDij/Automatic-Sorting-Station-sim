# I3 capacity study for more than 128 GPU replicas

This is an offline composition tool for the v2 headless throughput experiments. The [v2](../v2/README.md) runner, 140-order candidate and I2 assets are unchanged. The capacity study uses separate orders. Its outputs and the original failed 160-station attempt are under outputs/isaac_stock_center_v2.

## Why another input layer

The stock scene has 417 physical materials. Each of its 199 independent vials contributes a cap material and a body material. At 160 replicas that gives 66,720 definitions. In 035 the first error was a 64K PhysX material limit while registering the scene. The process received SIGSEGV before warmup. The last sampled device memory before the crash was 2,241 MiB.

The new layer binds duplicate physical targets to the first vial's two original materials **within that same station**. It only removes the duplicate PhysicsMaterialAPI declarations. Their prims, shaders and visual bindings stay in the scene. This leaves 21 physical materials per station. All bodies, initial transforms, joint properties, shapes and collider generation remain as in the input. No change is made after simulation starts.

The compiler rejects differences in material schemas or physical attributes. It resolves every collider's effective material both before and after composition using the same GPU collider conversion as the runner. It also compares root, unit scale, up axis, collider paths, conversion records and visual bindings. The work is offline. No GPU is required to build the input.

## Reproduction

Start at the project root with STATION_RUNTIME_ROOT set as in the v2 README. The following commands use a new directory. Do not replace the inputs of earlier trials.

```bash
v=isaac_stock_center/v2
out=outputs/isaac_stock_center_v2
mat="$out/new_material_check"
mkdir "$mat"
isaac_stock_center/v2_1/materials.sh "$out/scenes/BG7_AG7.usda" "$mat/BG7_AG7.usda" > "$mat/BG7_AG7.json"
isaac_stock_center/v2_1/materials.sh isaac_stock_center/v1/visual.usda "$mat/visual.usda" > "$mat/visual.json"
export STATION_GPU=0 STATION_VERSION="$out/intake/cpu_source"
"$v/trial.sh" short new_material_lift --scene "$mat/BG7_AG7.usda" \
  --source B/G7 --destination A/G7 --seed 0 --until liftoff --start grasp
"$v/offline.sh" audit "$out/new_material_lift"
```

The 208-tick probe checks the opposed loads and first lift. Compare its output against the same single-station control. Next check a full matched 16-order run with and without the derived layer, including all startup and terminal records. Then use the larger nested sets as capacity permits. Use an available GPU. The code snapshot in intake/cpu_source is the exact throughput executable from 026 and 030.

```bash
for count in 16 160; do
    trial="new_material_$count"
    "$v/trial.sh" acceptance "$trial" --scene "$mat/visual.usda" --seed 0 \
      --until place --orders "$out/orders/rate$count.csv"
    folder="$out/$trial"
    "$v/offline.sh" verify "$folder" > "$folder/verification.json"
    "$v/offline.sh" timing "$folder" > "$folder/rate.json"
    "$v/offline.sh" review "$folder" > "$folder/readback.json"
    "$v/offline.sh" stand "$folder" > "$folder/stand_cad.json"
    if [ "$count" = 16 ]; then
        "$v/offline.sh" compare "$out/030_rate16_hint" "$folder"
    fi
done
```

The comparison with the recorded trial requires the raw evidence. Use a fresh unmodified 16-order control on a machine without the old traces. The original trial observer and the three camera recordings for the 140-case review are independent of this layer.
