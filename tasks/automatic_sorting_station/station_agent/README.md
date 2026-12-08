# PhyAgentOS for the V4 sorting station

Run the embodied agent against the existing Isaac Sim controller. Its inputs are the operator's task, current D435 frames, the controller's measurements, the skills offered for that observation and experience from earlier development runs. Its output is one of the offered calls. The controller takes a fresh observation before moving and verifies the resulting grip, placement or box state.

## Integration contract

- Use the released MIT-licensed `PhyAgentOS-ai==1.2.0` in a separate Python environment. Isaac keeps its existing Python and native libraries.
- Record a native AgentTask for each simulation run. Keep revisions, tool admissions, observed results and visual evidence together. A recoverable obstruction can start another revision of the same task. A pause, an unknown effect or a failed physical check cannot certify the task.
- Scope experience by station workflow, scene and decision mode. Keep offline-selector runs distinguishable from model decisions. Prior outcomes and lessons advise the next decision. The existing acceptance checks determine completion.
- Use development fixtures and existing local inference authorization for verification. Retain adverse results. Real validation remains pending.

The source for the adapter is the [upstream release](https://github.com/PhyAgentOS/PhyAgentOS-core/releases/tag/v1.2.0), revision `35d9c6de1b5208533a969dcce0ae763a86561c0c`. Its [task verification contract](https://github.com/PhyAgentOS/PhyAgentOS-core/blob/v1.2.0/docs/en/01-framework-introduction.md) and [experience lifecycle](https://github.com/PhyAgentOS/PhyAgentOS-core/blob/v1.2.0/docs/en/05-agent-experience-and-skill-evolution.md) describe the interfaces used here. The upstream Piper X example uses MuJoCo. This adapter uses the measured V4 scene and the station's Isaac skill implementations.

## Install and run

Run these commands from the repository root. The station needs the existing Isaac environment and the EAIK inverse-kinematics package used by the [V4 vial workflow](../docs/vial_workflows.md#v4-vial-sequence). Install the upstream agent in its own environment once.

```bash
python3.12 -m venv .venv-phyagentos
.venv-phyagentos/bin/python -m pip install \
  -r tasks/automatic_sorting_station/station_agent/requirements.txt
```

This example uses the local white-table fixture. Each invocation creates a new run. `--insertion-obstruction` adds a removable stop for a native simulation recovery trial with either the offline selector or a live model. The fixture retracts the stop during reinspection. The next motion still requires observed clearance.

```bash
station_outputs="$PWD/outputs/automatic_sorting_station"
fixture="$station_outputs/bench_v2_development/white_table_vial_station/automatic_sorting_station.usda"
export PYTHONPATH="$station_outputs/bench_v2_development/deps${PYTHONPATH:+:$PYTHONPATH}"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python tasks/automatic_sorting_station/run.py \
  --phyagentos --offline-selector --insertion-obstruction --empty-fixture-slot \
  --scene "$fixture" --source F1 --destination H2 --gpu 1
```

For model decisions, use the same run command with `--phyagentos --empty-fixture-slot` and the same scene and route. Put the station's [Responses SDK](../docs/v4_skills.md#independent-v4-skills) on the Isaac Python path. The development installation here has it in `$station_outputs/vlm_skills/responses_deps`. Use a configured `OPENAI_API_KEY`, or the existing station registration with `--chatgpt-plan`. For a compatible local service, set `OPENAI_BASE_URL` to its Responses API base URL, use the service's own API key setting, and pass its served model name with `--agent-model`. By default the visual planner and post-task reviewer share that model. `SORTING_PAOS_PYTHON` overrides the worker interpreter. `--agent-memory` selects a different development memory directory.

### Run the local open-weight VLM on this workstation

The development installation includes Qwen3-VL-2B and the CPU llama.cpp server in the [local setup directory](../../../outputs/setup/station_vlm/qwen3-vl-2b-b12898/). Its receipt identifies the upstream artifacts and hashes. Start the model in one terminal. Set `STATION_VLM_PORT` to an available local port if needed.

```bash
vlm_dir="$PWD/outputs/setup/station_vlm/qwen3-vl-2b-b12898"
"$vlm_dir/llama-b12898/llama-server" -m "$vlm_dir/Qwen3VL-2B-Instruct-Q4_K_M.gguf" \
  --mmproj "$vlm_dir/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" --alias qwen3-vl-2b \
  --host 127.0.0.1 --port "${STATION_VLM_PORT:-8080}" --api-key local-development \
  --jinja --parallel 1 -t 10 -tb 16 -c 22528 -ngl 0 --temp 0 --no-ui
```

Run the station in a second terminal using the same port. The RTX device renders the station and the local CPU serves both model requests.

```bash
station_outputs="$PWD/outputs/automatic_sorting_station"
export PYTHONPATH="$station_outputs/bench_v2_development/deps:$station_outputs/vlm_skills/responses_deps${PYTHONPATH:+:$PYTHONPATH}"
OPENAI_BASE_URL="http://127.0.0.1:${STATION_VLM_PORT:-8080}/v1" OPENAI_API_KEY=local-development \
  OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python tasks/automatic_sorting_station/run.py \
  --phyagentos --agent-model qwen3-vl-2b --empty-fixture-slot --source F1 --destination H2 --gpu 1 \
  --scene "$station_outputs/bench_v2_development/white_table_vial_station/automatic_sorting_station.usda"
```

### Use a separate text reviewer

For the tested two-model configuration, Qwen3-VL-2B chooses camera-based actions and Qwen2.5-7B-Instruct reviews completed episodes. Add `--agent-reflection-model qwen2.5-7b-instruct` to the station command. A service that serves both models can use the same Responses endpoint. On this workstation, start the optional text reviewer in a second terminal using the [verified text weights](../../../outputs/setup/station_vlm/qwen2.5-7b-instruct-q4_k_m/installation.json).

```bash
vlm_dir="$PWD/outputs/setup/station_vlm/qwen3-vl-2b-b12898"
text_dir="$PWD/outputs/setup/station_vlm/qwen2.5-7b-instruct-q4_k_m"
"$vlm_dir/llama-b12898/llama-server" \
  -m "$text_dir/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" --alias qwen2.5-7b-instruct \
  --host 127.0.0.1 --port 8091 --api-key local-development --jinja -c 16384 -ngl 0 --temp 0 --no-ui
```

In the station terminal, set `STATION_REFLECTION_BASE_URL=http://127.0.0.1:8091/v1` and `STATION_REFLECTION_API_KEY=local-development` in the environment. The actor uses its own endpoint. The run contract records the separate reviewer in its memory scope. A fresh scope starts without lessons from older configurations.

## Follow one decision

1. Isaac sends current camera images, measured state and the station's skill offers. Each checkpoint identifies the current subgoal, the ones already verified and the remaining contracted steps. The model sees the previous decision's first selected image alongside the current views, the observed steps of this task and up to five relevant past cases. Box decisions use the last directed view of each target, the latest auxiliary camera views and the vial survey when applicable. The observation records their source frame indices. The controller uses the full sequence for stability, age and verification. When no indexed cases match the current subgoal, the planner falls back to up to five recent native episodes.
2. The model can request a fresh view while motion is available. A visibly lost grip or a previously confirmed placement that has moved triggers replanning. When reinspection leaves the same measured blockage or missing prerequisite, the worker offers a pause. Cleared prerequisites allow the pending skill. The native coordinator records revisions and the station checks the live state again immediately before motion.
3. Inspect `phyagentos/decisions.jsonl` for the checkpoint state, available actions, recalled cases, planner assessment and subsequent receipt. The `verified` list records earlier receipts. The current view can show that an earlier result has since regressed. Read `skill` for the actual selected call and its receipt for the outcome. Model explanations can repeat an earlier step. `observations/` links each sequence number to measured state and original JPEGs. The native coordinator writes each revision's evidence under `artifacts/station/`.
4. `phyagentos/task.json` preserves all revisions. `summary.json` reports the task verdict and the separate reflection-job status. A completed simulation task may still have a pending or failed reflection job. The summary links the experience SQLite database, shared by compatible runs. Model runs and offline tests have separate stores. The model can propose a lesson, subject to the upstream evidence rules.

The [PragmaBot memory design](https://github.com/leggedrobotics/pragmabot) informs how each run accumulates observed steps and distills them into cases. Inspect `phyagentos/experience_cases.json` for the subgoal, problem, subsequent actions, measured outcome, native episode ID and journal references. After PhyAgentOS saves the episode, the worker indexes its cases in a separate transaction in the same database. Retrieval matches the current subgoal, prioritizes the same observed problem, then the same route, then recency within the existing station scope. PhyAgentOS separately reviews proposed general lessons. An interrupted run with an inconclusive verdict preserves its journal and last verified subgoals. PhyAgentOS excludes such a run from reusable episodes.

During placement, a new obstruction receipt plus a measured retained grip triggers a second lookup of active lessons. For a lesson with `when_observed` conditions, the worker checks each named field against the current measurement, matches the recorded alarm and checks the exclusions. A missing field leaves that lesson out of the decision. The journal lists the returned lesson IDs. The reviewer checks new proposals against recorded observations and eligible prior lessons in the same scope. The station controller owns motion admission.

The [VoLoAgent subgoal monitor](https://github.com/NVlabs/VoLoAgent/tree/main/vlm_orchestrator/strategies) informs the comparison of successive checkpoint views. Here the task contract supplies the ordered subgoals. Each model request labels the previous and current images and ends with the current measurements and what changed. The planner can request another view, continue the pending motion or pause using the current offer. Fresh local receipts confirm advancement. The station's motion implementations and physical acceptance checks determine what the robot can execute and what actually happened.

When a model run has a failed reflection, the recorded episode and its evidence are available for another review. With the original model service running and its connection configured, run the following from the repository root. Supply a new output directory. The review targets the existing episode ID, skips completed jobs and writes a separate receipt. Original run reports keep their historical status.

```bash
PYTHONPATH="$PWD/tasks/automatic_sorting_station${PYTHONPATH:+:$PYTHONPATH}" \
  .venv-phyagentos/bin/python -m station_agent.review /path/to/run/phyagentos \
  --output /path/to/new-review
```

The native verdict and revision history fix the episode classification. A recovered failure is a mixed episode. The model can propose an update to the activated station skill. The upstream checks decide which proposals gain independent support. The model's post-task reflection has its own 180-second timeout. The station checks a live visual decision against its 60-second observation lifetime before motion.

For the two full-load box workflows, the worker also retrieves [station procedures](../../../outputs/automatic_sorting_station/vlm_skills/knowledge/) for the 100-vial development context through the repository's evidence-checked lookup. Each carries its applicability, limitations, negative results and revision. The immutable task evidence and measured predicates control acceptance.

The [native station validation](../../../outputs/automatic_sorting_station/phyagentos/validation/all-modules-za0qz6ei/research.md) records an original-start six-step exchange, final photographs, physical placement and blockage witnesses, and the automatic synthesis and retrieval of scoped experience. It also records the green box's measured slip and the cases where the controller paused.

The [experience and subgoal validation](../../../outputs/automatic_sorting_station/phyagentos/validation/memory-progress-POZbAN/research.md) records the matched controls, independent station runs, model replays and observed failures. Its [procedural candidate](../../../outputs/automatic_sorting_station/phyagentos/knowledge/station_checkpoint_experience/0001.json) pins this evidence. The [earlier framework comparison](research.md) and [vial recovery candidate](../../../outputs/automatic_sorting_station/phyagentos/knowledge/station_phyagentos_vial_recovery/0001.json) document the baseline. The [station result guide](../docs/results.md) covers the remaining experiment families.
