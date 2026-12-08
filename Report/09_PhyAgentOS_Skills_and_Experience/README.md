# PhyAgentOS skill orchestration and experience recall

PhyAgentOS records which skill was selected, its observation, and the station's result. Qwen3-VL-2B selected skills during two independent F1-to-H2 trials in Isaac. The second trial retrieved the first episode before choosing pickup. The station controller executed the motion and verified the release. [First model episode](first_model_episode.json) · [Second model episode](recalled_episode.json) · [Decisions and simulator receipts](recalled_episode_decisions.jsonl)

| Trial or review | Result |
| --- | --- |
| First model-driven episode | F1-to-H2 placement verified, 0.997 mm lateral error |
| Second model-driven episode after recall | F1-to-H2 placement verified, 0.188 mm lateral error |
| Independent obstruction trial with an offline selector | Joint-current and jaw-force checks stopped insertion. The controller retained the vial, reobserved, and accepted the retry at 0.280 mm lateral error. Two task revisions were recorded. |
| Experience review | Initial reflections failed schema validation. A later review processed both model episodes, which supported one workflow candidate in collection. Zero lessons were active. |

The offline Qwen replay of saved obstruction frames selected reobservation and then proposed placement. Its final assessment claimed success before a fresh native receipt. The replay issued no robot commands. [Obstruction decisions and receipts](obstruction_recovery_decisions.jsonl) · [Verified retry receipt](obstruction_recovery_placement.json) · [Experience review](experience_review.json) · [Original integration record](../../tasks/automatic_sorting_station/station_agent/research.md)

![Held vial after pickup in the model-driven recall episode](recalled_episode_camera.jpg)

[Recall placement receipt](recalled_episode_placement.json) · [Obstruction-retry camera image](obstruction_recovery_camera.jpg) · [Video assembled from the model-driven recall episode's keyframes](qwen_recalled_episode_keyframes.mp4)
