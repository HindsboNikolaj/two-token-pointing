# Self-replay: training stage 2

The released model answers 17,205 selected prompts. Kept answers are mixed with the same number of pointing examples, then the first-stage adapter trains for one more epoch. The four numbered files implement staging, answering, mixing and training.

`data/manifests/self_replay_prompts.tsv` records the selected public prompt identities. It does not contain prompt text, photos or answer records. Stage 1 therefore requires three selected prompt JSONL files and their image files supplied separately. Each row needs `id`, `dataset`, `skill`, `prompt`, and `image` (null for text-only examples). The input workflow for those source records is still being ported; the manifest alone cannot recreate them. This section is a recipe requiring those files, a released-model endpoint, a first-stage adapter and a GPU. It cannot run from the released repository alone.

After supplying the prompt batches, set `BATCH1_PROMPTS`, `BATCH2_PROMPTS`, `BATCH3_PROMPTS`, `BASE_URL`, `RELEASED_MODEL`, `SFT_ADAPTER`, `POINTING_TRAIN`, and `POINTING_VAL`, then run `bash train/self_replay/run_all.sh MODEL_KEY`. `WORK_DIR` optionally changes the output directory. `BASE_URL` is an OpenAI-compatible `/v1` endpoint. The three prompt files together must contain 17,205 rows with local image paths where applicable.

For individual steps, `python train/self_replay/1_build_prompts.py --help`, `python train/self_replay/2_answer_with_released_model.py --help`, `python train/self_replay/3_mix_with_pointing_set.py --help`, and `python train/self_replay/4_train.py --help` show their inputs.
