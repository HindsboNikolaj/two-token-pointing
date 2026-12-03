#!/usr/bin/env bash
set -euo pipefail
model=${1:?usage: bash train/self_replay/run_all.sh MODEL_KEY}
: "${BASE_URL:?set BASE_URL to the OpenAI-compatible /v1 endpoint of the released model}"
: "${RELEASED_MODEL:?set RELEASED_MODEL to the released base model or local snapshot}"
: "${SFT_ADAPTER:?set SFT_ADAPTER to the one-epoch coordinate-token adapter}"
: "${POINTING_TRAIN:?set POINTING_TRAIN to the pointing train.jsonl}"
: "${POINTING_VAL:?set POINTING_VAL to the pointing val.jsonl}"
: "${BATCH1_PROMPTS:?set BATCH1_PROMPTS to the selected first-batch prompt JSONL}"
: "${BATCH2_PROMPTS:?set BATCH2_PROMPTS to the selected second-batch prompt JSONL}"
: "${BATCH3_PROMPTS:?set BATCH3_PROMPTS to the selected third-batch prompt JSONL}"
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
work=${WORK_DIR:-$root/data/cache/self_replay/$model}
mkdir -p "$work/prompts" "$work/mix"
python "$root/train/self_replay/1_build_prompts.py" --batch1 "$BATCH1_PROMPTS" \
  --batch2 "$BATCH2_PROMPTS" --batch3 "$BATCH3_PROMPTS" --out "$work/prompts"
for batch in 1 2 3; do
  dir="$work/prompts/batch$batch"
  python "$root/train/self_replay/2_answer_with_released_model.py" --mode regular --out "$dir" --base "$BASE_URL" --served-name "$model"
done
python "$root/train/self_replay/2_answer_with_released_model.py" --mode tool-calls \
  --prompts "$work/prompts/batch3/prompts.jsonl" --out "$work/prompts/batch3/tool_answers.jsonl" \
  --model "$RELEASED_MODEL" --base "$BASE_URL" --served-name "$model"
cat "$work"/prompts/batch{1,2,3}/answers.jsonl "$work/prompts/batch3/tool_answers.jsonl" > "$work/mix/answers.jsonl"
python "$root/train/self_replay/3_mix_with_pointing_set.py" --out "$work/mix" --pointing "$POINTING_TRAIN" --name "$model-self-replay"
python "$root/train/self_replay/4_train.py" --arm coord --model "$RELEASED_MODEL" \
  --init-adapter "$SFT_ADAPTER" --train "$work/mix/train.jsonl" --val "$work/mix/val.jsonl" \
  --test "$POINTING_VAL" --out "$work/adapter" --epochs 1 --lr 5e-5 --coord-sigma 2
