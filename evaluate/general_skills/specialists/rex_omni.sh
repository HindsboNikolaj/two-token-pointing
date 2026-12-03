#!/usr/bin/env bash
# rex_omni.sh <card> pilot|full   (Rex-Omni evaluation)
# Rex-Omni through the Transformers slow-tokenizer shim (fm-locate-eval image, 2 workers x batch 8, FlashAttention 2,
# repetition penalty 1.05): P1 pointing (PointArena 982 + COCO absent 500), then D1 drift (vision 2,765 + text 1,860).
# pilot: 50 point items + 30 vision + 20 text into runs/pilot/rexomni/, prints s/request and projected A100 hours.
# full: P1 -> point/answers/rexomni.jsonl (+ scores), D1 -> drift/runs/rexomni/{vision,text}.json. Caps: P1 1.0 h, D1 2.5 h
# (timeout per part; a hit = NOTE + stop). GSM_SUBSET=1 -> GSM8K on the declared 500 subset.
CARD=${1:?card}; MODE=${2:?pilot|full}
source evaluate/general_skills/common.sh
PORT=${EVAL_PORT:?set EVAL_PORT}; NAME=source-rexomni-g$CARD
trap 'stop_server; note "rexomni $MODE stopped on a signal"; exit 143' TERM INT
card_gate "rexomni $MODE" || exit 1
S=$(utc); t0=$(date +%s)
start_shim $NAME $PORT rexomni $REX ${REX_WORKERS:-2} ${REX_BATCH:-8}
wait_up $PORT $NAME 900 || { note "rexomni shim failed to start"; stop_server; ledger rexomni-$MODE $S $(utc) "server-fail"; exit 1; }
LOAD=$(( $(date +%s) - t0 )); note "server UP $NAME (load ${LOAD}s)"
if [ $MODE = pilot ]; then
  O=$R/runs/pilot/rexomni; mkdir -p $O; rm -f $O/point.jsonl
  a=$(date +%s); point_run rexomni $PORT $NAME $O/point.jsonl 1800 --limit 50; tp=$(( $(date +%s) - a ))
  a=$(date +%s); drift_vision $PORT $NAME pilot-rexomni $O $R/drift/pilot30_manifest.json 1800; tv=$(( $(date +%s) - a ))
  a=$(date +%s); drift_text $PORT $NAME $O 1800 --limit 20; tt=$(( $(date +%s) - a ))
  stop_server; ledger rexomni-pilot $S $(utc) "pilot 50 point + 30 vision + 20 text"
  J=$(project rexomni $LOAD point=$tp/50/1482 vision=$tv/30/2765 text=$tt/20/${TEXT_FULL:-1860})
  note "PILOT rexomni: $J; answers $O (check point.jsonl parses: $PY $R/point/score_points.py --family rexomni --answers $O/point.jsonl --out $O/point_score)"
  $PY $R/point/score_points.py --family rexomni --answers $O/point.jsonl --out $O/point_score > /dev/null 2>&1
  exit 0
fi
O=$R/point/answers; mkdir -p $O $R/drift/runs/rexomni
point_run rexomni $PORT $NAME $O/rexomni.jsonl 3600; rc1=$?
[ $rc1 = 124 ] && note "P1 hit its 1.0 h cap (answers so far kept; resumable)"
drift_vision $PORT $NAME drift2-rexomni $R/drift/runs/rexomni $R/drift/drift2_manifest.json 5400; rc2=$?
drift_text $PORT $NAME $R/drift/runs/rexomni 5400 "${GSM_ARGS[@]}"; rc3=$?
[ $rc2 = 124 ] || [ $rc3 = 124 ] && note "D1 part hit its cap (vision rc $rc2, text rc $rc3)"
stop_server; E=$(utc); ledger rexomni-full $S $E "P1 rc $rc1, D1 vision rc $rc2, text rc $rc3"
$PY $R/point/score_points.py --family rexomni --answers $O/rexomni.jsonl --out $R/point/scores_rexomni > /dev/null 2>&1
note "rexomni full done $S -> $E (P1 rc $rc1, D1 rc $rc2/$rc3); scores point/scores_rexomni.md; drift answers drift/runs/rexomni/"
