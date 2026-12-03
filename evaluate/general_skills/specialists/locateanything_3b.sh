#!/usr/bin/env bash
# LocateAnything evaluation driver: <card> pilot|full
# 1) Runs the 20 listed COCO absent items with locate_absent.py --mode slow in one worker.
#    Answers for the other 480 items are in locate_all.jsonl; scores are in point/scores_locate.md.
# 2) D3: LocateAnything drift through the shim (locate backend = locate_absent.py's slow greedy path; 4 workers, as
#    four per card). Early stop: the first 30 vision answers; if >= 50% are boxes (<ref>/<box>)
#    instead of answers, that is the finding and the rest of D3 is skipped. Text benchmarks get a blank white image
#    (its generate() requires one): labelled.
# 3) D4: Qwen2.5-3B-Instruct, vLLM 0.30, text only (GSM8K + IFEval).
# pilot: 5 COCO items, 30 vision + 20 text on LocateAnything, 20 text on Qwen2.5-3B. Caps: D3 2.5 h, D4 0.5 h.
CARD=${1:?card}; MODE=${2:?pilot|full}
source evaluate/general_skills/common.sh
PORT=${EVAL_PORT:?set EVAL_PORT}; L=data/cache/model-runs/full-accuracy-eval/locate
trap 'stop_server; note "locate $MODE stopped on a signal"; exit 143' TERM INT
card_gate "locate $MODE" || exit 1
P=$R/runs/pilot; [ $MODE = pilot ] && { CO=$P/locate-coco; LIM="--limit 5"; } || { CO=$R/locate/coco20-answers; LIM=""; }
mkdir -p $CO; S=$(utc)
NAME=source-locate-coco-g$CARD; SERVER=$NAME
docker rm -f $NAME > /dev/null 2>&1
docker run --rm --name $NAME "${DOCKER_COMMON[@]}" --gpus "\"device=$UUID\"" -v $L:$L:ro \
  -v "${COORDPOINT_COCO_ROOT:?set COORDPOINT_COCO_ROOT}:${COORDPOINT_COCO_ROOT}:ro" --entrypoint python \
  $LOCATE_IMAGE $L/locate_absent.py --requests $R/locate/coco20_requests.json --out $CO --mode slow --worker 0 --workers 1 $LIM \
  > $CO/run.log 2>&1; rcc=$?; SERVER=""
note "locate COCO absent items rc $rcc: $(cat $CO/answers.slow.w0.jsonl 2>/dev/null | wc -l) answers in $CO"
if [ $MODE = full ]; then
  $PY $R/locate/merge_locate_coco.py $CO $R/locate/locate_all.jsonl >> $CO/run.log 2>&1
  $PY $R/point/score_points.py --family locate --answers $R/locate/locate_all.jsonl --out $R/point/scores_locate > /dev/null 2>&1
  note "LocateAnything pointing (PointArena 982 + COCO absent 500) scored: point/scores_locate.md"
fi
# D3
NAME=source-locate-g$CARD; t0=$(date +%s)
start_shim $NAME $PORT locate $LOC ${LOC_WORKERS:-4} 1
wait_up $PORT $NAME 900 || { note "locate shim failed to start"; stop_server; ledger locate-$MODE $S $(utc) "server-fail"; exit 1; }
LOAD=$(( $(date +%s) - t0 )); note "server UP $NAME (load ${LOAD}s)"
boxshare() { $PY -I -c "
import json,sys; a=json.load(open(sys.argv[1]))['answers'][:30]; b=sum(('<box>' in (x.get('raw_text') or '')) or ('<ref>' in (x.get('raw_text') or '')) for x in a)
print(b, len(a))" $1; }
if [ $MODE = pilot ]; then
  O=$P/locate; mkdir -p $O
  a=$(date +%s); drift_vision $PORT $NAME pilot-locate $O $R/drift/pilot30_manifest.json 1800; tv=$(( $(date +%s) - a ))
  a=$(date +%s); drift_text $PORT $NAME $O 1800 --limit 20; tt=$(( $(date +%s) - a ))
  stop_server; ledger locate-pilot $S $(utc) "pilot 5 COCO + 30 vision + 20 text"
  J=$(project locate $LOAD vision=$tv/30/2765 text=$tt/20/${TEXT_FULL:-1860}); note "PILOT locate: $J; box answers among the 30 vision answers: $(boxshare $O/vision.json)"
else
  O=$R/drift/runs/locate; mkdir -p $O
  drift_vision $PORT $NAME probe-locate $R/runs/locate-probe $R/drift/pilot30_manifest.json 1800
  read nb na <<< "$(boxshare $R/runs/locate-probe/vision.json)"
  if [ "${nb:-0}" -ge 15 ]; then
    note "FINDING D3: LocateAnything wrote boxes on $nb of $na general vision questions; rest of D3 skipped (the evaluation plan early stop). Answers runs/locate-probe/"
  else
    drift_vision $PORT $NAME drift2-locate $O $R/drift/drift2_manifest.json 6000; rc2=$?
    drift_text $PORT $NAME $O 3000 "${GSM_ARGS[@]}"; rc3=$?
    note "D3 done (vision rc $rc2, text rc $rc3)"
  fi
  stop_server; ledger locate-full $S $(utc) "COCO 20 rc $rcc; D3 box probe $nb/$na"
fi
# D4
card_gate "qwen25-3b $MODE" || exit 1
S=$(utc); t0=$(date +%s); NAME=source-qwen25-3b-g$CARD
start_vllm $NAME $PORT $Q3 qwen25text
wait_up $PORT $NAME 900 || { note "qwen2.5-3b vLLM failed to start"; stop_server; ledger qwen25-3b-$MODE $S $(utc) "server-fail"; exit 1; }
LOAD=$(( $(date +%s) - t0 )); note "server UP $NAME (load ${LOAD}s)"
if [ $MODE = pilot ]; then
  O=$P/qwen25-3b; a=$(date +%s); drift_text $PORT $NAME $O 1200 --limit 20; tt=$(( $(date +%s) - a ))
  stop_server; ledger qwen25-3b-pilot $S $(utc) "pilot 20 text"
  note "PILOT qwen25-3b: $(project qwen25-3b $LOAD text=$tt/20/1860)"
else
  drift_text $PORT $NAME $R/drift/runs/qwen25-3b 1800; rc=$?
  stop_server; ledger qwen25-3b-full $S $(utc) "D4 text rc $rc"; note "D4 done rc $rc: drift/runs/qwen25-3b/text.json"
fi
