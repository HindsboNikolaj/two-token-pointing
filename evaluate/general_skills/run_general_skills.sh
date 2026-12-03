#!/usr/bin/env bash
# run_general_skills.sh <card> <model> <phases> [pilot]   (general-skill evaluation grid)
#   phases: comma list of vision (TextVQA 1,000 + RealWorldQA 765 + COCO captions 1,000, the drift2 runner),
#           text (GSM8K 1,319 + IFEval 541, text_qa.py), bfcl (simple_python 400 + irrelevance 240, bfcl_client.py),
#           point (P1/P3 pointing 1,482, ask_model.py), coco20 (LocateAnything's 20 listed COCO absent items, locate_absent.py)
#   pilot: 10 per vision task, 20 text, 20 BFCL, 50 point -> runs/pilot/<model>/ and a projection NOTE.
# Writes runs/<model>/{vision,text,bfcl,point}/..., runs/<model>/timing.tsv (phase, items, seconds, s/request),
# one ledger line per model (card, uuid, start, end). One server per model; stopped at the end or on a signal.
CARD=${1:?card}; M=${2:?model}; PHASES=${3:?phases}; MODE=${4:-full}
source evaluate/general_skills/common.sh
PORT=${EVAL_PORT:?set EVAL_PORT}; NAME=source-$M-g$CARD
# registry: kind (vllm family | shim backend | moondream), weights, BFCL mode
case $M in
  qwen25vl3b) K=vllm; FAM=qwen25vl; W=$QVL3; BF=prompt ;;
  qwen25-3b) K=vllm; FAM=qwen25text; W=$Q3; BF=prompt ;;
  rexomni-sys) K=shim; BE=rexomni; W=$REX; WK=${REX_WORKERS:-2}; BT=${REX_BATCH:-8}; BF=prompt; export REX_SYSTEM="You are a helpful assistant" ;;   # system-prompt mode
  rexomni) K=shim; BE=rexomni; W=$REX; WK=${REX_WORKERS:-2}; BT=${REX_BATCH:-8}; BF=prompt ;;
  locate) K=shim; BE=locate; W=$LOC; WK=${LOC_WORKERS:-4}; BT=1; BF=prompt ;;
  moondream) K=moondream; W=$MOON; BF=prompt ;;
  q9b-base) K=vllm; FAM=qwen3tools; W=$Q9; BF=fc ;;
  q2b-base) K=vllm; FAM=qwen3tools; W=$HUB/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc; BF=fc ;;
  e2b-base) K=vllm; FAM=gemma4tools; W=${GEMMA_E2B_WEIGHTS:?set GEMMA_E2B_WEIGHTS}; BF=fc ;;
  e4b-base) K=vllm; FAM=gemma4tools; W=${GEMMA_E4B_WEIGHTS:?set GEMMA_E4B_WEIGHTS}; BF=fc ;;
  [eq][249]b-json|[eq][249]b-compact) K=vllm; W=merged/$M; BF=fc
    case $M in q*) FAM=qwen3tools ;; *) FAM=gemma4tools ;; esac ;;
  kosmos2|florence2) K=boxcentre ;;   # LAST item (c): box-centre points, own script, no server
  *) echo "unknown model $M"; exit 2 ;;
esac
trap 'stop_server; note "$M $MODE stopped on a signal"; exit 143' TERM INT
card_gate "$M $MODE" || exit 1
if [ $MODE = pilot ]; then O=$R/runs/pilot/$M; else O=$R/runs/$M; fi
mkdir -p $O; T=$O/timing.tsv; [ -f $T ] || printf 'phase\titems\tseconds\ts_per_request\tutc_end\n' > $T
S=$(utc); t0=$(date +%s)
if [[ ,$PHASES, == *,coco20,* ]]; then   # LocateAnything's 20 listed COCO absent items (own container)
  L=data/cache/model-runs/full-accuracy-eval/locate; CO=$O/coco20; mkdir -p $CO; a=$(date +%s); SERVER=$NAME-coco
  docker rm -f $SERVER > /dev/null 2>&1
  docker run --rm --name $SERVER "${DOCKER_COMMON[@]}" --gpus "\"device=$UUID\"" -v $L:$L:ro \
    -v "${COORDPOINT_COCO_ROOT:?set COORDPOINT_COCO_ROOT}:${COORDPOINT_COCO_ROOT}:ro" --entrypoint python \
    $LOCATE_IMAGE $L/locate_absent.py --requests $R/locate/coco20_requests.json --out $CO --mode slow --worker 0 --workers 1 \
    $([ $MODE = pilot ] && echo --limit 5) > $CO/run.log 2>&1; rc=$?; SERVER=""
  n=$(cat $CO/answers.slow.w0.jsonl 2>/dev/null | wc -l); dt=$(( $(date +%s) - a ))
  printf 'coco20\t%s\t%s\t%s\t%s\n' $n $dt $($PY -c "print(round($dt/max(1,$n),3))") $(utc) >> $T
  $PY $R/locate/merge_locate_coco.py $CO $O/coco20/locate_all.jsonl >> $CO/run.log 2>&1
  $PY $R/point/score_points.py --family locate --answers $O/coco20/locate_all.jsonl --out $O/coco20/scores_locate > /dev/null 2>&1
  note "$M coco20 rc $rc: $n answers in ${dt}s; scores $O/coco20/scores_locate.md"
fi
PH=$(echo ,$PHASES, | sed 's/,coco20,/,/')
[ "$PH" = "," ] && { ledger $M-$MODE $S $(utc) "coco20 only"; exit 0; }
t0=$(date +%s)
case $K in
  vllm) start_vllm $NAME $PORT $W $FAM ;;
  shim) start_shim $NAME $PORT $BE $W $WK $BT ;;
  moondream) start_moondream $NAME $PORT ;;
esac
wait_up $PORT $SERVER 1500 || { note "$M server failed to start (servers/$NAME.log)"; stop_server; ledger $M-$MODE $S $(utc) "server-fail"; exit 1; }
if [ "${LIVENESS:-0}" = 1 ] && [ $K != moondream ]; then   # a shared machine's GPU guard may stop other containers: check the server is still alive
  ( for w in 60 240; do sleep $w; if docker ps -q -f name=^$NAME\$ | grep -q .; then note "liveness $NAME alive at +$([ $w = 60 ] && echo 1 || echo 5) min"; else note "liveness $NAME GONE at +$([ $w = 60 ] && echo 1 || echo 5) min (stopped by someone?)"; fi; done ) &
fi
LOAD=$(( $(date +%s) - t0 )); note "server UP $NAME (load ${LOAD}s)"; printf 'load\t0\t%s\t\t%s\n' $LOAD $(utc) >> $T
phase() {   # phase <name> <items> <command...>: time it, record s/request
  local nm=$1 n=$2 a rc; shift 2; a=$(date +%s); "$@"; rc=$?
  local dt=$(( $(date +%s) - a ))
  printf '%s\t%s\t%s\t%s\t%s\n' $nm $n $dt $($PY -c "print(round($dt/max(1,$n),3))") $(utc) >> $T
  [ $rc = 124 ] && note "$M $nm hit its time cap"
  return $rc
}
P=$([ $MODE = pilot ] && echo 1 || echo 0)
if [[ $PH == *,flickr,* ]]; then   # Flickr30k Karpathy test, 1,000 items
  phase flickr $([ $P = 1 ] && echo 30 || echo 1000) drift_flickr $PORT $NAME flickr-$M $O/flickr ${CAP_FLICKR:-1800} \
    $([ $P = 1 ] && echo data/cache/images/drift-v3/flickr30k/pilot30_manifest.json)
fi
if [[ $PH == *,rwqa,* ]]; then   # faithfulness gate: RealWorldQA 765 only (the drift2 runner, query task)
  phase rwqa 765 drift_vision_tasks $PORT $NAME drift3-$M $O/vision $R/drift/drift2_manifest.json 1800 query
fi
if [[ $PH == *,vision,* ]]; then
  if [ $P = 1 ]; then phase vision 30 drift_vision $PORT $NAME pilot-$M $O/vision $R/drift/pilot30_manifest.json 1800
  else phase vision 2765 drift_vision $PORT $NAME drift3-$M $O/vision $R/drift/drift2_manifest.json ${CAP_VISION:-7200}; fi
  if [ $M = locate ]; then   # the evaluation plan early stop: >= 50% box answers among the first 30 general vision answers
    read nb na <<< "$($PY -I -c "
import json,sys; a=json.load(open(sys.argv[1]))['answers'][:30]; print(sum(('<box>' in (x.get('raw_text') or '')) or ('<ref>' in (x.get('raw_text') or '')) for x in a), len(a))" $O/vision/vision.json)"
    note "$M early-stop check: $nb of $na general vision answers are boxes"
  fi
fi
if [[ $PH == *,text,* ]]; then
  if [ $P = 1 ]; then phase text 20 drift_text $PORT $NAME $O/text 1800 --limit 20
  else phase text $([ -n "${GSM_SUBSET:-}" ] && echo 1041 || echo 1860) drift_text $PORT $NAME $O/text ${CAP_TEXT:-7200} "${GSM_ARGS[@]}"; fi
fi
if [[ $PH == *,bfcl,* ]]; then
  mkdir -p $O/bfcl
  phase bfcl $([ $P = 1 ] && echo 20 || echo 640) timeout ${CAP_BFCL:-3600} $R/env/bfcl/bin/python $R/bfcl/bfcl_client.py --mode $BF \
    --base http://${BIND_HOST:?set BIND_HOST}:$PORT/v1 --served-name $NAME --out $O/bfcl/answers.jsonl $([ $P = 1 ] && echo --limit 20) \
    $([ $M = locate ] || { [ $K = moondream ] && [ "${MD_TEXT_ONLY:-blank}" = blank ]; } && echo --blank-image) > $O/bfcl/client.log 2>&1
fi
if [[ $PH == *,pt782,* ]]; then   # Table 3 Point: PointArena 782 not-steerable, Qwen2.5-VL cookbook XML point prompt ()
  mkdir -p $O/point782
  phase pt782 782 point_run qwen25vl $PORT $NAME $O/point782/answers.jsonl 1800 --sets PA --nonsteer --concurrency 32
  $PY $R/point/score_points.py --family qwen25vl --answers $O/point782/answers.jsonl --out $O/point782/scores > /dev/null 2>&1
fi
if [[ $PH == *,pointrc,* ]]; then   # specialists' RefCOCOg pointing cells (Exp A heldout banks: 1,000 present + 300 absent)
  mkdir -p $O/pointrc
  phase pointrc 1300 point_run $BE $PORT $NAME $O/pointrc/answers.jsonl ${CAP_POINT:-4320} --sets RC,RCA
  $PY $R/point/score_points.py --family $BE --answers $O/pointrc/answers.jsonl --out $O/pointrc/scores > /dev/null 2>&1
fi
if [[ $PH == *,point,* ]]; then
  mkdir -p $O/point; rm -f $([ $P = 1 ] && echo $O/point/answers.jsonl)
  phase point $([ $P = 1 ] && echo 50 || echo 1482) point_run $BE $PORT $NAME $O/point/answers.jsonl ${CAP_POINT:-4320} $([ $P = 1 ] && echo --limit 50)
  $PY $R/point/score_points.py --family $BE --answers $O/point/answers.jsonl --out $O/point/scores > /dev/null 2>&1
fi
stop_server; E=$(utc); ledger $M-$MODE $S $E "phases $PHASES"
SUM=$($PY -I -c "
import csv,sys; r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t')); print('; '.join(f\"{x['phase']} {x['items']} in {x['seconds']}s ({x['s_per_request']} s/req)\" for x in r))" $T)
note "$M $MODE done $S -> $E on card $CARD: $SUM"
[ $MODE = full ] && echo "$PHASES $(utc)" >> $O/DONE
