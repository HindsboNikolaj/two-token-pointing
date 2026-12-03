#!/usr/bin/env bash
# qwen2.5-vl-3b.sh <card> pilot|full   (Qwen2.5-VL-3B evaluation): D2 Qwen2.5-VL-3B-Instruct (Rex-Omni's base) on vLLM 0.30,
# standard tokenizer, the drift runner + text_qa.py with the standard evaluation settings. Cap 0.5 h.
CARD=${1:?card}; MODE=${2:?pilot|full}
source evaluate/general_skills/common.sh
PORT=${EVAL_PORT:?set EVAL_PORT}; NAME=source-qwen25vl3b-g$CARD
trap 'stop_server; note "qwen25vl3b $MODE stopped on a signal"; exit 143' TERM INT
card_gate "qwen25vl3b $MODE" || exit 1
S=$(utc); t0=$(date +%s)
start_vllm $NAME $PORT $QVL3 qwen25vl
wait_up $PORT $NAME 900 || { note "qwen2.5-vl-3b vLLM failed to start"; stop_server; ledger qwen25vl3b-$MODE $S $(utc) "server-fail"; exit 1; }
LOAD=$(( $(date +%s) - t0 )); note "server UP $NAME (load ${LOAD}s)"
if [ $MODE = pilot ]; then
  O=$R/runs/pilot/qwen25vl3b; mkdir -p $O
  a=$(date +%s); drift_vision $PORT $NAME pilot-qwen25vl3b $O $R/drift/pilot30_manifest.json 900; tv=$(( $(date +%s) - a ))
  a=$(date +%s); drift_text $PORT $NAME $O 900 --limit 20; tt=$(( $(date +%s) - a ))
  stop_server; ledger qwen25vl3b-pilot $S $(utc) "pilot 30 vision + 20 text"
  note "PILOT qwen25vl3b D2: $(project qwen25vl3b $LOAD vision=$tv/30/2765 text=$tt/20/1860)"
  exit 0
fi
O=$R/drift/runs/qwen25vl3b; mkdir -p $O
drift_vision $PORT $NAME drift2-qwen25vl3b $O $R/drift/drift2_manifest.json 1500; rc2=$?
drift_text $PORT $NAME $O 1500; rc3=$?
stop_server; ledger qwen25vl3b-full $S $(utc) "D2 vision rc $rc2, text rc $rc3"; note "D2 done rc $rc2/$rc3: drift/runs/qwen25vl3b/"
