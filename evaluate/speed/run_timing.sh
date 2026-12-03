#!/usr/bin/env bash
# run_card.sh <card> <config...>: Table 4 timing on one H100, one config at a time on one card.
# config = <model>-<arm> with model in e2b e4b q2b q9b and arm in base json coord; or moondream / moondream-bf16kv.
# Gates before each config (quiet machine): $ROOT/GO exists, BOTH cards <= 10 MiB, no compute app on either card.
# Containers: --network host, loopback port; removed after each config. Ledger $ROOT/ledger.tsv.
# Env (required): COORDPOINT_RUNS, HFHUB (VM hub dir with the Gemma/Qwen base snapshots), FTDIR (dir with merged model directories),
#                 MDHF (HF_HOME whose hub/ holds moondream3.1 1da27e6c), KPY (python with kestrel 0.7.0).
set -u
G=$1; shift
ROOT=$COORDPOINT_RUNS; PORT=${COORDPOINT_PORT:?set COORDPOINT_PORT}; IMG=vllm/vllm-openai:v0.30.0
note() { echo "$(date -u +%FT%TZ) card $G: $*" | tee -a $ROOT/runs/card$G.log; }
mkdir -p $ROOT/runs $ROOT/servers
rm -f $ROOT/runs/card$G.done
SFX=${SMOKE:+-smoke}
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader | tr -d ' ')
[ -f $ROOT/ledger.tsv ] || printf 'job\tcard\tstart\tend\tnote\n' > $ROOT/ledger.tsv
# neighbour load, every 10 s, all cards (as t6 gpu_load.csv)
( while [ ! -e $ROOT/runs/card$G.done ]; do nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader >> $ROOT/runs/gpu_load_card$G.csv; sleep 10; done ) &
LOADPID=$!
gate() {
  [ -f $ROOT/GO ] || { note "no GO file before $1: stop"; return 1; }
  [ -e $ROOT/STOP ] && { note "STOP file before $1: stop"; return 1; }
  local mem; mem=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ -n "$mem" ] && [ "$mem" -le 10 ] || { note "card has $mem MiB before $1: stop"; return 1; }
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q . && { note "compute app on a card before $1 (VM not quiet): stop"; return 1; }
  local all; all=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -n | tail -1)
  [ "$all" -le 10 ] || { note "another card has $all MiB before $1 (VM not quiet): stop"; return 1; }
  return 0
}
for C in "$@"; do
  [ -s $ROOT/runs/$C$SFX.jsonl ] && { note "skip $C$SFX (done)"; continue; }
  gate $C || break
  S=$(date -u +%FT%TZ)
  case $C in
    moondream|moondream-bf16|moondream-bf16-graph|moondream-ps16|moondream-bf16kv|moondream-lc|moondream-bytes|moondream-bf16-graph-bytes)
      # moondream = as shipped (FP8 KV on SM90); moondream-bf16 = checkpoint copy without kv_quantizer.{k,v}_scale (BF16 KV, page_size 1,  c);
      # moondream-ps16 = page_size 16 diagnostic (BF16 KV but off the page_size-1 path)
      PS=1; unset MD_MODEL_PATH MD_KV_PAGES MD_NO_MEGAKERNEL MD_BYTES
      case $C in *-bytes) export MD_BYTES=1;; esac
      { [ $C = moondream-bf16 ] || [ $C = moondream-bf16-graph ] || [ $C = moondream-bf16-graph-bytes ]; } && export MD_MODEL_PATH=${MD_NOKV_PATH:?set MD_NOKV_PATH}
      { [ $C = moondream-bf16-graph ] || [ $C = moondream-bf16-graph-bytes ]; } && export MD_NO_MEGAKERNEL=1
      { [ $C = moondream-ps16 ] || [ $C = moondream-bf16kv ]; } && { PS=16; export MD_KV_PAGES=512; }   # page_size != 1 forces BF16 KV on SM90 (kestrel moondream/runtime.py:643-670)
      note "start $C (kestrel, page_size $PS)"
      CUDA_VISIBLE_DEVICES=$UUID HF_HUB_OFFLINE=1 HF_HOME=$MDHF MD_PAGE_SIZE=$PS SMOKE=${SMOKE:-0} COORDPOINT_RUNS=$ROOT timeout 1800 $KPY -P $ROOT/tools/md_point.py $ROOT/runs/$C$SFX.jsonl > $ROOT/servers/$C$SFX.log 2>&1
      rc=$?;;
    *)
      M=${C%-*}; A=${C##*-}
      case $M in
        e2b) BASE=$HFHUB/models--google--gemma-4-E2B-it/snapshots/4adf15748de9e1a0097b6274cee9c15836c41c37;;
        e4b) BASE=$HFHUB/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c;;
        q2b) BASE=$HFHUB/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc;;
        q9b) BASE=${HFHUB_Q9B:-$HFHUB}/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a;;
      esac
      case $A in base) MP=$BASE;; json) MP=$FTDIR/$M-json;; coord) MP=$FTDIR/$M-coord;;
      esac
      case $M in e4b|q9b) [ -n "${FTDIR2:-}" ] && MP=${MP/#$FTDIR/$FTDIR2};; esac
      [ -d $MP ] || { note "weights missing for $C: $MP"; break; }
      case $M in q*) FAM=qwen; FL=(--reasoning-parser qwen3 --max-model-len 32768 --max-num-batched-tokens 32768); EN=();;
        *) FAM=gemma; FL=(--reasoning-parser gemma4 --max-model-len 8192 --max-num-batched-tokens 8192 --mm-processor-kwargs '{"max_soft_tokens": 1120}'); EN=(-e VLLM_USE_V2_MODEL_RUNNER=0);; esac
      NAME=timing-$C$SFX-g$G; SN=timing-$C
      docker run -d --name $NAME --user $(id -u):$(id -g) --gpus "\"device=$UUID\"" --ipc=host --shm-size 16g \
        --network host -v $HFHUB:$HFHUB:ro ${HFHUB_Q9B:+-v $HFHUB_Q9B:$HFHUB_Q9B:ro} -v $FTDIR:$FTDIR:ro ${FTDIR2:+-v $FTDIR2:$FTDIR2:ro} -e HF_HUB_OFFLINE=1 "${EN[@]}" \
        -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e XDG_CACHE_HOME=/tmp/cache -e TRITON_CACHE_DIR=/tmp/triton -e TORCHINDUCTOR_CACHE_DIR=/tmp/ti -e FLASHINFER_WORKSPACE_BASE=/tmp/fi \
        $IMG --model $MP --served-model-name $SN --dtype bfloat16 --host ${BIND_HOST:?set BIND_HOST} --port $PORT \
        --gpu-memory-utilization 0.85 --no-enable-prefix-caching "${FL[@]}" --trust-remote-code --tensor-parallel-size 1 --max-num-seqs 32 \
        --limit-mm-per-prompt '{"image": 1}' --mm-processor-cache-gb 0 > /dev/null || note "docker run failed for $C"
      ok=0; for i in $(seq 1 150); do curl -sf http://${BIND_HOST:?set BIND_HOST}:$PORT/health > /dev/null && { ok=1; break; }
        docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null | grep -q true || break; sleep 5; done
      if [ $ok = 1 ]; then
        note "server UP $C ($MP)"
        # client runs in the same image (python + requests), host network, so the VM's python needs nothing
        timeout 2400 docker run --rm --name timing-client-g$G --network host \
          --user $(id -u):$(id -g) -e COORDPOINT_RUNS=$ROOT -e SMOKE=${SMOKE:-0} -v $ROOT:$ROOT --entrypoint python3 $IMG \
          $ROOT/tools/client.py http://${BIND_HOST:?set BIND_HOST}:$PORT $SN $FAM $A $ROOT/runs/$C$SFX.jsonl >> $ROOT/runs/card$G.log 2>&1; rc=$?
      else rc=99; note "server for $C did NOT become healthy"; fi
      docker logs $NAME > $ROOT/servers/$NAME.log 2>&1; docker rm -f $NAME > /dev/null 2>&1;;
  esac
  E=$(date -u +%FT%TZ); printf '%s\t%s\t%s\t%s\t%s\n' "$C$SFX" "$G" "$S" "$E" "rc=$rc" >> $ROOT/ledger.tsv
  note "DONE $C$SFX rc=$rc (quiet VM, g1 idle)"; sleep 3
done
touch $ROOT/runs/card$G.done; kill $LOADPID 2>/dev/null
