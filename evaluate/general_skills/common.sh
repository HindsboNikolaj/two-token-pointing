# source driver library (sourced by evaluation drivers). Nothing here runs on its own.
# Card gate: nvidia-smi by UUID shows <= GATE_MAX_MIB (default 0)
# MiB and no compute process, and no running container's DeviceRequests names the card (UUID or index).
# Ledger: runs/gpu_ledger.tsv (run, card, uuid, start_utc, end_utc, note). Servers: containers named source-*,
# Moondream = a host process (kestrel in ~/.local, as source) in tmux-free background with CUDA_VISIBLE_DEVICES=<uuid>.
set -u
R=source
PY=miniconda/bin/python3
REPO=source/repo
CORPUS=data/cache/images/staged-all/method_examples.json
STATUS=${STATUS:-status.log}
LEDGER=$R/runs/gpu_ledger.tsv
HUB=hub
REX=$HUB/models--IDEA-Research--Rex-Omni/snapshots/0e5693d24657f6c0e091008dd6809bb1bd28988c
LOC=$HUB/models--nvidia--LocateAnything-3B/snapshots/c32291ca5e996f5a7a485845b4f57a233936bba0
QVL3=$HUB/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3
Q3=$HUB/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1
Q9=$HUB/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
MOON=$HUB/models--moondream--moondream3.1-9B-A2B/snapshots/1da27e6c2d2f9118de14560df456881dc62d91f3
LOCATE_IMAGE=fm-locate-eval:flash-v1          # torch 2.8.0, transformers 4.57.1, flash-attn 2.8.3 (Rex-Omni + LocateAnything)
VLLM_IMAGE=vllm/vllm-openai:v0.30.0
GSM_ARGS=()
[ -n "${GSM_SUBSET:-}" ] && GSM_ARGS=(--gsm-subset $R/drift/gsm8k_subset500.json)   # declared fallback (the evaluation plan cut 2)
mkdir -p $R/runs $R/servers $R/runs/pilot
[ -f $LEDGER ] || printf 'run\tcard\tuuid\tstart_utc\tend_utc\tnote\n' > $LEDGER

pt() { TZ='PST8PDT,M3.2.0,M11.1.0' date '+%a %-I:%M %p PT'; }
utc() { date -u +%FT%TZ; }
note() { echo "NOTE $(pt) source card ${CARD:-?}: $*" >> $STATUS; echo "$(utc) card${CARD:-?} $*" | tee -a $R/runs/drivers.log; }
ledger() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$CARD" "$UUID" "$2" "$3" "$4" >> $LEDGER; }

card_gate() {   # card_gate <what>: returns 1 (and NOTEs) when the card is not ours and empty
  UUID=$(nvidia-smi -i $CARD --query-gpu=uuid --format=csv,noheader | tr -d ' ')
  [ -n "$UUID" ] || { note "no UUID for card $CARD before $1: stop"; return 1; }
  local mem apps
  mem=$(nvidia-smi --id=$UUID --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  # Shared-server rule (cards 3/5/7): foreign processes allowed only for users in GATE_ALLOW_USERS (default: none), never
  # touched. util per start = min(0.80, (free - 4 GB) / 80 GB) rounded down to 0.05; below 0.45 = stop. Exported as
  # VLLM_UTIL; Transformers/kestrel servers need the same free memory as util 0.45 (40 GB).
  local allow=" ${GATE_ALLOW_USERS:-} " foreign=0 shared=0 p u
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$UUID" | tr -d ' ' | cut -d, -f2); do
    u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
    if [[ "$allow" == *" $u "* ]]; then shared=$((shared+1)); else foreign=$((foreign+1)); fi
  done
  [ "$foreign" = 0 ] || { note "card $CARD has $foreign compute process(es) of other users before $1: stop"; return 1; }
  local free; free=$(nvidia-smi --id=$UUID --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  VLLM_UTIL=$(python3 -c "import math; u=min(0.80, math.floor((($free-4096)/81920)*20+1e-9)/20); print(f'{u:.2f}')")
  if python3 -c "import sys; sys.exit(0 if $VLLM_UTIL >= 0.45 else 1)"; then
    export VLLM_UTIL
    [ $shared -gt 0 ] && note "card $CARD shared with $shared process(es) of ${GATE_ALLOW_USERS:-} ($free MiB free) before $1: util $VLLM_UTIL"
  else
    note "card $CARD: only $free MiB free before $1 (util would be $VLLM_UTIL < 0.45): stop"; return 1
  fi
  local reqs
  reqs=$(docker ps -q | xargs -r docker inspect --format '{{.Name}} {{json .HostConfig.DeviceRequests}}')
  if echo "$reqs" | grep -E "\"DeviceIDs\":\[[^]]*(\"$CARD\"|\"$UUID\")" ; then
    note "a running container's DeviceRequests names card $CARD before $1: stop"; return 1; fi
  # --gpus all containers (telemetry, dev boxes) are on every card: logged, not blocking; the 0 MiB and no-process checks above
  # are what show they are not computing on this card.
  ALLGPU=$(echo "$reqs" | grep '"Count":-1' | cut -d' ' -f1 | tr '\n' ' ')
  return 0
}

wait_up() {   # wait_up <port> <container-or-pid> <seconds>
  local i
  for i in $(seq $(( $3 / 5 ))); do
    curl -sf ${BIND_HOST:?set BIND_HOST}:$1/v1/models > /dev/null && return 0
    if [[ $2 =~ ^[0-9]+$ ]]; then kill -0 $2 2>/dev/null || return 1
    else docker ps -q -f name=^$2\$ | grep -q . || return 1; fi
    sleep 5
  done
  return 1
}

DOCKER_COMMON=(--user "$(id -u):$(id -g)" --group-add 1015
  --ipc=host -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HOME=/tmp -e USER=user -e LOGNAME=user
  -v $HUB:$HUB:ro -v data/cache/images:data/cache/images:ro -v $R:$R
  -v source/repo:source/repo:ro)

start_shim() {   # start_shim <name> <port> <backend> <model> <workers> <batch>   (sets SERVER)
  local img=$LOCATE_IMAGE pybin=python extra=()
  CONTAINER_PORT=${CONTAINER_PORT:?set CONTAINER_PORT}
  docker rm -f $1 > /dev/null 2>&1
  docker run -d --name $1 "${DOCKER_COMMON[@]}" --gpus "\"device=$UUID\"" -p ${BIND_HOST:?set BIND_HOST}:$2:${CONTAINER_PORT:?set CONTAINER_PORT} "${extra[@]}" \
    -e LOCATE_TEXT_ONLY=${LOCATE_TEXT_ONLY:-blank} -e PM_TORCH_LA=${PM_TORCH_LA:-0} -e REX_SYSTEM="${REX_SYSTEM:-}" --entrypoint $pybin $img \
    $R/shim/serve_shim.py --backend $3 --model $4 --served-name $1 --host ${SERVE_HOST:?set SERVE_HOST} --port ${CONTAINER_PORT:?set CONTAINER_PORT} \
    --workers $5 --batch $6 --log $R/servers/$1.batches.jsonl > /dev/null
  SERVER=$1
}

start_moondream() {   # start_moondream <name> <port>   (host process; sets SERVER to its pid)
  CUDA_VISIBLE_DEVICES=$UUID HF_HUB_OFFLINE=1 HF_HOME=hf-cache MD_TEXT_ONLY=${MD_TEXT_ONLY:-blank} \
    setsid nohup miniconda/bin/python3.13 $R/shim/serve_shim.py --backend moondream --model $MOON \
    --served-name $1 --port $2 --workers 1 --batch 32 --log $R/servers/$1.batches.jsonl > $R/servers/$1.log 2>&1 &
  SERVER=$!
}

start_vllm() {   # start_vllm <name> <port> <model> <qwen3|qwen25vl|qwen25text>   (the serving flags)
  local fam=()
  case $4 in
    qwen3) fam=(--reasoning-parser qwen3 --max-model-len 32768 --max-num-batched-tokens 32768 --limit-mm-per-prompt '{"image": 1}' --mm-processor-cache-gb 0) ;;
    qwen25vl) fam=(--max-model-len 32768 --max-num-batched-tokens 32768 --limit-mm-per-prompt '{"image": 1}' --mm-processor-cache-gb 0) ;;
    qwen25text) fam=(--max-model-len 32768 --max-num-batched-tokens 32768) ;;
    gemma3n) fam=(--max-model-len 32768 --max-num-batched-tokens 32768 --limit-mm-per-prompt '{"image": 1, "audio": 0}' --mm-processor-cache-gb 0) ;;
    qwen3tools) fam=(--reasoning-parser qwen3 --max-model-len 32768 --max-num-batched-tokens 32768 --limit-mm-per-prompt '{"image": 1}' --mm-processor-cache-gb 0
                     --enable-auto-tool-choice --tool-call-parser qwen3_coder) ;;
    gemma4) fam=(--reasoning-parser gemma4 --max-model-len 8192 --max-num-batched-tokens 8192 --mm-processor-kwargs '{"max_soft_tokens": 1120}'
                 --limit-mm-per-prompt '{"image": 1}' --mm-processor-cache-gb 0) ;;
    gemma4tools) fam=(--reasoning-parser gemma4 --max-model-len 8192 --max-num-batched-tokens 8192 --mm-processor-kwargs '{"max_soft_tokens": 1120}'
                      --limit-mm-per-prompt '{"image": 1}' --mm-processor-cache-gb 0 --enable-auto-tool-choice --tool-call-parser gemma4) ;;
  esac
  local envx=(); [[ $4 == gemma4* ]] && envx=(-e VLLM_USE_V2_MODEL_RUNNER=0)   # Gemma serving environment
  local mnt=(); [[ $3 == coauthor-* ]] && mnt=(-v coauthor-merged:coauthor-merged:ro -v coauthor-base:coauthor-base:ro)
  docker rm -f $1 > /dev/null 2>&1
  docker run -d --name $1 "${DOCKER_COMMON[@]}" --gpus "\"device=$UUID\"" --shm-size 16g -p ${BIND_HOST:?set BIND_HOST}:$2:${CONTAINER_PORT:?set CONTAINER_PORT} \
    -e VLLM_CACHE_ROOT=/tmp/vllm -e XDG_CACHE_HOME=/tmp/cache -e TRITON_CACHE_DIR=/tmp/triton \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/ti -e FLASHINFER_WORKSPACE_BASE=/tmp/fi "${envx[@]}" "${mnt[@]}" $VLLM_IMAGE \
    --model $3 --served-model-name $1 --dtype bfloat16 --host ${SERVE_HOST:?set SERVE_HOST} --port ${CONTAINER_PORT:?set CONTAINER_PORT} --gpu-memory-utilization ${VLLM_UTIL:-0.85} \
    --no-enable-prefix-caching "${fam[@]}" --trust-remote-code --tensor-parallel-size 1 --max-num-seqs 32 > /dev/null
  SERVER=$1
}

stop_server() {   # stop_server (SERVER = container name or pid)
  [ -n "${SERVER:-}" ] || return 0
  if [[ $SERVER =~ ^[0-9]+$ ]]; then kill -TERM -- -$SERVER 2>/dev/null; sleep 5; kill -9 -- -$SERVER 2>/dev/null   # whole process group (setsid)
  else docker logs $SERVER > $R/servers/$SERVER.log 2>&1; docker rm -f $SERVER > /dev/null 2>&1; fi
  note "server DOWN $SERVER"
  SERVER=""
}

drift_vision() {   # drift_vision <port> <served> <key> <outdir> <manifest> <cap_s>   (the runner exactly as drift2_hp.sh)
  mkdir -p $4
  (cd $REPO && VISION_NATIVE_FRAMES=data/cache/images/native-all VISION_SERVED_LEDGER=$R/runs/served_corpora.jsonl \
    timeout $6 $PY core/accuracy/run_vllm_accuracy.py --phase warm --base http://${BIND_HOST:?set BIND_HOST}:$1/v1 --served-name $2 \
    --model-key $3 --out $4/vision.json --examples $CORPUS --tasks ocr,query,caption --sample-manifest $5 \
    --concurrency 32 --reasoning off --max-tokens 1024 --structured off --warm-server record \
    > $4/vision.stdout.log 2> $4/vision.stderr.log)
}

drift_vision_tasks() {   # as drift_vision with an explicit task list (D6 gate: query only)
  mkdir -p $4
  (cd $REPO && VISION_NATIVE_FRAMES=data/cache/images/native-all VISION_SERVED_LEDGER=$R/runs/served_corpora.jsonl \
    timeout $6 $PY core/accuracy/run_vllm_accuracy.py --phase warm --base http://${BIND_HOST:?set BIND_HOST}:$1/v1 --served-name $2 \
    --model-key $3 --out $4/vision.json --examples $CORPUS --tasks $7 --sample-manifest $5 \
    --concurrency 32 --reasoning off --max-tokens 1024 --structured off --warm-server record \
    > $4/vision.stdout.log 2> $4/vision.stderr.log)
}

drift_text() {   # drift_text <port> <served> <outdir> <cap_s> [extra args]   (text_qa.py = his prompts and request body)
  mkdir -p $3
  local p=$1 s=$2 o=$3 c=$4; shift 4
  timeout $c $PY $R/drift/text_qa.py --base http://${BIND_HOST:?set BIND_HOST}:$p/v1 --served-name $s --out $o/text.json "$@" > $o/text.log 2>&1
}

point_run() {   # point_run <family> <port> <served> <out.jsonl> <cap_s> [--limit N]
  local f=$1 p=$2 s=$3 o=$4 c=$5; shift 5
  timeout $c $PY $R/point/point_client.py --family $f --base http://${BIND_HOST:?set BIND_HOST}:$p/v1 --served-name $s --out $o "$@" > $o.log 2>&1
}

project() {   # project <run> <load_s> <name=seconds/items/full ...>: pilot s/request -> projected A100 hours, NOTE + json
  $PY -I - "$@" <<'PYX'
import json, sys
run, load = sys.argv[1], float(sys.argv[2]); parts = {}; tot = load
for p in sys.argv[3:]:
    name, secs, n, full = p.split("=")[0], *map(float, p.split("=")[1].split("/"))
    spr = secs / n if n else 0; parts[name] = {"pilot_items": int(n), "pilot_s": round(secs, 1), "s_per_request": round(spr, 3),
                                              "full_items": int(full), "projected_s": round(spr * full)}
    tot += spr * full
out = {"run": run, "load_s": round(load), "parts": parts, "projected_a100_h": round(tot / 3600, 2),
       "basis": "pilot wall time per item at the pilot's concurrency (<=32 in flight); full runs keep 32 in flight, so batched backends are likely faster than this"}
json.dump(out, open(f"data/cache/runs/pilot/{run}.projection.json", "w"), indent=1)
print(json.dumps(out))
PYX
}

drift_flickr() {   # drift_flickr <port> <served> <key> <outdir> <cap_s> [manifest]: drift v3 caption task = Flickr30k Karpathy test 1,000
  mkdir -p $4; local F=data/cache/images/drift-v3/flickr30k
  (cd $REPO && VISION_NATIVE_FRAMES=$F/native VISION_SERVED_LEDGER=$R/runs/served_corpora.jsonl \
    timeout $5 $PY core/accuracy/run_vllm_accuracy.py --phase warm --base http://${BIND_HOST:?set BIND_HOST}:$1/v1 --served-name $2 \
    --model-key $3 --out $4/vision.json --examples $F/corpus.json --tasks caption --sample-manifest ${6:-$F/manifest.json} \
    --concurrency 32 --reasoning off --max-tokens 1024 --structured off --warm-server record \
    > $4/vision.stdout.log 2> $4/vision.stderr.log) && \
  PATH=$R/env/jre/bin:$PATH $R/env/capeval/bin/python $R/drift-v3/score_flickr.py $4/vision.json $4/cider.json > $4/score.log 2>&1
}
