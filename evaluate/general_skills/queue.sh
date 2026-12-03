#!/usr/bin/env bash
# queue.sh <card> [--after <tmux session>] <model:phase,phase> ...   run models one after another on one card.
# Skips a model whose runs/<model>/DONE already lists those phases; stops at runs/STOP (touch it to drain a queue) or
# when run_model.sh fails its card gate. Each model = run_model.sh (own server, own ledger line, own NOTEs).
CARD=${1:?card}; shift
R=source
if [ "${1:-}" = --after ]; then while tmux has-session -t $2 2>/dev/null; do sleep 20; done; shift 2; fi
for item in "$@"; do
  M=${item%%:*}; PH=${item#*:}
  [ -e $R/runs/STOP ] && { echo "STOP file: queue on card $CARD ends before $M"; break; }
  grep -qx "$PH .*" $R/runs/$M/DONE 2>/dev/null && { echo "skip $M ($PH done)"; continue; }
  for try in $(seq ${GATE_TRIES:-90}); do   # shared-server: a gate stop on a shared card waits and retries (2 min) instead of ending the queue
    bash $R/drivers/run_model.sh $CARD $M $PH full; rc=$?
    if [ $rc = 1 ] && tail -3 $R/runs/drivers.log | grep -qE "card$CARD .*before $M full.*stop|card$CARD $M server failed to start"; then
      [ -e $R/runs/STOP ] && break; sleep 120; continue; fi
    break
  done
  [ $rc = 0 ] || echo "$M rc $rc on card $CARD"
done
echo "queue card $CARD finished $(date -u +%FT%TZ)"
