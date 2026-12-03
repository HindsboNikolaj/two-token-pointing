#!/usr/bin/env bash
# Serve a merged coordinate-token model with the paper's Gaussian smoothing and stop rule.
set -euo pipefail
model=${1:?usage: bash inference/serve.sh MODEL [SERVE_OPTIONS...]}
shift
export COORD_STOP=${COORD_STOP:-mass}
export COORD_TAU=${COORD_TAU:-0.4}
export COORD_STEP0=${COORD_STEP0:-greedy}
export COORD_SMOOTH=${COORD_SMOOTH:-1}
export COORD_PERIOD=${COORD_PERIOD:-2}
export COORD_N_BINS=${COORD_N_BINS:-1001}
export COORD_SIGMA=${COORD_SIGMA:-2}
export COORD_IMPL=${COORD_IMPL:-v1}   # v1 = the path the paper's accuracy runs used; fast gives the same decisions, faster
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
exec vllm serve "$model" --logits-processors two_token_pointing.decoding:CoordRule "$@"
