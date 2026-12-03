#!/usr/bin/env bash
set -euo pipefail
image=${1:?usage: bash paper/figure1_four_answers/make_figure.sh POINTARENA_PHOTO [OUTPUT_PNG]}
out=${2:-out/figure1_four_answers.png}
python "$(dirname "$0")/make_figure.py" --image "$image" --out "$out"
