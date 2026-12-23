#!/bin/sh
# From any working directory, pass a destination and a clean hybrid-aif clone.
set -eu
out=$(mkdir -p "${1:?output directory}" && cd "$1" && pwd)
upstream=$(cd "${2:?hybrid-aif checkout}" && pwd)
cd "$(dirname "$0")/../.."
export JAX_PLATFORMS=cpu
uv run --no-project --python 3.12 --with jax==0.12.2 --with equinox==0.13.8 \
    --with optax==0.2.9 --with numpy==2.5.5 --with scipy==1.18.1 \
    python experiments/noumenal/export.py "$upstream" "$out"
for job in sensors reversal boat rover robot rescue; do
    uv run --frozen python -m "experiments.noumenal.$job" "$out"
done
