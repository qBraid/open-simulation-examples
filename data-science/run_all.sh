#!/usr/bin/env bash
# Run every benchmark in this example on 2 cores (about 80 min on a busy shared pod;
# CatBoost alone is ~35 min of that: drop it with --models in the adult line).
# Use the qBraid `data-science` environment's python, or a venv from env/requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
CORES=${CORES:-0,1}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
run() { taskset -c "$CORES" "$PY" "$@"; }
run tpch_bench.py --sf 1 --threads 2 --repeats 3 --out results/tpch_sf1.json
run adult_bench.py --threads 2 --trials 10 --out results/adult_auc.json
run m4_bench.py --freq Hourly --threads 2
run m4_bench.py --freq Daily --threads 2
run profile_data.py https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet \
    --out-dir results/profile_nyc_taxi
# references/*.json are committed; rebuild them from source with: $PY fetch_references.py
