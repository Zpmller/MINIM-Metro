#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x "../.venv/bin/python" ]]; then
  PY="../.venv/bin/python"
else
  PY="python3"
fi

if [[ -d "data/models/all-MiniLM-L6-v2" ]]; then
  export MINIM_EMBEDDER_PATH="$PWD/data/models/all-MiniLM-L6-v2"
elif [[ -d "../data/models/all-MiniLM-L6-v2" ]]; then
  export MINIM_EMBEDDER_PATH="$PWD/../data/models/all-MiniLM-L6-v2"
fi

MODE="${1:-full}"
if [[ "$MODE" == "--smoke" ]]; then
  echo "=== Running MINIM-Metro Smoke Pipeline ==="
  "$PY" - <<'PY'
from metro.data_builder import generate_synthetic_afc_csv, build_metro_dataset
csv_p = generate_synthetic_afc_csv("data_metro/smoke_raw.csv", num_users=120, days=4, seed=42)
build_metro_dataset(csv_p, "data_metro/smoke_processed", max_users=120, window_size=4, max_windows_per_user=2, seed=0)
PY
  "$PY" -u -m metro.train_metro \
    --data_root data_metro/smoke_processed \
    --output_dir runs/metro_smoke \
    --device cuda --epochs 10 --batch_size 8 --loss_type ci_ce
  "$PY" -u -m metro.eval_utility_and_attack \
    --data_root data_metro/smoke_processed \
    --predictions runs/metro_smoke/predictions_test.jsonl \
    --output_json results/metro/smoke_benchmark.json
  exit 0
fi

RAW_INPUT="${2:-data_metro/raw/Hangzhou-mobility-data-set.zip}"
if [[ ! -f "data_metro/processed/manifest.jsonl" ]]; then
  echo "=== Building Hangzhou MINIM-Metro Dataset from $RAW_INPUT ==="
  "$PY" -u -m metro.data_builder \
    --input_path "$RAW_INPUT" \
    --output_root data_metro/processed \
    --max_users 800 \
    --window_size 4 \
    --max_windows_per_user 1 \
    --max_files 3 \
    --seed 0
fi

echo "=== Training MINIM-Metro (CI-CE) ==="
"$PY" -u -m metro.train_metro \
  --data_root data_metro/processed \
  --output_dir runs/metro_ci_ce \
  --device cuda --epochs 12 --batch_size 32 --gat_hidden 256 --gat_heads 4 --loss_type ci_ce

echo "=== Evaluating Baselines, Utility, and Privacy Attacks ==="
"$PY" -u -m metro.eval_utility_and_attack \
  --data_root data_metro/processed \
  --predictions runs/metro_ci_ce/predictions_test.jsonl \
  --output_json results/metro/benchmark_results.json

"$PY" -m metro.plot_results
