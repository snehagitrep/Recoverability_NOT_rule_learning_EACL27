#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CONFIG="${CONFIG:-configs/config.yaml}"
PYTHON="${PYTHON:-python}"

"$PYTHON" scripts/00_generate_tts.py --config "$CONFIG" --resume
"$PYTHON" scripts/01_extract_features.py --config "$CONFIG"
"$PYTHON" scripts/02_baselines.py --config "$CONFIG"
"$PYTHON" scripts/03_exp1_probing.py --config "$CONFIG"
"$PYTHON" scripts/04_exp2_masking.py --config "$CONFIG"
"$PYTHON" scripts/05_exp3_synthetic.py --config "$CONFIG"
"$PYTHON" scripts/06_make_tables_figures.py --config "$CONFIG"
