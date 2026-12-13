#!/usr/bin/env bash
# Reproduce every result from the committed contexts and questions.
# Downloads Qwen2.5-0.5B-Instruct (~1 GB) from Hugging Face on first run and
# writes ~1 GB of traces to data/traces/. Overwrites results/.
# Uses an NVIDIA GPU if present, else Apple MPS, else CPU (CPU is very slow).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"

echo "== 1/6 Run the model on every context, save keys and queries"
"$PY" src/collect.py
echo "== 2/6 Score every method against exact top-32"
"$PY" src/evaluate.py
echo "== 3/6 Index build time"
"$PY" src/time_index.py
echo "== 4/6 k-means iterations vs recall"
"$PY" src/kmeans_iters.py
echo "== 5/6 Selection inside the model: answer quality"
"$PY" src/end_to_end.py
echo "== 6/6 Tables, significance tests, figures -> results/summary.md"
"$PY" src/analyze.py > /dev/null
echo "Done. See results/summary.md and results/fig_*.png"
