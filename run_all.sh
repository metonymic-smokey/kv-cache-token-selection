#!/usr/bin/env bash
# Reproduce every result from the committed contexts and questions.
# Downloads Qwen2.5-0.5B-Instruct (~1 GB) from Hugging Face on first run and
# writes ~1 GB of traces to data/traces/. Overwrites results/.
# Uses an NVIDIA GPU if present, else Apple MPS, else CPU (CPU is very slow).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"

echo "== 1/7 Run the model on every context, save keys and queries"
"$PY" src/collect.py
echo "== 2/7 Score every method against exact top-32"
"$PY" src/evaluate.py
echo "== 3/7 Index build time"
"$PY" src/time_index.py
echo "== 4/7 k-means iterations vs recall"
"$PY" src/kmeans_iters.py
echo "== 5/7 Answer-location check: are the labelled answer lines kept?"
"$PY" src/answer_location.py
echo "== 6/7 Selection inside the model: answer quality"
"$PY" src/end_to_end.py
echo "== 7/7 Tables, significance tests, figures -> results/summary.md"
"$PY" src/analyze.py > /dev/null
echo "Done. See results/summary.md and results/fig_*.png"
