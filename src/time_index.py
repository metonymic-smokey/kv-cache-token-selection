"""Time how long building each index takes, relative to the model's prefill.

For every context, fits PCA (SVD of centered keys) and k-means (cluster size 16,
20 iterations) on the context keys of every layer and KV head, exactly as
evaluate.py does, and reports the total next to the measured prefill time.

Output: results/index_build_time.csv and a printed table.
Usage: python src/time_index.py
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import DEV, KMEANS_ITERS, SINKS, kmeans

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "data" / "traces"


def sync():
    if DEV.type == "mps":
        torch.mps.synchronize()
    elif DEV.type == "cuda":
        torch.cuda.synchronize()


def main():
    rows = []
    for d in sorted(p for p in TRACES.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        keys = np.load(d / "context_keys.npy", mmap_mode="r")
        L, H, N, _ = keys.shape
        t_pca = t_km = 0.0
        gen = torch.Generator().manual_seed(0)
        for l in range(L):
            for g in range(H):
                K = torch.from_numpy(np.asarray(keys[l, g, SINKS:], dtype=np.float32)).to(DEV)
                sync(); t0 = time.perf_counter()
                mu = K.mean(0, keepdim=True)
                torch.linalg.svd((K - mu).cpu(), full_matrices=False)
                sync(); t1 = time.perf_counter()
                kmeans(K, max(1, K.shape[0] // 16), KMEANS_ITERS, gen)
                sync(); t2 = time.perf_counter()
                t_pca += t1 - t0
                t_km += t2 - t1
        rows.append({"context": d.name, "tokens": N, "prefill_s": round(meta["prefill_seconds"], 2),
                     "pca_fit_s": round(t_pca, 2), "kmeans_fit_s": round(t_km, 2),
                     "pca_vs_prefill": round(t_pca / meta["prefill_seconds"], 3),
                     "kmeans_vs_prefill": round(t_km / meta["prefill_seconds"], 3)})
        print(rows[-1], flush=True)
    with (ROOT / "results" / "index_build_time.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
