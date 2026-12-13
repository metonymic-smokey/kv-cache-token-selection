"""Trade-off between k-means fitting time and recall, by number of Lloyd iterations.

For each context, layer and KV head: fit k-means (cluster size 16) with
1, 2, 5, 10 and 20 iterations, time the fit, and measure recall@32 at a 10%
budget over all decode queries, exactly as evaluate.py scores k-means.

Output: results/kmeans_iters.csv (one row per context and iteration count) and
results/fig_kmeans_iters.png.
Usage: python src/kmeans_iters.py [--plot-only]
"""
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import DEV, SINKS, TOP_K, kmeans, load_context

ROOT = Path(__file__).resolve().parent.parent
ITERS = [1, 2, 5, 10, 20]
BUDGET = 0.10
CLUSTER = 16


def sync():
    if DEV.type == "mps":
        torch.mps.synchronize()
    elif DEV.type == "cuda":
        torch.cuda.synchronize()


def main():
    rows = []
    for d in sorted(p for p in (ROOT / "data" / "traces").iterdir() if (p / "meta.json").exists()):
        meta, keys, qs = load_context(d.name)
        split = json.loads((ROOT / "data" / "contexts" / f"{d.name}.json").read_text())["split"]
        L, H, N, dim = keys.shape
        group = meta["num_q_heads"] // H
        fit_t, rec = defaultdict(float), defaultdict(list)
        for l in range(L):
            for g in range(H):
                K = torch.from_numpy(np.asarray(keys[l, g, SINKS:], dtype=np.float32)).to(DEV)
                n = K.shape[0]
                heads = list(range(g * group, (g + 1) * group))
                Q = torch.cat([torch.from_numpy(q["queries"][l, heads].astype(np.float32)).reshape(-1, dim)
                               for q in qs]).to(DEV)
                topk = (Q @ K.T).topk(TOP_K, dim=1).indices
                b = int(BUDGET * n)
                for it in ITERS:
                    gen = torch.Generator().manual_seed(1000 * l + g)
                    sync(); t0 = time.perf_counter()
                    cent, labels = kmeans(K, max(1, n // CLUSTER), it, gen)
                    sync(); fit_t[it] += time.perf_counter() - t0
                    order = (Q @ cent.T)[:, labels].topk(b, dim=1).indices
                    sel = torch.zeros(Q.shape[0], n, dtype=torch.bool, device=DEV).scatter_(1, order, True)
                    rec[it].append(sel.gather(1, topk).float().mean().item())
        for it in ITERS:
            rows.append({"context": d.name, "split": split, "iters": it, "fit_s": round(fit_t[it], 3),
                         "fit_vs_prefill": round(fit_t[it] / meta["prefill_seconds"], 3),
                         "recall": round(float(np.mean(rec[it])), 4)})
        print(d.name, [(r["iters"], r["recall"], r["fit_vs_prefill"]) for r in rows[-len(ITERS):]], flush=True)

    with (ROOT / "results" / "kmeans_iters.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plot(rows)


SPLIT_LABEL = [("dev", "Dev (vLLM + SGLang)", "#4f7cac"), ("test", "Test (LMCache)", "#ff2e7e"),
               ("test_ood", "Out-of-domain test (FAISS)", "#0d7680")]


def plot(rows):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for split, label, color in SPLIT_LABEL:
        sr = [r for r in rows if r["split"] == split]
        if not sr:
            continue
        xs = [np.mean([float(r["fit_vs_prefill"]) for r in sr if int(r["iters"]) == it]) for it in ITERS]
        ys = [np.mean([float(r["recall"]) for r in sr if int(r["iters"]) == it]) for it in ITERS]
        ax.plot(xs, ys, marker="o", color=color, label=label)
        for x, y, it in zip(xs, ys, ITERS):
            ax.annotate(f"{it}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.set_xlabel("k-means build time / prefill time")
    ax.set_ylabel(f"Recall@32 at B = {BUDGET:.0%}")
    ax.set_title("k-means iterations: build time vs recall")
    ax.grid(alpha=0.3)
    ax.legend(title="Numbers on points = iterations", title_fontsize=8, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "fig_kmeans_iters.png", dpi=160)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:   # redraw from results/kmeans_iters.csv without re-running the sweep
        plot(list(csv.DictReader((ROOT / "results" / "kmeans_iters.csv").open())))
    else:
        main()
