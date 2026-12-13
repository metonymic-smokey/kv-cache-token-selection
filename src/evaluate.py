"""Offline evaluation of KV-cache token selection methods on saved traces.

For every decode query (each layer, query head, generated token) we compare a
method's selected context tokens against the exact top-k by attention score.
The first SINKS context tokens and all question/answer tokens (the suffix) are
always attended, so methods only choose among the remaining context tokens.

Methods (each picks B tokens per query):
  exact     score every key exactly (ground truth / upper bound, cost 1.0)
  recency   the B most recent context tokens (rule-based, no learning)
  random    B random tokens
  rp        random projection of keys and queries to r dims (no fitting)
  pca       PCA of the context keys, score in the top-r principal directions
  kmeans    cluster the keys; score centroids, take tokens of the best clusters

Cost = fraction of full-precision context-key reads relative to full attention:
  recency/random  B/N
  rp/pca          (N*r/d + B)/N      (scan all keys in r dims, then read B)
  kmeans          (C + B)/N          (score C centroids, then read B)

Output: results/<context_id>.csv with one row per
(question, layer, kv_head, method, param, budget) averaged over query heads
and decode steps.

Usage: python src/evaluate.py [context_id ...]   (default: all collected)
"""
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "data" / "traces"
RESULTS = ROOT / "results"

SINKS = 4
TOP_K = 32                              # recall@k target set size
BUDGETS = [0.02, 0.05, 0.10, 0.20]      # fraction of candidate context tokens
RP_DIMS = [4, 8, 16]
PCA_DIMS = [4, 8, 16]
CLUSTER_SIZES = [16, 32, 64]            # average tokens per k-means cluster
KMEANS_ITERS = 20
SEED = 0
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def kmeans(x: torch.Tensor, c: int, iters: int, gen: torch.Generator):
    """Lloyd's algorithm with random initial centroids. Returns (centroids, labels)."""
    cent = x[torch.randperm(x.shape[0], generator=gen)[:c].to(x.device)].clone()
    for _ in range(iters):
        d = (x * x).sum(1, keepdim=True) - 2 * x @ cent.T + (cent * cent).sum(1)
        labels = d.argmin(1)
        sums = torch.zeros_like(cent).index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=c).unsqueeze(1).to(x.dtype)
        empty = counts.squeeze(1) == 0
        cent = torch.where(empty.unsqueeze(1), cent, sums / counts.clamp(min=1))
    d = (x * x).sum(1, keepdim=True) - 2 * x @ cent.T + (cent * cent).sum(1)
    return cent, d.argmin(1)


def load_context(cid):
    meta = json.loads((TRACES / cid / "meta.json").read_text())
    keys = np.load(TRACES / cid / "context_keys.npy", mmap_mode="r")
    qs = []
    for q in meta["questions"]:
        z = np.load(TRACES / cid / f"{q['qid']}.npz")
        qs.append({"qid": q["qid"], "type": q.get("type", ""), "queries": z["queries"],
                   "pos": z["query_pos"], "suffix_keys": z["suffix_keys"]})
    return meta, keys, qs


def eval_group(K, Q, logits_suf, row_qid, n_qids, d, gen, on_select=None):
    """Evaluate all methods for one (layer, kv_head), fitting each index once.

    Q: [rows, d] queries from all questions; logits_suf: [rows, M] suffix logits
    (-inf where not visible); row_qid: [rows] question index. Yields per-question dicts.
    on_select(method, param, order, info), if given, receives each method's ranked
    candidate positions (order[:, :b] is the selection at budget b) and
    info = {"n", "p_cand", "topk"}; used by answer_location.py.
    """
    scale = 1.0 / math.sqrt(d)
    Kc = K[SINKS:]                                  # candidate keys [n, d]
    n = Kc.shape[0]
    logits_ctx = (Q @ K.T) * scale                  # [rows, N]
    m = torch.maximum(logits_ctx.max(1).values, logits_suf.max(1).values).unsqueeze(1)
    e_ctx, e_suf = torch.exp(logits_ctx - m), torch.exp(logits_suf - m)
    z = e_ctx.sum(1) + e_suf.sum(1)
    p_cand = e_ctx[:, SINKS:] / z.unsqueeze(1)      # attention prob of each candidate
    always_kept = (e_ctx[:, :SINKS].sum(1) + e_suf.sum(1)) / z
    true_scores = logits_ctx[:, SINKS:]
    topk = true_scores.topk(TOP_K, dim=1).indices
    max_b = max(1, int(BUDGETS[-1] * n))

    def evaluate(method, param, scores, cost_fn):
        order = scores.topk(max_b, dim=1).indices    # sorted best-first, so prefixes give smaller budgets
        if on_select is not None:
            on_select(method, param, order, {"n": n, "p_cand": p_cand, "topk": topk})
        for frac in BUDGETS:
            b = max(1, int(frac * n))
            sel = torch.zeros_like(p_cand, dtype=torch.bool).scatter_(1, order[:, :b], True)
            recall = sel.gather(1, topk).float().mean(1)
            mass = always_kept + (p_cand * sel).sum(1)
            cnt = torch.bincount(row_qid, minlength=n_qids).float()
            rec_q = torch.zeros(n_qids, device=Q.device).index_add_(0, row_qid, recall) / cnt
            mass_q = torch.zeros(n_qids, device=Q.device).index_add_(0, row_qid, mass) / cnt
            for i in range(n_qids):
                yield i, {"method": method, "param": param, "budget": frac, "cost": cost_fn(b),
                          "recall": rec_q[i].item(), "mass": mass_q[i].item()}

    yield from evaluate("exact", 0, true_scores, lambda b: 1.0)
    pos = torch.arange(n, device=Q.device, dtype=Q.dtype).expand(Q.shape[0], n)
    yield from evaluate("recency", 0, pos, lambda b: b / n)
    rnd = torch.rand(Q.shape[0], n, generator=gen, device="cpu").to(Q.device)
    yield from evaluate("random", 0, rnd, lambda b: b / n)

    for r in RP_DIMS:
        R = (torch.randn(d, r, generator=gen) / math.sqrt(r)).to(Q.device)
        yield from evaluate("rp", r, (Q @ R) @ (Kc @ R).T, lambda b, r=r: (n * r / d + b) / n)

    # Ranking by q.k across tokens equals ranking by q.(k - mean): centered PCA keeps that order.
    mu = Kc.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd((Kc - mu).cpu(), full_matrices=False)
    for r in PCA_DIMS:
        P = vh[:r].T.to(Q.device)
        yield from evaluate("pca", r, (Q @ P) @ ((Kc - mu) @ P).T, lambda b, r=r: (n * r / d + b) / n)

    for cs in CLUSTER_SIZES:
        c = max(1, n // cs)
        cent, labels = kmeans(Kc, c, KMEANS_ITERS, gen)
        # Each token inherits its centroid's score: top-B = best clusters first.
        scores = (Q @ cent.T)[:, labels]
        yield from evaluate("kmeans", cs, scores, lambda b, c=c: (c + b) / n)


def group_inputs(keys, qs, l, g, group):
    """Seeded generator, context keys and all questions' queries for one (layer, kv_head)."""
    _, _, n_ctx, d = keys.shape
    gen = torch.Generator().manual_seed(SEED + 1000 * l + g)
    K = torch.from_numpy(np.asarray(keys[l, g], dtype=np.float32)).to(DEV)
    heads = list(range(g * group, (g + 1) * group))
    Qs, sufs, qids = [], [], []
    for i, q in enumerate(qs):
        Q = torch.from_numpy(q["queries"][l, heads].astype(np.float32)).reshape(-1, d).to(DEV)
        Ks = torch.from_numpy(q["suffix_keys"][l, g].astype(np.float32)).to(DEV)
        pos = torch.from_numpy(q["pos"]).to(DEV).repeat(group)          # head-major rows
        lg = (Q @ Ks.T) / math.sqrt(d)
        visible = (n_ctx + torch.arange(Ks.shape[0], device=DEV)).unsqueeze(0) <= pos.unsqueeze(1)
        Qs.append(Q)
        sufs.append(lg.masked_fill(~visible, float("-inf")))
        qids.append(torch.full((Q.shape[0],), i, device=DEV))
    M = max(x.shape[1] for x in sufs)
    suf = torch.cat([torch.nn.functional.pad(x, (0, M - x.shape[1]), value=float("-inf")) for x in sufs])
    return gen, K, torch.cat(Qs), suf, torch.cat(qids)


def run_context(cid):
    meta, keys, qs = load_context(cid)
    L, H_kv, n_ctx, d = keys.shape
    H_q = meta["num_q_heads"]
    group = H_q // H_kv
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{cid}.csv"
    split = json.loads((ROOT / "data" / "contexts" / f"{cid}.json").read_text())["split"]
    fields = ["context", "split", "qid", "qtype", "layer", "kv_head", "method", "param",
              "budget", "cost", "recall", "mass"]
    t0 = time.time()
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for l in range(L):
            for g in range(H_kv):
                gen, K, Q, suf, qids = group_inputs(keys, qs, l, g, group)
                for i, row in eval_group(K, Q, suf, qids, len(qs), d, gen):
                    w.writerow({"context": cid, "split": split, "qid": qs[i]["qid"], "qtype": qs[i]["type"],
                                "layer": l, "kv_head": g, **row})
            print(f"[{cid}] layer {l + 1}/{L} done ({time.time() - t0:.0f}s)", flush=True)


def main():
    ids = sys.argv[1:] or sorted(p.name for p in TRACES.iterdir() if (p / "meta.json").exists())
    for cid in ids:
        run_context(cid)


if __name__ == "__main__":
    main()
