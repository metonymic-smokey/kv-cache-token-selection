"""Summaries, significance tests and figures from results/*.csv.

The unit of analysis is the question: recall is first averaged over every
layer, KV head, query head and decode step of a question, so the tests do not
treat thousands of correlated queries from one question as independent.

Outputs (results/):
  summary.md                tables + significance tests
  fig_recall_vs_cost.png    recall@32 vs cost, one panel per split
  fig_recall_vs_cost_main.png  same, test splits and main methods only
  fig_by_layer.png          recall by layer at the chosen budget
  fig_by_qtype.png          recall by question type at the chosen budget
  fig_answer_location.png   share of labelled answer-line tokens kept
  fig_multiplications.png   attention multiplications per query vector (computed)

Usage: python src/analyze.py
"""
import csv
import glob
import itertools
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
BUDGET = 0.10
SPLITS = [("dev", "Dev (vLLM + SGLang)"), ("test", "Test (LMCache)"), ("test_ood", "Out-of-domain test (FAISS)")]
# Same cost at every budget: 1/16 of the keys scanned (r = 4 of 64 dims, or N/16 centroids) plus B.
MATCHED = [("kmeans", 16), ("pca", 4), ("rp", 4)]
SAME_DIM = [(("pca", r), ("rp", r)) for r in (8, 16)]  # r = 4 is already in MATCHED
LABEL = {"exact": f"Exact top-{BUDGET:.0%} (oracle selection)", "recency": "Recency", "random": "Random", "rp": "Random proj.", "pca": "PCA", "kmeans": "k-means"}
COLOR = {"recency": "#8a8a8a", "random": "#c4c4c4", "rp": "#4f7cac", "pca": "#0d7680", "kmeans": "#ff2e7e"}


def name(m, p):
    if m in ("exact", "recency", "random"):
        return LABEL[m]
    if m == "rp":
        return f"{LABEL[m]} (ML baseline, r={p})"
    return f"{LABEL[m]} ({'r' if m != 'kmeans' else 'cluster'}={p})"


def load():
    rows = []
    for f in sorted(glob.glob(str(RES / "*.csv"))):
        if Path(f).name in ("index_build_time.csv", "kmeans_iters.csv", "end_to_end.csv", "answer_location.csv"):
            continue
        rows += list(csv.DictReader(open(f)))
    # per question: mean over layers and kv heads
    acc = defaultdict(list)
    for r in rows:
        k = (r["split"], r["context"], r["qid"], r["qtype"], r["method"], int(r["param"]), float(r["budget"]))
        acc[k].append((float(r["recall"]), float(r["mass"]), float(r["cost"])))
    per_q = {k: tuple(np.mean(v, axis=0)) for k, v in acc.items()}
    by_layer = defaultdict(list)
    for r in rows:
        if float(r["budget"]) == BUDGET:
            by_layer[(r["split"], r["method"], int(r["param"]), int(r["layer"]))].append(float(r["recall"]))
    return per_q, by_layer


def vec(per_q, split, m, p, b):
    """Per-question recall vector, in a fixed question order, for one method."""
    keys = sorted(k for k in per_q if k[0] == split and k[4] == m and k[5] == p and k[6] == b)
    return np.array([per_q[k][0] for k in keys]), np.array([per_q[k][2] for k in keys])


def paired(a, b, n_boot=10000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    return d.mean(), lo, hi, p


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def overheads():
    """Index build time relative to prefill, and the k-means iteration sweep."""
    out = []
    f = RES / "index_build_time.csv"
    if f.exists():
        rows = list(csv.DictReader(f.open()))
        out.append("\n## Index build time (Apple M4, PyTorch MPS)\n")
        out.append("Time to fit the index on every layer and KV head, divided by the model's prefill time for the same context.\n")
        out.append("| Context | Tokens | Prefill (s) | PCA fit / prefill | k-means (20 iters) fit / prefill |\n|---|---|---|---|---|")
        for r in rows:
            out.append(f"| {r['context']} | {r['tokens']} | {r['prefill_s']} | {float(r['pca_vs_prefill']):.2f} | {float(r['kmeans_vs_prefill']):.2f} |")
        out.append(f"| **Mean** | | | **{np.mean([float(r['pca_vs_prefill']) for r in rows]):.2f}** | "
                   f"**{np.mean([float(r['kmeans_vs_prefill']) for r in rows]):.2f}** |")
    f = RES / "kmeans_iters.csv"
    if f.exists():
        rows = list(csv.DictReader(f.open()))
        iters = sorted({int(r["iters"]) for r in rows})
        out.append("\n## k-means iterations: build time vs recall (cluster size 16, B = 10%)\n")
        out.append("| Split | " + " | ".join(f"{i} iter{'s' if i > 1 else ''}" for i in iters) + " |\n|---|" + "---|" * len(iters))
        for s, title in SPLITS:
            sr = [r for r in rows if r["split"] == s]
            if sr:
                cells = [f"{np.mean([float(r['recall']) for r in sr if int(r['iters']) == i]):.3f} @ "
                         f"{np.mean([float(r['fit_vs_prefill']) for r in sr if int(r['iters']) == i]):.2f}×" for i in iters]
                out.append(f"| {title} | " + " | ".join(cells) + " |")
        out.append("\nEach cell: recall@32 @ fit time as a multiple of prefill time.")
    return out


def bytes_per_token(per_q):
    """Cache bytes read per generated token, computed (not measured) from the model's shapes.

    bf16 keys and values (2 bytes each). With N context tokens and budget B:
      full attention   N * (K + V)
      k-means          (N / cluster) centroid keys + N int16 cluster labels + B*N * (K + V)
      PCA / random     N projected keys of r dims + B*N * (K + V)
      recency          B*N * (K + V)
    Hit rate = recall@32 (share of the true top-32 tokens that were selected);
    attention kept = attention mass on the tokens the model saw.
    """
    import json as _json
    traces = ROOT / "data" / "traces"
    ctx = []
    for d in sorted(p for p in traces.iterdir() if (p / "meta.json").exists()):
        meta = _json.loads((d / "meta.json").read_text())
        L, H, _, dim = np.load(d / "context_keys.npy", mmap_mode="r").shape
        split = _json.loads((ROOT / "data" / "contexts" / f"{d.name}.json").read_text())["split"]
        ctx.append((split, meta["n_ctx"], L, H, dim))
    if not ctx:
        return []
    MB = 1e6

    def cost(m, p, n, L, H, dim):
        key = L * H * dim * 2            # bytes of one token's keys, all layers and KV heads
        kv = 2 * key                     # keys + values
        sel = BUDGET * n * kv
        if m == "full":
            return n * kv, 0.0
        if m == "exact":                 # oracle: every key, then values of the selected tokens
            return n * key + BUDGET * n * key, 0.0
        if m == "kmeans":
            index = (n / p) * key + n * L * H * 2
            return index + sel, index
        if m in ("pca", "rp"):
            index = n * L * H * p * 2
            return index + sel, index
        return sel, 0.0                  # recency, random

    rows = [("full", 0), ("exact", 0), ("kmeans", 16), ("kmeans", 32), ("pca", 16), ("pca", 4), ("rp", 16), ("rp", 4), ("recency", 0)]
    L0, H0, d0 = ctx[0][2:]
    out = ["\n## Cache reads per generated token (computed from model shapes, not measured)\n",
           f"Qwen2.5-0.5B stores {2 * L0 * H0 * d0 * 2 / 1024:.0f} KB of keys + values per cached token "
           f"({L0} layers × {H0} KV heads × {d0} dims × K and V × 2 bytes, bf16). Budget B = {BUDGET:.0%}. "
           "Hit rate = recall@32 (share of the model's true top-32 tokens that were selected). "
           "Attention kept = share of the attention weight on the tokens the model saw. "
           "Index memory = extra storage on top of the cache. "
           "Hit rate and attention kept are measured; MB columns are arithmetic from the model's shapes, "
           "assuming bf16 centroids and projected keys and int16 cluster labels (the experiment code itself keeps "
           "these in fp32/int64). Excluded, because every method reads them: the 4 sink tokens and the question/answer "
           "tokens. Not counted: compute for scoring and top-k, and any speedup, which was not measured.\n"]
    for s, title in SPLITS:
        cs = [c for c in ctx if c[0] == s]
        if not cs:
            continue
        mean_n = np.mean([c[1] for c in cs])
        out.append(f"\n### {title}: {len(cs)} contexts, mean {mean_n:,.0f} tokens\n")
        out.append("| Method | Hit rate (recall@32) | Attention kept | MB read / token | vs full | Index memory (MB) | Index vs cache |\n"
                   "|---|---|---|---|---|---|---|")
        for m, p in rows:
            r = [cost(m, p, n, L, H, dim) for _, n, L, H, dim in cs]
            full = [n * 2 * L * H * dim * 2 for _, n, L, H, dim in cs]
            read = np.mean([x[0] for x in r]) / MB
            idx = np.mean([x[1] for x in r]) / MB
            frac = np.mean([x[0] / f for x, f in zip(r, full)])
            ifrac = np.mean([x[1] / f for x, f in zip(r, full)])
            if m == "full":              # sees every token: both are 1 by definition
                hit, mass, label = 1.0, 1.0, "Full attention (unmodified model)"
            else:
                keys = [k for k in per_q if k[0] == s and k[4] == m and k[5] == p and k[6] == BUDGET]
                hit = np.mean([per_q[k][0] for k in keys])
                mass = np.mean([per_q[k][1] for k in keys])
                label = name(m, p)
            out.append(f"| {label} | {hit:.3f} | {mass:.3f} | {read:.1f} | {frac:.1%} | {idx:.1f} | {ifrac:.1%} |")
    return out


def answer_location():
    """Do the methods keep the hand-labelled answer lines? (results/answer_location.csv)"""
    f = RES / "answer_location.csv"
    if not f.exists():
        return []
    rows = list(csv.DictReader(f.open()))
    val = defaultdict(dict)                       # (split, method, param, metric) -> {(context, qid): value}
    for r in rows:
        val[(r["split"], r["method"], int(r["param"]), r["metric"])][(r["context"], r["qid"])] = float(r["value"])

    def v(s, m, p, metric):
        d = val[(s, m, p, metric)]
        return np.array([d[k] for k in sorted(d)])

    order = [("exact", 0), ("kmeans", 16), ("pca", 16), ("pca", 4), ("rp", 16), ("rp", 4), ("recency", 0), ("random", 0)]
    out = ["\n## Answer-location check (B = 10%)\n",
           "Each question's hand-labelled answer lines (`answer_location`) mapped to context tokens. "
           "**Coverage** = share of those tokens the method selected, averaged over every query while the model answers. "
           "Random selection keeps about 10% by chance. Mean ± standard error over questions.\n"]
    for s, title in SPLITS:
        ref = v(s, "reference", 0, "attention_on_answer")
        if not len(ref):
            continue
        share = np.array([int(r["answer_tokens"]) / int(r["context_tokens"]) for r in rows
                          if r["split"] == s and r["method"] == "kmeans" and r["metric"] == "coverage"])
        out.append(f"\n### {title}: {len(ref)} questions\n")
        out.append(f"Answer lines are {np.median(share):.1%} of the context (median). Under full attention, they receive "
                   f"{ref.mean():.1%} of the attention weight, and hold {v(s, 'reference', 0, 'top32_in_answer').mean():.1%} "
                   "of the true top-32 tokens.\n")
        out.append("| Method | Answer-line coverage |\n|---|---|")
        for m, p in order:
            c = v(s, m, p, "coverage")
            if len(c):
                out.append(f"| {name(m, p)} | {c.mean():.3f} ± {c.std(ddof=1) / np.sqrt(len(c)):.3f} |")
        tests = [("k-means (cluster=16) vs PCA (r=4)", ("kmeans", 16), ("pca", 4)),
                 ("k-means (cluster=16) vs Random proj. (ML baseline, r=4)", ("kmeans", 16), ("rp", 4)),
                 ("k-means (cluster=16) vs Recency", ("kmeans", 16), ("recency", 0)),
                 ("k-means (cluster=16) vs Random", ("kmeans", 16), ("random", 0)),
                 (f"k-means (cluster=16) vs Exact top-{BUDGET:.0%} (oracle)", ("kmeans", 16), ("exact", 0))]
        res = [paired(v(s, *a, "coverage"), v(s, *b, "coverage")) for _, a, b in tests]
        adj = holm(np.array([r[3] for r in res]))
        out.append("\nPaired Wilcoxon on coverage over questions, Holm-corrected:\n")
        out.append("| Comparison | Mean diff | 95% CI | p (Holm) |\n|---|---|---|---|")
        for (lab, _, _), (d, lo, hi, _), p in zip(tests, res, adj):
            out.append(f"| {lab} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.2g} |")
    return out


def end_to_end():
    """Answer quality with selection running inside the model (results/end_to_end.csv)."""
    f = RES / "end_to_end.csv"
    if not f.exists():
        return []
    rows = list(csv.DictReader(f.open()))
    out = ["\n## End-to-end answer quality (selection inside the model, B = 10%)\n",
           "NLL = mean negative log-likelihood of the reference answer (lower is better). "
           "F1 = word-overlap F1. Same = answer identical to full attention. Mean over questions.\n"]
    order = [("full", "0"), ("exact", "0"), ("kmeans", "16"), ("pca", "16"), ("pca", "4"), ("rp", "16"), ("rp", "4"), ("recency", "0")]
    lab = {"full": "Full attention (unmodified model)"}
    for s, title in SPLITS:
        sr = [r for r in rows if r["split"] == s]
        if not sr:
            continue
        def v(m, p, field):
            keys = sorted((r["context"], r["qid"]) for r in sr if r["method"] == m and r["param"] == p)
            d = {(r["context"], r["qid"]): float(r[field]) for r in sr if r["method"] == m and r["param"] == p}
            return np.array([d[k] for k in keys])
        nq = len(v("full", "0", "nll"))
        out.append(f"\n### {title}: {nq} questions\n")
        out.append("| Method | Ref. NLL | Δ NLL vs full | F1 vs reference | F1 vs full answer | Same as full |\n|---|---|---|---|---|---|")
        base = v("full", "0", "nll")
        for m, p in order:
            nll = v(m, p, "nll")
            if len(nll) != nq:
                continue
            label = lab.get(m) or (f"Exact top-{BUDGET:.0%} (oracle selection)" if m == "exact" else name(m, int(p)))
            out.append(f"| {label} | {nll.mean():.3f} | {(nll - base).mean():+.3f} | {v(m, p, 'f1_ref').mean():.3f} | "
                       f"{v(m, p, 'f1_full').mean():.3f} | {v(m, p, 'same_full').mean():.0%} |")
        tests = [("k-means (cluster=16) vs full attention", ("kmeans", "16"), ("full", "0")),
                 ("k-means (cluster=16) vs PCA (r=4)", ("kmeans", "16"), ("pca", "4")),
                 ("k-means (cluster=16) vs Random proj. (ML baseline, r=4)", ("kmeans", "16"), ("rp", "4")),
                 ("PCA (r=16) vs Random proj. (ML baseline, r=16)", ("pca", "16"), ("rp", "16")),
                 ("k-means (cluster=16) vs Recency", ("kmeans", "16"), ("recency", "0"))]
        tests = [t for t in tests if len(v(*t[1], "nll")) == nq and len(v(*t[2], "nll")) == nq]
        if tests:
            res = [paired(v(*a, "nll"), v(*b, "nll")) for _, a, b in tests]
            adj = holm(np.array([r[3] for r in res]))
            out.append("\nPaired Wilcoxon on reference NLL (negative = first method better), Holm-corrected:\n")
            out.append("| Comparison | Mean Δ NLL | 95% CI | p (Holm) |\n|---|---|---|---|")
            for (lab_, _, _), (d, lo, hi, _), p in zip(tests, res, adj):
                out.append(f"| {lab_} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.2g} |")
    return out


def multiplications(per_q):
    """Multiplications per query vector (one layer, one query head), computed from shapes, not measured.

    n context tokens, d = head dim, b = B*n selected tokens. Every method scores the b selected keys
    (q·k for the softmax) and takes a weighted sum of their b values; on top of that, choosing them costs:
      full attention   scores and values for all n tokens
      exact (oracle)   n·d to score every key exactly
      k-means          (n / cluster)·d for the centroids
      PCA / random     n·r for the projected keys (projecting q itself, r·d, is negligible and left out)
      recency/random   nothing (no query-dependent choice)
    Returns (summary lines, rows) with rows = (label, short label, scoring, values, recall on test, method).
    """
    import json as _json
    traces = ROOT / "data" / "traces"
    ctx = []
    for d in sorted(p for p in traces.iterdir() if (p / "meta.json").exists()) if traces.exists() else []:
        n = _json.loads((d / "meta.json").read_text())["n_ctx"]
        dim = np.load(d / "context_keys.npy", mmap_mode="r").shape[-1]
        ctx.append((n, dim))
    if not ctx:
        return [], []
    n, d = float(np.mean([c[0] for c in ctx])), ctx[0][1]
    b = BUDGET * n

    def count(m, p):
        if m == "full":
            return n * d, n * d
        pick = {"exact": n * d - b * d,  # the selected keys were already scored
                "kmeans": (n / p) * d if m == "kmeans" else 0,
                "pca": n * p, "rp": n * p}.get(m, 0.0)
        return pick + b * d, b * d

    order = [("full", 0), ("exact", 0), ("kmeans", 16), ("pca", 16), ("pca", 4), ("rp", 16), ("rp", 4), ("recency", 0), ("random", 0)]
    short = {"full": "Full\nattention", "exact": "Oracle\ntop-10%", "kmeans": "k-means\n16",
             "recency": "Recency", "random": "Random"}
    rows = []
    for m, p in order:
        sc, va = count(m, p)
        if m == "full":
            rec, lab = 1.0, "Full attention (unmodified model)"
        else:
            keys = [k for k in per_q if k[0] == "test" and k[4] == m and k[5] == p and k[6] == BUDGET]
            rec, lab = (np.mean([per_q[k][0] for k in keys]) if keys else float("nan")), name(m, p)
        rows.append((lab, short.get(m) or f"{'PCA' if m == 'pca' else 'Baseline'}\nr={p}", sc, va, rec, m))
    full_total = 2 * n * d
    out = ["\n## Multiplications per query vector (computed from shapes, not measured)\n",
           f"One query head in one layer, mean context of {n:,.0f} tokens across all splits, head dim {d}, "
           f"budget B = {BUDGET:.0%} ({b:,.0f} tokens). Scoring = q·k products, including choosing the tokens; "
           "values = the attention-weighted sum over the selected tokens' values. Not counted: softmax, top-k, "
           "projecting the query (r × 64, negligible), and building the index (see build time above). "
           "Sparse attention in this project is simulated by masking, so no wall-clock speedup was measured.\n",
           "| Method | Recall@32 (test) | Scoring (×1000) | Values (×1000) | Total (×1000) | vs full |",
           "|---|---|---|---|---|---|"]
    for lab, _, sc, va, rec, _ in rows:
        out.append(f"| {lab} | {rec:.3f} | {sc / 1e3:,.0f} | {va / 1e3:,.0f} | {(sc + va) / 1e3:,.0f} | {(sc + va) / full_total:.1%} |")
    return out, rows


def main():
    per_q, by_layer = load()
    splits = [s for s in SPLITS if any(k[0] == s[0] for k in per_q)]
    methods = sorted({(k[4], k[5]) for k in per_q}, key=lambda x: (list(LABEL).index(x[0]), x[1]))
    budgets = sorted({k[6] for k in per_q})
    out = ["# Results\n",
           f"Recall@32 against exact top-k. Each question's recall is averaged over all layers, heads and decode steps; "
           f"tables show the mean over questions. Budget B = {BUDGET:.0%} of context tokens unless noted.\n"]

    for s, title in splits:
        nq = len(vec(per_q, s, "exact", 0, BUDGET)[0])
        out.append(f"\n## {title}: {nq} questions\n")
        out.append("| Method | Recall@32 | Cost (share of cache read) |\n|---|---|---|")
        out.append("| Full attention (unmodified model) | 1.000 (by definition) | 1.000 |")
        for m, p in methods:
            r, c = vec(per_q, s, m, p, BUDGET)
            out.append(f"| {name(m, p)} | {r.mean():.3f} ± {r.std(ddof=1) / np.sqrt(len(r)):.3f} | {c.mean():.3f} |")

        out.append(f"\n**Matched cost** (all three read {vec(per_q, s, 'kmeans', 16, BUDGET)[1].mean():.3f} of the cache). "
                   "Paired Wilcoxon signed-rank tests over questions, Holm-corrected; 95% bootstrap CI of the mean difference.\n")
        out.append("| Comparison | Mean diff | 95% CI | p (Holm) |\n|---|---|---|---|")
        tests = []
        for (m1, p1), (m2, p2) in itertools.combinations(MATCHED, 2):
            tests.append((f"{name(m1, p1)} − {name(m2, p2)}", vec(per_q, s, m1, p1, BUDGET)[0], vec(per_q, s, m2, p2, BUDGET)[0]))
        for (m1, p1), (m2, p2) in SAME_DIM:
            tests.append((f"{name(m1, p1)} − {name(m2, p2)} (same dims)", vec(per_q, s, m1, p1, BUDGET)[0], vec(per_q, s, m2, p2, BUDGET)[0]))
        tests.append(("k-means (cluster=16) − Recency", vec(per_q, s, "kmeans", 16, BUDGET)[0], vec(per_q, s, "recency", 0, BUDGET)[0]))
        res = [paired(a, b) for _, a, b in tests]
        adj = holm(np.array([r[3] for r in res]))
        for (lab, _, _), (d, lo, hi, _), p in zip(tests, res, adj):
            out.append(f"| {lab} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.2g} |")

        out.append("\n**By budget** (recall@32, with cost in brackets; budget = share of code tokens kept)\n")
        out.append("| Method | " + " | ".join(f"B = {b:.0%}" for b in budgets) + " |\n|---|" + "---|" * len(budgets))
        for m, p in [("kmeans", 16), ("kmeans", 32), ("kmeans", 64), ("pca", 4), ("pca", 16), ("rp", 4), ("rp", 16),
                     ("recency", 0), ("random", 0)]:
            cells = []
            for b in budgets:
                r, c = vec(per_q, s, m, p, b)
                cells.append(f"{r.mean():.3f} ({c.mean():.2f})")
            out.append(f"| {name(m, p)} | " + " | ".join(cells) + " |")

        out.append("\n**By question type** (recall@32 at the budget above)\n")
        qtypes = sorted({k[3] for k in per_q if k[0] == s})
        out.append("| Method | " + " | ".join(qtypes) + " |\n|---|" + "---|" * len(qtypes))
        for m, p in [("kmeans", 16), ("pca", 16), ("rp", 16), ("recency", 0)]:
            cells = []
            for t in qtypes:
                v = [per_q[k][0] for k in per_q if k[0] == s and k[3] == t and k[4] == m and k[5] == p and k[6] == BUDGET]
                cells.append(f"{np.mean(v):.3f}")
            out.append(f"| {name(m, p)} | " + " | ".join(cells) + " |")

    out += overheads()
    out += bytes_per_token(per_q)
    mult_lines, mult_rows = multiplications(per_q)
    out += mult_lines
    out += answer_location()
    out += end_to_end()
    (RES / "summary.md").write_text("\n".join(out) + "\n")

    # Figure 1: recall vs cost, one panel per split
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, title) in zip(axes, splits):
        ax.axhline(1.0, color="black", ls="--", lw=1, label="Full attention (unmodified model):\nrecall 1.0 at cost 1.0")
        for m, p in methods:
            if m == "exact":
                continue
            pts = [(vec(per_q, s, m, p, b)[1].mean(), vec(per_q, s, m, p, b)[0].mean()) for b in budgets]
            xs, ys = zip(*pts)
            ls = {4: ":", 8: "--", 16: "-", 32: "--", 64: ":", 0: "-"}[p]
            ax.plot(xs, ys, ls, marker="o", ms=3.5, color=COLOR[m], label=name(m, p))
        ax.set_title(title)
        ax.set_xlabel("Share of cache read (cost)")
        ax.set_xlim(0, 0.6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Recall@32 vs exact top-k")
    axes[0].set_ylim(0, 1.05)
    axes[-1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(RES / "fig_recall_vs_cost.png", dpi=160)

    # Figure 1b: recall vs cost, test splits only, main methods only
    main = [("kmeans", 16), ("pca", 4), ("pca", 16), ("rp", 4), ("recency", 0), ("random", 0)]
    tests = [x for x in splits if x[0] != "dev"]
    fig, axes = plt.subplots(1, len(tests), figsize=(5.4 * len(tests), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, title) in zip(axes, tests):
        ax.axhline(1.0, color="black", ls="--", lw=1, label="Full attention (unmodified model), cost 1.0")
        for m, p in main:
            pts = [(vec(per_q, s, m, p, b)[1].mean(), vec(per_q, s, m, p, b)[0].mean()) for b in budgets]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ":" if p == 4 else "-", marker="o", ms=4, lw=2 if m == "kmeans" else 1.4,
                    color=COLOR[m], label=name(m, p))
            if m == "kmeans":
                i = budgets.index(BUDGET)
                ax.annotate(f"{ys[i]:.2f} at {BUDGET:.0%} budget", (xs[i], ys[i]), xytext=(12, -16),
                            textcoords="offset points", fontsize=8, color=COLOR[m])
        ax.set_title(title)
        ax.set_xlabel("Share of cache read (cost)")
        ax.set_xlim(0, 0.6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Recall@32 vs exact top-k")
    axes[0].set_ylim(0, 1.05)
    axes[-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.5, 0.005, "Each point is one budget (2%, 5%, 10%, 20% of code tokens). "
             "k-means (cluster 16), PCA (r=4) and random projection (r=4) have the same cost at each budget.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RES / "fig_recall_vs_cost_main.png", dpi=160)

    # Figure 2: recall by layer
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, title) in zip(axes, splits):
        ax.axhline(1.0, color="black", ls="--", lw=1, label="Full attention (unmodified model)")
        for m, p in [("kmeans", 16), ("pca", 16), ("pca", 4), ("rp", 16), ("recency", 0)]:
            layers = sorted({k[3] for k in by_layer if k[0] == s and k[1] == m and k[2] == p})
            ax.plot(layers, [np.mean(by_layer[(s, m, p, l)]) for l in layers], marker="o", ms=3,
                    color=COLOR[m], ls="-" if p in (16, 0) else ":", label=name(m, p))
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Recall@32 at B = {BUDGET:.0%}")
    axes[-1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(RES / "fig_by_layer.png", dpi=160)

    # Figure 3: recall by question type
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4), sharey=True)
    axes = np.atleast_1d(axes)
    sel = [("kmeans", 16), ("pca", 16), ("rp", 16), ("recency", 0)]
    for ax, (s, title) in zip(axes, splits):
        ax.axhline(1.0, color="black", ls="--", lw=1, label="Full attention (unmodified model)")
        qtypes = sorted({k[3] for k in per_q if k[0] == s})
        w = 0.8 / len(sel)
        for i, (m, p) in enumerate(sel):
            vals = [np.mean([per_q[k][0] for k in per_q if k[0] == s and k[3] == t and k[4] == m and k[5] == p and k[6] == BUDGET]) for t in qtypes]
            ax.bar(np.arange(len(qtypes)) + i * w, vals, w, color=COLOR[m], label=name(m, p))
        ax.set_xticks(np.arange(len(qtypes)) + 0.4 - w / 2, [t.replace("_", "\n") for t in qtypes], fontsize=8)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel(f"Recall@32 at B = {BUDGET:.0%}")
    axes[-1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(RES / "fig_by_qtype.png", dpi=160)
    # Figure 5: answer-line coverage
    f = RES / "answer_location.csv"
    if f.exists():
        al = list(csv.DictReader(f.open()))
        sel = [("exact", 0), ("kmeans", 16), ("pca", 16), ("pca", 4), ("rp", 16), ("rp", 4), ("recency", 0), ("random", 0)]
        shown = [x for x in splits if any(r["split"] == x[0] for r in al)]
        fig, axes = plt.subplots(1, len(shown), figsize=(5.2 * len(shown), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (s_, title) in zip(axes, shown):
            vals = [np.mean([float(r["value"]) for r in al if r["split"] == s_ and r["method"] == m
                             and int(r["param"]) == p and r["metric"] == "coverage"]) for m, p in sel]
            colors = ["#222222" if m == "exact" else COLOR[m] for m, _ in sel]
            hatches = ["" if p in (0, 16) else "//" for _, p in sel]
            bars = ax.bar(range(len(sel)), vals, color=colors)
            for b_, h in zip(bars, hatches):
                b_.set_hatch(h)
            short = {"exact": "Oracle\ntop-10%", "kmeans": "k-means\n16", "recency": "Recency", "random": "Random"}
            ax.set_xticks(range(len(sel)), [short.get(m) or f"{'PCA' if m == 'pca' else 'Baseline'}\nr={p}" for m, p in sel],
                          fontsize=8)
            ax.axhline(BUDGET, color="black", ls=":", lw=1)
            ax.set_title(title)
            ax.grid(alpha=0.3, axis="y")
        axes[0].set_ylabel(f"Share of answer-line tokens kept (B = {BUDGET:.0%})")
        axes[0].set_ylim(0, 0.4)
        fig.text(0.5, 0.005, "Baseline = random projection (ML baseline). Dotted line = random selection (10%). "
                 "Recency is all-or-nothing per question: ~1.0 when the answer is at the end of the context, ~0 otherwise.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(RES / "fig_answer_location.png", dpi=160)

    # Figure 6: multiplications per query vector
    if mult_rows:
        fig, ax = plt.subplots(figsize=(9, 4.4))
        xs = np.arange(len(mult_rows))
        colors = ["#222222" if m in ("full", "exact") else COLOR[m] for *_, m in mult_rows]
        sc = np.array([r[2] for r in mult_rows]) / 1e3
        va = np.array([r[3] for r in mult_rows]) / 1e3
        ax.bar(xs, sc, color=colors, label="Scoring (q·k, incl. choosing tokens)")
        ax.bar(xs, va, bottom=sc, color=colors, alpha=0.4, hatch="//", edgecolor="white",
               label="Weighted sum of values")
        for x, (_, _, s_, v_, rec, _) in zip(xs, mult_rows):
            ax.text(x, (s_ + v_) / 1e3 + 15, f"{(s_ + v_) / (mult_rows[0][2] + mult_rows[0][3]):.0%}\nrecall {rec:.2f}",
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xs, [r[1] for r in mult_rows], fontsize=8)
        ax.set_ylabel("Multiplications per query vector (thousands)")
        ax.set_ylim(0, (mult_rows[0][2] + mult_rows[0][3]) / 1e3 * 1.18)
        ax.set_title(f"Attention multiplications at B = {BUDGET:.0%} (computed from shapes; labels: share of full, recall on test)",
                     fontsize=9.5)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3, axis="y")
        fig.text(0.5, 0.005, "Baseline = random projection (ML baseline). One query head in one layer. "
                 "Index build cost and softmax/top-k not included; no hardware speedup was measured.",
                 ha="center", fontsize=7.5)
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        fig.savefig(RES / "fig_multiplications.png", dpi=160)

    print((RES / "summary.md").read_text())


if __name__ == "__main__":
    main()
