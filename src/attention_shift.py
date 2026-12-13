"""Attention shift: does attention move to the line whose value is being written?

One question only: FAISS q2 (context faiss_clustering), "default number of
k-means iterations and of redos". The model answers "25" (niter, line
Clustering.h:24) and "1" (nredo, line Clustering.h:27). At the decode step that
writes each value ("25" is tokenized "2","5"; the "2" step is used), we measure
for each of the two lines, averaged over all layers and query heads:

  share     share of attention to code tokens that lands on the line
            (sinks and question/answer tokens excluded, renormalized)
  top32     how many of the true top-32 code tokens (by q.k) lie on the line
  kmeans    share of the line's tokens k-means keeps at budget B = 10%
            (cluster size 16, 20 iterations, same seeds as evaluate.py)

Generated tokens are re-tokenized from model_answer_full_attention in
meta.json; query i predicts generated token i.

Output: results/attention_shift.md (also printed)
Usage: python src/attention_shift.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from answer_location import answer_positions
from collect import MODEL
from evaluate import SEED, SINKS, kmeans

CID, QID, B = "faiss_clustering", "q2", 0.10
LINES = {"niter": "Clustering.h:24", "nredo": "Clustering.h:27"}
OUT = Path("results/attention_shift.md")


def find_steps(tok, gen, T):
    """Step index where the model writes "25" (its "2" token) and "1"."""
    word = [tok.decode([t]).strip() for t in gen]
    steps = {}
    for i, w in enumerate(word[:T]):
        if w == "2" and i + 1 < len(word) and word[i + 1] == "5":
            steps.setdefault("25", i)
        if w == "1":
            steps.setdefault("1", i)
    return steps


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tdir = Path("data/traces") / CID
    meta = json.loads((tdir / "meta.json").read_text())
    q = next(x for x in meta["questions"] if x["qid"] == QID)
    code = Path(f"data/contexts/{CID}.txt").read_text()
    n_ctx = meta["n_ctx"]
    pos = {k: list(answer_positions(tok, code, q["question"], v, n_ctx))
           for k, v in LINES.items()}  # code-relative positions (sinks excluded)

    z = np.load(tdir / f"{QID}.npz")
    Q, qpos, SK = z["queries"], z["query_pos"], z["suffix_keys"]
    K = np.load(tdir / "context_keys.npy", mmap_mode="r")
    L, Hq, T, d = Q.shape
    G = Hq // K.shape[1]
    gen = tok(q["model_answer_full_attention"], add_special_tokens=False).input_ids
    steps = find_steps(tok, gen, T)

    n = n_ctx - SINKS
    b = int(B * n)
    res = {s: {k: [0.0, 0, 0.0] for k in LINES} for s in steps}  # share, top32, kmeans
    for l in range(L):
        for g in range(K.shape[1]):
            Kt = torch.tensor(np.asarray(K[l, g], dtype=np.float32))
            gen_ = torch.Generator().manual_seed(SEED + 1000 * l + g)
            cent, lab = kmeans(Kt[SINKS:], max(1, n // 16), 20, gen_)
            for s, i in steps.items():
                vis = int(qpos[i]) - n_ctx + 1
                for h in range(g * G, (g + 1) * G):
                    qv = torch.tensor(Q[l, h, i].astype(np.float32))
                    lc = Kt @ qv / math.sqrt(d)
                    ls = torch.tensor(SK[l, g, :vis].astype(np.float32)) @ qv / math.sqrt(d)
                    p = torch.softmax(torch.cat([lc, ls]), 0)[:n_ctx]
                    pc = p[SINKS:] / p[SINKS:].sum()
                    top = set(lc[SINKS:].topk(32).indices.tolist())
                    sel = set((qv @ cent.T)[lab].topk(b).indices.tolist())
                    for k, idx in pos.items():
                        res[s][k][0] += pc[idx].sum().item()
                        res[s][k][1] += sum(j in top for j in idx)
                        res[s][k][2] += sum(j in sel for j in idx) / len(idx)

    N = L * Hq
    rows = ["| Step | Share on niter line | Share on nredo line | Top-32 hits, niter | "
            "Top-32 hits, nredo | k-means kept, niter | k-means kept, nredo |",
            "|---|---|---|---|---|---|---|"]
    for s in steps:
        r = {k: [v / N for v in res[s][k]] for k in LINES}
        rows.append(f'| writing "{s}" | {r["niter"][0]:.3%} | {r["nredo"][0]:.3%} | '
                    f'{r["niter"][1]:.2f} | {r["nredo"][1]:.2f} | '
                    f'{r["niter"][2]:.0%} | {r["nredo"][2]:.0%} |')
    size = ", ".join(f"{k} {len(v)} tokens ({len(v) / n:.3%})" for k, v in pos.items())
    text = "\n".join([
        f"# Attention shift between answer lines (FAISS {QID})", "",
        f"niter = 25 is {LINES['niter']}, nredo = 1 is {LINES['nredo']}. "
        f"Steps (generated-token index): {steps}.", "",
        *rows, "",
        "One question only. Values are averaged over all layers and query heads at the "
        "step that writes each value. Shares are of attention to code tokens (sinks and "
        "question/answer tokens excluded); top-32 hits are out of the 32 highest-q·k code "
        f"tokens; k-means kept is at a 10% budget. Each line is ~0.1% of the code tokens "
        f"({size}).", ""])
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
