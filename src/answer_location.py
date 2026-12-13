"""Answer-location check: do the methods keep the code lines that contain the answer?

Each question has a hand-written answer_location (e.g. "Clustering.h:22-27;
Clustering.cpp:170-187, 504"). These lines are mapped to token positions in the
context, and for every decode query we measure, at budget B = 10%:

  coverage        share of the answer-line tokens the method selected
  (reference)     attention_on_answer: share of full attention's weight on those tokens
  (reference)     top32_in_answer: share of the true top-32 tokens that lie in those lines

Selections are exactly those scored in evaluate.py (same seeds, same batching,
via eval_group's on_select hook); recall is recomputed as a consistency check.
Values are averaged over queries, then over layers and KV heads, per question.

Output: results/answer_location.csv
Usage: python src/answer_location.py [context_id ...]   (default: all collected)
"""
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from collect import MODEL, SYSTEM
from evaluate import DEV, SINKS, TRACES, eval_group, group_inputs, load_context

ROOT = Path(__file__).resolve().parent.parent
BUDGET = 0.10
TRACKED = [("exact", 0), ("kmeans", 16), ("pca", 16), ("pca", 4), ("rp", 16), ("rp", 4), ("recency", 0), ("random", 0)]


def parse_location(loc):
    """'a.h:1-5, 9; b.cpp:3' -> [('a.h', 1, 5), ('a.h', 9, 9), ('b.cpp', 3, 3)]."""
    out, current = [], None
    for part in re.split(r"[;,]", loc):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            current, part = part.split(":", 1)
            current = current.strip()
        lo, _, hi = part.strip().partition("-")
        out.append((current, int(lo), int(hi or lo)))
    return out


def answer_char_ranges(code, loc):
    """Character ranges in the context text covered by the answer location's lines."""
    headers = [(m.start(), m.end(), m.group(1)) for m in re.finditer(r"^# File: (.+)$", code, flags=re.M)]
    ranges = []
    for name, lo, hi in parse_location(loc):
        hits = [i for i, (_, _, rel) in enumerate(headers) if rel == name or rel.endswith("/" + name)]
        assert len(hits) == 1, f"{name!r} matches {[headers[i][2] for i in hits]}"
        i = hits[0]
        start = headers[i][1] + 1                                  # first character after the header line
        end = headers[i + 1][0] if i + 1 < len(headers) else len(code)
        lines = code[start:end].split("\n")
        assert 1 <= lo <= len(lines), f"{name}:{lo} outside 1..{len(lines)}"
        if hi > len(lines):                                        # e.g. "noop.py:1-55" meaning the whole file
            print(f"  note: {name}:{lo}-{hi} capped at the file's last line ({len(lines)})")
            hi = len(lines)
        a = start + sum(len(x) + 1 for x in lines[:lo - 1])
        b = start + sum(len(x) + 1 for x in lines[:hi])
        ranges.append((a, b))
    return ranges


def answer_positions(tok, code, question, loc, n_ctx):
    """Candidate indices (context position - SINKS) of tokens overlapping the answer lines."""
    full = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"{code}\n\nQuestion: {question}"}],
        tokenize=False, add_generation_prompt=True)
    prefix = full[:full.index("\n\nQuestion: ")]
    enc = tok(prefix, add_special_tokens=False, return_offsets_mapping=True)
    assert len(enc.input_ids) == n_ctx, (len(enc.input_ids), n_ctx)
    off = full.index(code)
    spans = [(off + a, off + b) for a, b in answer_char_ranges(code, loc)]
    pos = [p for p, (s, e) in enumerate(enc.offset_mapping)
           if p >= SINKS and any(s < b and e > a for a, b in spans)]
    return [p - SINKS for p in pos]


def run_context(cid, tok):
    meta, keys, qs = load_context(cid)
    L, H_kv, n_ctx, d = keys.shape
    group = meta["num_q_heads"] // H_kv
    code = (ROOT / "data" / "contexts" / f"{cid}.txt").read_text()
    split = json.loads((ROOT / "data" / "contexts" / f"{cid}.json").read_text())["split"]
    n = n_ctx - SINKS
    A = torch.zeros(len(qs), n, dtype=torch.bool, device=DEV)
    for i, q in enumerate(meta["questions"]):
        assert q["qid"] == qs[i]["qid"]
        A[i, answer_positions(tok, code, q["question"], q["answer_location"], n_ctx)] = True
    n_ans = A.sum(1).float()
    b = max(1, int(BUDGET * n))

    acc = {}                                             # (method, param, field) -> [n_q] summed over groups
    def add(key, rows_value, row_qid):
        per_q = torch.zeros(len(qs), device=DEV).index_add_(0, row_qid, rows_value.float())
        per_q /= torch.bincount(row_qid, minlength=len(qs)).float()
        acc[key] = acc.get(key, 0) + per_q.cpu().numpy()

    t0 = time.time()
    for l in range(L):
        for g in range(H_kv):
            gen, K, Q, suf, qids = group_inputs(keys, qs, l, g, group)
            Ar = A[qids]                                 # answer mask per query row

            def on_select(method, param, order, info):
                if method == "exact":                    # references from full attention
                    add(("reference", 0, "attention_on_answer"), (info["p_cand"] * Ar).sum(1), qids)
                    add(("reference", 0, "top32_in_answer"), Ar.gather(1, info["topk"]).float().mean(1), qids)
                if (method, param) not in TRACKED:
                    return
                sel = torch.zeros_like(Ar).scatter_(1, order[:, :b], True)
                add((method, param, "coverage"), (sel & Ar).sum(1) / n_ans[qids], qids)
                add((method, param, "recall_check"), sel.gather(1, info["topk"]).float().mean(1), qids)

            for _ in eval_group(K, Q, suf, qids, len(qs), d, gen, on_select=on_select):
                pass
        print(f"[{cid}] layer {l + 1}/{L} done ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for i, q in enumerate(meta["questions"]):
        base = {"context": cid, "split": split, "qid": q["qid"], "qtype": q.get("type", ""),
                "answer_location": q["answer_location"], "answer_tokens": int(n_ans[i]), "context_tokens": n}
        for (m, p, field), v in sorted(acc.items(), key=lambda kv: str(kv[0])):
            rows.append({**base, "method": m, "param": p, "metric": field, "value": round(float(v[i]) / (L * H_kv), 5)})
    return rows


def main():
    ids = sys.argv[1:] or sorted(p.name for p in TRACES.iterdir() if (p / "meta.json").exists())
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = []
    for cid in ids:
        rows += run_context(cid, tok)
    out = ROOT / "results" / "answer_location.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
