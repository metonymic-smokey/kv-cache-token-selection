"""End-to-end answer quality with token selection running inside the model.

The model reads the codebase with full attention (prefill is unchanged). The
selection index is then built from the cached context keys of every layer and
KV head. From then on, every attention call (the question, each generated
token, and the teacher-forced reference answer) may only see: the first SINKS
context tokens, the B context tokens the method selects for that query head
and position, and the question/answer tokens so far. Unselected tokens are
masked out, so this measures answer quality, not speed.

Per (question, method) we record:
  answer      greedy answer (MAX_NEW_TOKENS)
  nll         mean negative log-likelihood of the reference answer (teacher-forced)
  f1_ref      word-overlap F1 between the answer and the reference answer
  f1_full     word-overlap F1 between the answer and the full-attention answer
  same_full   whether the answer is identical to the full-attention answer

Output: results/end_to_end.csv
Usage: python src/end_to_end.py [--resume] [context_id ...]   (default: test + out-of-domain contexts)
"""
import copy
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM,
                          AutoTokenizer, DynamicCache)
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

from collect import MODEL, PREFILL_CHUNK, prompt_ids
from evaluate import KMEANS_ITERS, SINKS, kmeans

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BUDGET = 0.10
MAX_NEW_TOKENS = 48
METHODS = [("full", 0), ("exact", 0), ("kmeans", 16), ("pca", 16), ("pca", 4), ("rp", 16), ("rp", 4), ("recency", 0)]
DEFAULT_CONTEXTS = ["lmcache_eviction", "lmcache_l1_manager", "lmcache_memory", "lmcache_l2_storage",
                    "faiss_clustering", "faiss_ivf"]

# Read by the attention hook. index[layer][kv_head] holds what the method needs to score keys.
STATE = {"active": False, "method": None, "n_ctx": 0, "budget": 0, "index": {}}


def select_scores(method, idx, q):
    """Approximate scores of the candidate context tokens for queries q: [rows, d] -> [rows, n]."""
    if method == "exact":
        return q @ idx["K"].T
    if method == "recency":
        return idx["pos"].expand(q.shape[0], -1)
    if method in ("pca", "rp"):
        return (q @ idx["P"]) @ idx["KP"].T
    if method == "kmeans":
        return (q @ idx["cent"].T)[:, idx["labels"]]
    raise ValueError(method)


def sparse_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    if not STATE["active"] or STATE["method"] == "full":
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    _, hq, qlen, d = query.shape
    hkv, nt = key.shape[1], key.shape[2]
    grp, n_ctx = hq // hkv, STATE["n_ctx"]
    allowed = torch.zeros(hq, qlen, nt, dtype=torch.bool, device=query.device)
    allowed[:, :, :SINKS] = True
    for g in range(hkv):
        qg = query[0, g * grp:(g + 1) * grp].float().reshape(-1, d)
        scores = select_scores(STATE["method"], STATE["index"][module.layer_idx][g], qg)
        top = scores.topk(STATE["budget"], dim=1).indices
        sel = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, top, True)
        allowed[g * grp:(g + 1) * grp, :, SINKS:n_ctx] = sel.view(grp, qlen, -1)
    qpos = nt - qlen + torch.arange(qlen, device=query.device)
    kpos = torch.arange(n_ctx, nt, device=query.device)
    allowed[:, :, n_ctx:] = (kpos.unsqueeze(0) <= qpos.unsqueeze(1)).unsqueeze(0)
    k = key.repeat_interleave(grp, dim=1)
    v = value.repeat_interleave(grp, dim=1)
    out = F.scaled_dot_product_attention(query, k, v, attn_mask=allowed.unsqueeze(0), scale=scaling)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("sparse", sparse_attention)
AttentionMaskInterface.register("sparse", sdpa_mask)


def build_index(cache, method, param, n_ctx, seed=0):
    index = {}
    for l, layer in enumerate(cache.layers):
        index[l] = {}
        for g in range(layer.keys.shape[1]):
            K = layer.keys[0, g, SINKS:n_ctx].float()
            n, d = K.shape
            gen = torch.Generator().manual_seed(seed + 1000 * l + g)
            if method == "exact":
                idx = {"K": K}
            elif method == "recency":
                idx = {"pos": torch.arange(n, device=K.device, dtype=K.dtype).unsqueeze(0)}
            elif method == "pca":
                mu = K.mean(0, keepdim=True)
                _, _, vh = torch.linalg.svd((K - mu).cpu(), full_matrices=False)
                P = vh[:param].T.to(K.device)
                idx = {"P": P, "KP": (K - mu) @ P}
            elif method == "rp":
                P = (torch.randn(d, param, generator=gen) / math.sqrt(param)).to(K.device)
                idx = {"P": P, "KP": K @ P}
            elif method == "kmeans":
                cent, labels = kmeans(K, max(1, n // param), KMEANS_ITERS, gen)
                idx = {"cent": cent, "labels": labels}
            else:
                idx = {}
            index[l][g] = idx
    return index


@torch.no_grad()
def forward(model, ids, cache, pos):
    t = torch.tensor([ids], device=model.device)
    return model(input_ids=t, past_key_values=cache, use_cache=True,
                 cache_position=torch.arange(pos, pos + len(ids), device=model.device)).logits[0]


def words(s):
    return re.sub(r"[^a-z0-9_\. ]", " ", s.lower().replace("`", " ")).split()


def f1(a, b):
    wa, wb = words(a), words(b)
    common = sum((Counter(wa) & Counter(wb)).values())
    if not wa or not wb or common == 0:
        return 0.0
    p, r = common / len(wa), common / len(wb)
    return 2 * p * r / (p + r)


def run_question(model, tok, cache, n_ctx, suffix, ref_ids, stop_ids):
    """Greedy answer and reference NLL, starting from a copy of the context cache."""
    # Reference NLL: question + reference answer in one teacher-forced pass.
    c1 = copy.deepcopy(cache)
    logits = forward(model, suffix + ref_ids, c1, n_ctx)
    pred = logits[len(suffix) - 1:len(suffix) - 1 + len(ref_ids)].float()
    nll = F.cross_entropy(pred, torch.tensor(ref_ids, device=pred.device)).item()
    del c1
    # Greedy generation.
    c2 = copy.deepcopy(cache)
    logits = forward(model, suffix, c2, n_ctx)[-1]
    pos, gen = n_ctx + len(suffix), []
    for _ in range(MAX_NEW_TOKENS):
        nxt = int(logits.argmax())
        if nxt in stop_ids:
            break
        gen.append(nxt)
        logits = forward(model, [nxt], c2, pos)[-1]
        pos += 1
    del c2
    return tok.decode(gen, skip_special_tokens=True), nll


def main():
    resume = "--resume" in sys.argv   # keep rows already in results/end_to_end.csv
    ids = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT_CONTEXTS
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 attn_implementation="sparse").to(dev).eval()
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    out = ROOT / "results" / "end_to_end.csv"
    fields = ["context", "split", "qid", "qtype", "method", "param", "nll", "f1_ref", "f1_full", "same_full", "answer"]
    done = set()
    if out.exists() and not resume:
        out.unlink()
    if out.exists():
        done = {(r["context"], r["qid"], r["method"], r["param"]) for r in csv.DictReader(out.open())}
    f = out.open("a", newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    if not done:
        w.writeheader()

    for cid in ids:
        code = (DATA / "contexts" / f"{cid}.txt").read_text()
        split = json.loads((DATA / "contexts" / f"{cid}.json").read_text())["split"]
        questions = [q for q in json.loads((DATA / "questions" / f"{cid}.json").read_text()) if q["question"].strip()]
        prefix, _ = prompt_ids(tok, code, questions[0]["question"])
        n_ctx = len(prefix)
        STATE["active"] = False
        cache = DynamicCache(config=model.config)
        for s in range(0, n_ctx, PREFILL_CHUNK):
            forward(model, prefix[s:s + PREFILL_CHUNK], cache, s)
        STATE.update(n_ctx=n_ctx, budget=max(1, int(BUDGET * (n_ctx - SINKS))))
        full_answers = {}
        for method, param in METHODS:
            t0 = time.time()
            STATE["method"] = method
            STATE["index"] = build_index(cache, method, param, n_ctx)
            STATE["active"] = True
            for q in questions:
                _, suffix = prompt_ids(tok, code, q["question"])
                ref_ids = tok(q["answer"], add_special_tokens=False).input_ids
                key = (cid, q["qid"], method, str(param))
                answer, nll = run_question(model, tok, cache, n_ctx, suffix, ref_ids, stop_ids)
                if method == "full":
                    full_answers[q["qid"]] = answer
                full = full_answers[q["qid"]]
                if key in done:
                    continue
                w.writerow({"context": cid, "split": split, "qid": q["qid"], "qtype": q.get("type", ""),
                            "method": method, "param": param, "nll": round(nll, 4),
                            "f1_ref": round(f1(answer, q["answer"]), 4), "f1_full": round(f1(answer, full), 4),
                            "same_full": int(answer.strip() == full.strip()), "answer": answer})
                f.flush()
            STATE["active"] = False
            print(f"[{cid}] {method}({param}) done in {time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
