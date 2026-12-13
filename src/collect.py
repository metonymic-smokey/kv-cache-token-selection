"""Run the model on each context + question and save attention keys and queries.

For each context, the shared prefix (system prompt + codebase) is prefilled once
in chunks and its post-RoPE keys are saved. Then for each question, the cache
is copied, the question is appended, and the model greedily generates an
answer while every decode-step query (post-RoPE, all layers and heads) is
captured. Exact top-k ground truth is computed later from these arrays.

Output layout (data/traces/<context_id>/):
  context_keys.npy   float16 [L, H_kv, N_ctx, d]
  <qid>.npz          queries [L, H_q, T, d], query_pos [T],
                     suffix_keys [L, H_kv, M, d] (question + generated tokens)
  meta.json          prompt token counts, generated answers, model config

Usage: python src/collect.py [context_id ...]   (default: all with a questions file)
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM,
                          AutoTokenizer, DynamicCache)
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA = Path(__file__).resolve().parent.parent / "data"
PREFILL_CHUNK = 2048
MAX_NEW_TOKENS = 64
SYSTEM = "You are a helpful assistant. Answer questions about the codebase below concisely."

# Filled by the attention hook while CAPTURE["on"] is set: layer -> list of [H_q, d]
CAPTURE = {"on": False, "q": {}}


def capturing_sdpa(module, query, key, value, attention_mask, **kwargs):
    if CAPTURE["on"]:
        # query: [1, H_q, q_len, d] after RoPE; keep the last position (the decode query)
        CAPTURE["q"].setdefault(module.layer_idx, []).append(
            query[0, :, -1, :].detach().to("cpu", torch.float16))
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("capture", capturing_sdpa)
AttentionMaskInterface.register("capture", sdpa_mask)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="capture").to(device()).eval()
    return tok, model


def prompt_ids(tok, code: str, question: str):
    """Split the chat prompt into a shared prefix (codebase) and per-question suffix."""
    full = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"{code}\n\nQuestion: {question}"}],
        tokenize=False, add_generation_prompt=True)
    cut = full.index("\n\nQuestion: ")
    prefix = tok(full[:cut], add_special_tokens=False).input_ids
    suffix = tok(full[cut:], add_special_tokens=False).input_ids
    return prefix, suffix


def keys_of(cache, start=0):
    """Stack post-RoPE keys from every layer: [L, H_kv, N, d] float16."""
    return np.stack([layer.keys[0, :, start:].to(torch.float16).cpu().numpy() for layer in cache.layers])


@torch.no_grad()
def forward(model, ids, cache, pos):
    t = torch.tensor([ids], device=model.device)
    out = model(input_ids=t, past_key_values=cache, use_cache=True,
                cache_position=torch.arange(pos, pos + len(ids), device=model.device))
    return out.logits[0, -1]


def run_context(cid, tok, model):
    code = (DATA / "contexts" / f"{cid}.txt").read_text()
    questions = [q for q in json.loads((DATA / "questions" / f"{cid}.json").read_text())
                 if q["question"].strip()]  # skip unfilled template entries
    out = DATA / "traces" / cid
    out.mkdir(parents=True, exist_ok=True)

    prefix, _ = prompt_ids(tok, code, questions[0]["question"])
    n_ctx = len(prefix)
    t0 = time.time()
    cache = DynamicCache(config=model.config)
    for s in range(0, n_ctx, PREFILL_CHUNK):
        forward(model, prefix[s:s + PREFILL_CHUNK], cache, s)
    prefill_s = time.time() - t0
    np.save(out / "context_keys.npy", keys_of(cache))
    print(f"[{cid}] prefill {n_ctx} tokens in {prefill_s:.1f}s")

    meta = {"context_id": cid, "model": MODEL, "n_ctx": n_ctx, "prefill_seconds": prefill_s,
            "num_layers": model.config.num_hidden_layers,
            "num_q_heads": model.config.num_attention_heads,
            "num_kv_heads": model.config.num_key_value_heads, "questions": []}

    for q in questions:
        _, suffix = prompt_ids(tok, code, q["question"])
        qcache = copy.deepcopy(cache)
        CAPTURE["q"].clear()
        CAPTURE["on"] = True
        pos, gen, query_pos = n_ctx, [], []
        logits = forward(model, suffix, qcache, pos)
        pos += len(suffix)
        query_pos.append(pos - 1)
        for _ in range(MAX_NEW_TOKENS):
            nxt = int(logits.argmax())
            if nxt == tok.eos_token_id or nxt == tok.convert_tokens_to_ids("<|im_end|>"):
                break
            gen.append(nxt)
            logits = forward(model, [nxt], qcache, pos)
            query_pos.append(pos)
            pos += 1
        CAPTURE["on"] = False

        L = model.config.num_hidden_layers
        queries = np.stack([torch.stack(CAPTURE["q"][l], dim=1).numpy() for l in range(L)])  # [L, H_q, T, d]
        np.savez(out / f"{q['qid']}.npz", queries=queries, query_pos=np.array(query_pos),
                 suffix_keys=keys_of(qcache, start=n_ctx))
        answer = tok.decode(gen, skip_special_tokens=True)
        meta["questions"].append({**q, "model_answer_full_attention": answer,
                                  "n_suffix": len(suffix), "n_generated": len(gen)})
        print(f"[{cid}] {q['qid']}: {len(query_pos)} queries | {answer[:80]!r}")
        del qcache

    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def main():
    ids = sys.argv[1:] or sorted(p.stem for p in (DATA / "questions").glob("*.json"))
    tok, model = load()
    for cid in ids:
        run_context(cid, tok, model)


if __name__ == "__main__":
    main()
