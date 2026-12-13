# Results

Recall@32 against exact top-k. Each question's recall is averaged over all layers, heads and decode steps; tables show the mean over questions. Budget B = 10% of context tokens unless noted.


## Dev (vLLM + SGLang): 20 questions

| Method | Recall@32 | Cost (share of cache read) |
|---|---|---|
| Full attention (unmodified model) | 1.000 (by definition) | 1.000 |
| Exact top-10% (oracle selection) | 1.000 ± 0.000 | 1.000 |
| Recency | 0.396 ± 0.018 | 0.100 |
| Random | 0.100 ± 0.000 | 0.100 |
| Random proj. (ML baseline, r=4) | 0.220 ± 0.002 | 0.162 |
| Random proj. (ML baseline, r=8) | 0.289 ± 0.004 | 0.225 |
| Random proj. (ML baseline, r=16) | 0.410 ± 0.007 | 0.350 |
| PCA (r=4) | 0.497 ± 0.009 | 0.162 |
| PCA (r=8) | 0.700 ± 0.008 | 0.225 |
| PCA (r=16) | 0.880 ± 0.004 | 0.350 |
| k-means (cluster=16) | 0.926 ± 0.005 | 0.162 |
| k-means (cluster=32) | 0.885 ± 0.007 | 0.131 |
| k-means (cluster=64) | 0.829 ± 0.010 | 0.116 |

**Matched cost** (all three read 0.162 of the cache). Paired Wilcoxon signed-rank tests over questions, Holm-corrected; 95% bootstrap CI of the mean difference.

| Comparison | Mean diff | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) − PCA (r=4) | +0.429 | [+0.411, +0.447] | 1.1e-05 |
| k-means (cluster=16) − Random proj. (ML baseline, r=4) | +0.706 | [+0.694, +0.718] | 1.1e-05 |
| PCA (r=4) − Random proj. (ML baseline, r=4) | +0.277 | [+0.260, +0.295] | 1.1e-05 |
| PCA (r=8) − Random proj. (ML baseline, r=8) (same dims) | +0.411 | [+0.399, +0.424] | 1.1e-05 |
| PCA (r=16) − Random proj. (ML baseline, r=16) (same dims) | +0.470 | [+0.460, +0.479] | 1.1e-05 |
| k-means (cluster=16) − Recency | +0.530 | [+0.494, +0.562] | 1.1e-05 |

**By budget** (recall@32, with cost in brackets; budget = share of code tokens kept)

| Method | B = 2% | B = 5% | B = 10% | B = 20% |
|---|---|---|---|---|
| k-means (cluster=16) | 0.674 (0.08) | 0.839 (0.11) | 0.926 (0.16) | 0.976 (0.26) |
| k-means (cluster=32) | 0.588 (0.05) | 0.773 (0.08) | 0.885 (0.13) | 0.957 (0.23) |
| k-means (cluster=64) | 0.493 (0.04) | 0.694 (0.07) | 0.829 (0.12) | 0.928 (0.22) |
| PCA (r=4) | 0.189 (0.08) | 0.337 (0.11) | 0.497 (0.16) | 0.690 (0.26) |
| PCA (r=16) | 0.568 (0.27) | 0.762 (0.30) | 0.880 (0.35) | 0.956 (0.45) |
| Random proj. (ML baseline, r=4) | 0.056 (0.08) | 0.124 (0.11) | 0.220 (0.16) | 0.377 (0.26) |
| Random proj. (ML baseline, r=16) | 0.144 (0.27) | 0.269 (0.30) | 0.410 (0.35) | 0.593 (0.45) |
| Recency | 0.225 (0.02) | 0.319 (0.05) | 0.396 (0.10) | 0.480 (0.20) |
| Random | 0.020 (0.02) | 0.050 (0.05) | 0.100 (0.10) | 0.200 (0.20) |

**By question type** (recall@32 at the budget above)

| Method | cross_reference | local | long_range | scattered |
|---|---|---|---|---|
| k-means (cluster=16) | 0.923 | 0.938 | 0.921 | 0.926 |
| PCA (r=16) | 0.878 | 0.898 | 0.871 | 0.882 |
| Random proj. (ML baseline, r=16) | 0.399 | 0.423 | 0.409 | 0.412 |
| Recency | 0.373 | 0.525 | 0.337 | 0.409 |

## Test (LMCache): 20 questions

| Method | Recall@32 | Cost (share of cache read) |
|---|---|---|
| Full attention (unmodified model) | 1.000 (by definition) | 1.000 |
| Exact top-10% (oracle selection) | 1.000 ± 0.000 | 1.000 |
| Recency | 0.396 ± 0.019 | 0.100 |
| Random | 0.100 ± 0.000 | 0.100 |
| Random proj. (ML baseline, r=4) | 0.222 ± 0.002 | 0.162 |
| Random proj. (ML baseline, r=8) | 0.286 ± 0.008 | 0.225 |
| Random proj. (ML baseline, r=16) | 0.390 ± 0.005 | 0.350 |
| PCA (r=4) | 0.500 ± 0.010 | 0.162 |
| PCA (r=8) | 0.709 ± 0.007 | 0.225 |
| PCA (r=16) | 0.889 ± 0.003 | 0.350 |
| k-means (cluster=16) | 0.933 ± 0.002 | 0.162 |
| k-means (cluster=32) | 0.893 ± 0.003 | 0.131 |
| k-means (cluster=64) | 0.843 ± 0.004 | 0.116 |

**Matched cost** (all three read 0.162 of the cache). Paired Wilcoxon signed-rank tests over questions, Holm-corrected; 95% bootstrap CI of the mean difference.

| Comparison | Mean diff | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) − PCA (r=4) | +0.433 | [+0.412, +0.452] | 1.1e-05 |
| k-means (cluster=16) − Random proj. (ML baseline, r=4) | +0.711 | [+0.705, +0.716] | 1.1e-05 |
| PCA (r=4) − Random proj. (ML baseline, r=4) | +0.278 | [+0.260, +0.298] | 1.1e-05 |
| PCA (r=8) − Random proj. (ML baseline, r=8) (same dims) | +0.422 | [+0.406, +0.439] | 1.1e-05 |
| PCA (r=16) − Random proj. (ML baseline, r=16) (same dims) | +0.498 | [+0.490, +0.507] | 1.1e-05 |
| k-means (cluster=16) − Recency | +0.537 | [+0.499, +0.572] | 1.1e-05 |

**By budget** (recall@32, with cost in brackets; budget = share of code tokens kept)

| Method | B = 2% | B = 5% | B = 10% | B = 20% |
|---|---|---|---|---|
| k-means (cluster=16) | 0.685 (0.08) | 0.848 (0.11) | 0.933 (0.16) | 0.979 (0.26) |
| k-means (cluster=32) | 0.600 (0.05) | 0.784 (0.08) | 0.893 (0.13) | 0.962 (0.23) |
| k-means (cluster=64) | 0.512 (0.04) | 0.711 (0.07) | 0.843 (0.12) | 0.938 (0.22) |
| PCA (r=4) | 0.180 (0.08) | 0.332 (0.11) | 0.500 (0.16) | 0.701 (0.26) |
| PCA (r=16) | 0.589 (0.27) | 0.778 (0.30) | 0.889 (0.35) | 0.960 (0.45) |
| Random proj. (ML baseline, r=4) | 0.054 (0.08) | 0.123 (0.11) | 0.222 (0.16) | 0.384 (0.26) |
| Random proj. (ML baseline, r=16) | 0.134 (0.27) | 0.253 (0.30) | 0.390 (0.35) | 0.576 (0.45) |
| Recency | 0.244 (0.02) | 0.332 (0.05) | 0.396 (0.10) | 0.495 (0.20) |
| Random | 0.020 (0.02) | 0.050 (0.05) | 0.100 (0.10) | 0.200 (0.20) |

**By question type** (recall@32 at the budget above)

| Method | cross_reference | local | long_range | scattered |
|---|---|---|---|---|
| k-means (cluster=16) | 0.932 | 0.943 | 0.928 | 0.931 |
| PCA (r=16) | 0.888 | 0.908 | 0.881 | 0.886 |
| Random proj. (ML baseline, r=16) | 0.389 | 0.400 | 0.386 | 0.390 |
| Recency | 0.379 | 0.523 | 0.366 | 0.343 |

## Out-of-domain test (FAISS): 10 questions

| Method | Recall@32 | Cost (share of cache read) |
|---|---|---|
| Full attention (unmodified model) | 1.000 (by definition) | 1.000 |
| Exact top-10% (oracle selection) | 1.000 ± 0.000 | 1.000 |
| Recency | 0.363 ± 0.029 | 0.100 |
| Random | 0.100 ± 0.000 | 0.100 |
| Random proj. (ML baseline, r=4) | 0.207 ± 0.002 | 0.162 |
| Random proj. (ML baseline, r=8) | 0.279 ± 0.003 | 0.225 |
| Random proj. (ML baseline, r=16) | 0.387 ± 0.008 | 0.350 |
| PCA (r=4) | 0.504 ± 0.014 | 0.162 |
| PCA (r=8) | 0.708 ± 0.008 | 0.225 |
| PCA (r=16) | 0.883 ± 0.004 | 0.350 |
| k-means (cluster=16) | 0.933 ± 0.006 | 0.162 |
| k-means (cluster=32) | 0.889 ± 0.008 | 0.131 |
| k-means (cluster=64) | 0.834 ± 0.011 | 0.116 |

**Matched cost** (all three read 0.162 of the cache). Paired Wilcoxon signed-rank tests over questions, Holm-corrected; 95% bootstrap CI of the mean difference.

| Comparison | Mean diff | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) − PCA (r=4) | +0.429 | [+0.397, +0.455] | 0.012 |
| k-means (cluster=16) − Random proj. (ML baseline, r=4) | +0.726 | [+0.716, +0.735] | 0.012 |
| PCA (r=4) − Random proj. (ML baseline, r=4) | +0.297 | [+0.277, +0.324] | 0.012 |
| PCA (r=8) − Random proj. (ML baseline, r=8) (same dims) | +0.430 | [+0.422, +0.441] | 0.012 |
| PCA (r=16) − Random proj. (ML baseline, r=16) (same dims) | +0.496 | [+0.482, +0.511] | 0.012 |
| k-means (cluster=16) − Recency | +0.569 | [+0.513, +0.611] | 0.012 |

**By budget** (recall@32, with cost in brackets; budget = share of code tokens kept)

| Method | B = 2% | B = 5% | B = 10% | B = 20% |
|---|---|---|---|---|
| k-means (cluster=16) | 0.689 (0.08) | 0.851 (0.11) | 0.933 (0.16) | 0.978 (0.26) |
| k-means (cluster=32) | 0.591 (0.05) | 0.778 (0.08) | 0.889 (0.13) | 0.960 (0.23) |
| k-means (cluster=64) | 0.501 (0.04) | 0.701 (0.07) | 0.834 (0.12) | 0.931 (0.22) |
| PCA (r=4) | 0.189 (0.08) | 0.337 (0.11) | 0.504 (0.16) | 0.698 (0.26) |
| PCA (r=16) | 0.576 (0.27) | 0.766 (0.30) | 0.883 (0.35) | 0.958 (0.45) |
| Random proj. (ML baseline, r=4) | 0.050 (0.08) | 0.114 (0.11) | 0.207 (0.16) | 0.365 (0.26) |
| Random proj. (ML baseline, r=16) | 0.126 (0.27) | 0.245 (0.30) | 0.387 (0.35) | 0.575 (0.45) |
| Recency | 0.203 (0.02) | 0.285 (0.05) | 0.363 (0.10) | 0.472 (0.20) |
| Random | 0.020 (0.02) | 0.050 (0.05) | 0.100 (0.10) | 0.200 (0.20) |

**By question type** (recall@32 at the budget above)

| Method | cross_reference | local | long_range | scattered |
|---|---|---|---|---|
| k-means (cluster=16) | 0.923 | 0.944 | 0.934 | 0.928 |
| PCA (r=16) | 0.879 | 0.894 | 0.883 | 0.876 |
| Random proj. (ML baseline, r=16) | 0.381 | 0.385 | 0.394 | 0.379 |
| Recency | 0.319 | 0.528 | 0.322 | 0.326 |

## Index build time (Apple M4, PyTorch MPS)

Time to fit the index on every layer and KV head, divided by the model's prefill time for the same context.

| Context | Tokens | Prefill (s) | PCA fit / prefill | k-means (20 iters) fit / prefill |
|---|---|---|---|---|
| faiss_clustering | 8629 | 4.38 | 0.15 | 1.33 |
| faiss_ivf | 20750 | 16.05 | 0.08 | 0.99 |
| lmcache_eviction | 9653 | 4.8 | 0.06 | 0.75 |
| lmcache_l1_manager | 20658 | 15.93 | 0.04 | 0.97 |
| lmcache_l2_storage | 12205 | 5.98 | 0.11 | 1.18 |
| lmcache_memory | 11325 | 6.5 | 0.07 | 0.91 |
| sglang_prefix_alloc | 17355 | 11.33 | 0.07 | 0.99 |
| sglang_radix_cache | 7697 | 3.16 | 0.09 | 0.85 |
| vllm_block_pool | 19896 | 13.28 | 0.07 | 1.12 |
| vllm_kv_cache_manager | 9200 | 5.04 | 0.11 | 1.27 |
| **Mean** | | | **0.09** | **1.04** |

## k-means iterations: build time vs recall (cluster size 16, B = 10%)

| Split | 1 iter | 2 iters | 5 iters | 10 iters | 20 iters |
|---|---|---|---|---|---|
| Dev (vLLM + SGLang) | 0.896 @ 0.10× | 0.912 @ 0.15× | 0.922 @ 0.30× | 0.925 @ 0.54× | 0.925 @ 1.03× |
| Test (LMCache) | 0.905 @ 0.09× | 0.921 @ 0.13× | 0.930 @ 0.27× | 0.933 @ 0.48× | 0.933 @ 0.92× |
| Out-of-domain test (FAISS) | 0.899 @ 0.08× | 0.917 @ 0.12× | 0.927 @ 0.24× | 0.930 @ 0.43× | 0.931 @ 0.83× |

Each cell: recall@32 @ fit time as a multiple of prefill time.

## Cache reads per generated token (computed from model shapes, not measured)

Qwen2.5-0.5B stores 12 KB of keys + values per cached token (24 layers × 2 KV heads × 64 dims × K and V × 2 bytes, bf16). Budget B = 10%. Hit rate = recall@32 (share of the model's true top-32 tokens that were selected). Attention kept = share of the attention weight on the tokens the model saw. Index memory = extra storage on top of the cache. Hit rate and attention kept are measured; MB columns are arithmetic from the model's shapes, assuming bf16 centroids and projected keys and int16 cluster labels (the experiment code itself keeps these in fp32/int64). Excluded, because every method reads them: the 4 sink tokens and the question/answer tokens. Not counted: compute for scoring and top-k, and any speedup, which was not measured.


### Dev (vLLM + SGLang): 4 contexts, mean 13,537 tokens

| Method | Hit rate (recall@32) | Attention kept | MB read / token | vs full | Index memory (MB) | Index vs cache |
|---|---|---|---|---|---|---|
| Full attention (unmodified model) | 1.000 | 1.000 | 166.3 | 100.0% | 0.0 | 0.0% |
| Exact top-10% (oracle selection) | 1.000 | 0.970 | 91.5 | 55.0% | 0.0 | 0.0% |
| k-means (cluster=16) | 0.926 | 0.935 | 23.1 | 13.9% | 6.5 | 3.9% |
| k-means (cluster=32) | 0.885 | 0.926 | 20.5 | 12.3% | 3.9 | 2.3% |
| PCA (r=16) | 0.880 | 0.932 | 37.4 | 22.5% | 20.8 | 12.5% |
| PCA (r=4) | 0.497 | 0.867 | 21.8 | 13.1% | 5.2 | 3.1% |
| Random proj. (ML baseline, r=16) | 0.410 | 0.844 | 37.4 | 22.5% | 20.8 | 12.5% |
| Random proj. (ML baseline, r=4) | 0.220 | 0.801 | 21.8 | 13.1% | 5.2 | 3.1% |
| Recency | 0.396 | 0.823 | 16.6 | 10.0% | 0.0 | 0.0% |

### Test (LMCache): 4 contexts, mean 13,460 tokens

| Method | Hit rate (recall@32) | Attention kept | MB read / token | vs full | Index memory (MB) | Index vs cache |
|---|---|---|---|---|---|---|
| Full attention (unmodified model) | 1.000 | 1.000 | 165.4 | 100.0% | 0.0 | 0.0% |
| Exact top-10% (oracle selection) | 1.000 | 0.971 | 91.0 | 55.0% | 0.0 | 0.0% |
| k-means (cluster=16) | 0.933 | 0.936 | 23.0 | 13.9% | 6.5 | 3.9% |
| k-means (cluster=32) | 0.893 | 0.926 | 20.4 | 12.3% | 3.9 | 2.3% |
| PCA (r=16) | 0.889 | 0.933 | 37.2 | 22.5% | 20.7 | 12.5% |
| PCA (r=4) | 0.500 | 0.864 | 21.7 | 13.1% | 5.2 | 3.1% |
| Random proj. (ML baseline, r=16) | 0.390 | 0.831 | 37.2 | 22.5% | 20.7 | 12.5% |
| Random proj. (ML baseline, r=4) | 0.222 | 0.792 | 21.7 | 13.1% | 5.2 | 3.1% |
| Recency | 0.396 | 0.811 | 16.5 | 10.0% | 0.0 | 0.0% |

### Out-of-domain test (FAISS): 2 contexts, mean 14,690 tokens

| Method | Hit rate (recall@32) | Attention kept | MB read / token | vs full | Index memory (MB) | Index vs cache |
|---|---|---|---|---|---|---|
| Full attention (unmodified model) | 1.000 | 1.000 | 180.5 | 100.0% | 0.0 | 0.0% |
| Exact top-10% (oracle selection) | 1.000 | 0.973 | 99.3 | 55.0% | 0.0 | 0.0% |
| k-means (cluster=16) | 0.933 | 0.941 | 25.1 | 13.9% | 7.1 | 3.9% |
| k-means (cluster=32) | 0.889 | 0.931 | 22.3 | 12.3% | 4.2 | 2.3% |
| PCA (r=16) | 0.883 | 0.937 | 40.6 | 22.5% | 22.6 | 12.5% |
| PCA (r=4) | 0.504 | 0.871 | 23.7 | 13.1% | 5.6 | 3.1% |
| Random proj. (ML baseline, r=16) | 0.387 | 0.843 | 40.6 | 22.5% | 22.6 | 12.5% |
| Random proj. (ML baseline, r=4) | 0.207 | 0.805 | 23.7 | 13.1% | 5.6 | 3.1% |
| Recency | 0.363 | 0.819 | 18.1 | 10.0% | 0.0 | 0.0% |

## Multiplications per query vector (computed from shapes, not measured)

One query head in one layer, mean context of 13,737 tokens across all splits, head dim 64, budget B = 10% (1,374 tokens). Scoring = q·k products, including choosing the tokens; values = the attention-weighted sum over the selected tokens' values. Not counted: softmax, top-k, projecting the query (r × 64, negligible), and building the index (see build time above). Sparse attention in this project is simulated by masking, so no wall-clock speedup was measured.

| Method | Recall@32 (test) | Scoring (×1000) | Values (×1000) | Total (×1000) | vs full |
|---|---|---|---|---|---|
| Full attention (unmodified model) | 1.000 | 879 | 879 | 1,758 | 100.0% |
| Exact top-10% (oracle selection) | 1.000 | 879 | 88 | 967 | 55.0% |
| k-means (cluster=16) | 0.933 | 143 | 88 | 231 | 13.1% |
| PCA (r=16) | 0.889 | 308 | 88 | 396 | 22.5% |
| PCA (r=4) | 0.500 | 143 | 88 | 231 | 13.1% |
| Random proj. (ML baseline, r=16) | 0.390 | 308 | 88 | 396 | 22.5% |
| Random proj. (ML baseline, r=4) | 0.222 | 143 | 88 | 231 | 13.1% |
| Recency | 0.396 | 88 | 88 | 176 | 10.0% |
| Random | 0.100 | 88 | 88 | 176 | 10.0% |

## Answer-location check (B = 10%)

Each question's hand-labelled answer lines (`answer_location`) mapped to context tokens. **Coverage** = share of those tokens the method selected, averaged over every query while the model answers. Random selection keeps about 10% by chance. Mean ± standard error over questions.


### Dev (vLLM + SGLang): 20 questions

Answer lines are 0.8% of the context (median). Under full attention, they receive 1.5% of the attention weight, and hold 4.4% of the true top-32 tokens.

| Method | Answer-line coverage |
|---|---|
| Exact top-10% (oracle selection) | 0.209 ± 0.033 |
| k-means (cluster=16) | 0.228 ± 0.038 |
| PCA (r=16) | 0.195 ± 0.025 |
| PCA (r=4) | 0.168 ± 0.024 |
| Random proj. (ML baseline, r=16) | 0.134 ± 0.012 |
| Random proj. (ML baseline, r=4) | 0.116 ± 0.006 |
| Recency | 0.233 ± 0.091 |
| Random | 0.100 ± 0.000 |

Paired Wilcoxon on coverage over questions, Holm-corrected:

| Comparison | Mean diff | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) vs PCA (r=4) | +0.060 | [+0.016, +0.112] | 0.041 |
| k-means (cluster=16) vs Random proj. (ML baseline, r=4) | +0.112 | [+0.053, +0.183] | 0.0048 |
| k-means (cluster=16) vs Recency | -0.005 | [-0.145, +0.116] | 0.55 |
| k-means (cluster=16) vs Random | +0.128 | [+0.062, +0.209] | 0.0024 |
| k-means (cluster=16) vs Exact top-10% (oracle) | +0.018 | [+0.007, +0.031] | 0.041 |

### Test (LMCache): 20 questions

Answer lines are 1.6% of the context (median). Under full attention, they receive 2.4% of the attention weight, and hold 7.8% of the true top-32 tokens.

| Method | Answer-line coverage |
|---|---|
| Exact top-10% (oracle selection) | 0.215 ± 0.037 |
| k-means (cluster=16) | 0.235 ± 0.043 |
| PCA (r=16) | 0.203 ± 0.031 |
| PCA (r=4) | 0.186 ± 0.024 |
| Random proj. (ML baseline, r=16) | 0.130 ± 0.011 |
| Random proj. (ML baseline, r=4) | 0.116 ± 0.006 |
| Recency | 0.240 ± 0.093 |
| Random | 0.100 ± 0.000 |

Paired Wilcoxon on coverage over questions, Holm-corrected:

| Comparison | Mean diff | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) vs PCA (r=4) | +0.049 | [+0.013, +0.101] | 0.019 |
| k-means (cluster=16) vs Random proj. (ML baseline, r=4) | +0.118 | [+0.056, +0.199] | 0.001 |
| k-means (cluster=16) vs Recency | -0.005 | [-0.135, +0.108] | 0.47 |
| k-means (cluster=16) vs Random | +0.135 | [+0.063, +0.226] | 0.001 |
| k-means (cluster=16) vs Exact top-10% (oracle) | +0.020 | [+0.008, +0.034] | 0.015 |

### Out-of-domain test (FAISS): 10 questions

Answer lines are 0.6% of the context (median). Under full attention, they receive 1.5% of the attention weight, and hold 4.7% of the true top-32 tokens.

| Method | Answer-line coverage |
|---|---|
| Exact top-10% (oracle selection) | 0.208 ± 0.046 |
| k-means (cluster=16) | 0.226 ± 0.057 |
| PCA (r=16) | 0.189 ± 0.035 |
| PCA (r=4) | 0.177 ± 0.035 |
| Random proj. (ML baseline, r=16) | 0.136 ± 0.012 |
| Random proj. (ML baseline, r=4) | 0.122 ± 0.009 |
| Recency | 0.200 ± 0.133 |
| Random | 0.100 ± 0.000 |

Paired Wilcoxon on coverage over questions, Holm-corrected:

| Comparison | Mean diff | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) vs PCA (r=4) | +0.049 | [-0.004, +0.112] | 0.7 |
| k-means (cluster=16) vs Random proj. (ML baseline, r=4) | +0.104 | [+0.026, +0.207] | 0.11 |
| k-means (cluster=16) vs Recency | +0.026 | [-0.181, +0.187] | 0.7 |
| k-means (cluster=16) vs Random | +0.126 | [+0.037, +0.244] | 0.068 |
| k-means (cluster=16) vs Exact top-10% (oracle) | +0.018 | [+0.000, +0.040] | 0.7 |

## End-to-end answer quality (selection inside the model, B = 10%)

NLL = mean negative log-likelihood of the reference answer (lower is better). F1 = word-overlap F1. Same = answer identical to full attention. Mean over questions.


### Test (LMCache): 20 questions

| Method | Ref. NLL | Δ NLL vs full | F1 vs reference | F1 vs full answer | Same as full |
|---|---|---|---|---|---|
| Full attention (unmodified model) | 2.149 | +0.000 | 0.258 | 1.000 | 100% |
| Exact top-10% (oracle selection) | 2.123 | -0.026 | 0.258 | 0.775 | 35% |
| k-means (cluster=16) | 2.120 | -0.030 | 0.241 | 0.718 | 10% |
| PCA (r=16) | 2.115 | -0.035 | 0.238 | 0.660 | 5% |
| PCA (r=4) | 2.413 | +0.263 | 0.228 | 0.559 | 0% |
| Random proj. (ML baseline, r=16) | 2.521 | +0.372 | 0.208 | 0.525 | 0% |
| Random proj. (ML baseline, r=4) | 2.972 | +0.823 | 0.186 | 0.466 | 0% |
| Recency | 2.971 | +0.822 | 0.247 | 0.484 | 0% |

Paired Wilcoxon on reference NLL (negative = first method better), Holm-corrected:

| Comparison | Mean Δ NLL | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) vs full attention | -0.030 | [-0.052, -0.009] | 0.021 |
| k-means (cluster=16) vs PCA (r=4) | -0.293 | [-0.493, -0.143] | 0.00021 |
| k-means (cluster=16) vs Random proj. (ML baseline, r=4) | -0.853 | [-1.146, -0.590] | 9.5e-06 |
| PCA (r=16) vs Random proj. (ML baseline, r=16) | -0.406 | [-0.599, -0.243] | 7.6e-05 |
| k-means (cluster=16) vs Recency | -0.852 | [-1.190, -0.533] | 7.6e-05 |

### Out-of-domain test (FAISS): 10 questions

| Method | Ref. NLL | Δ NLL vs full | F1 vs reference | F1 vs full answer | Same as full |
|---|---|---|---|---|---|
| Full attention (unmodified model) | 2.032 | +0.000 | 0.299 | 1.000 | 100% |
| Exact top-10% (oracle selection) | 2.017 | -0.014 | 0.282 | 0.803 | 30% |
| k-means (cluster=16) | 2.000 | -0.031 | 0.282 | 0.740 | 20% |
| PCA (r=16) | 2.015 | -0.017 | 0.274 | 0.667 | 0% |
| PCA (r=4) | 2.273 | +0.241 | 0.247 | 0.632 | 0% |
| Random proj. (ML baseline, r=16) | 2.445 | +0.413 | 0.254 | 0.592 | 0% |
| Random proj. (ML baseline, r=4) | 2.915 | +0.883 | 0.269 | 0.523 | 0% |
| Recency | 2.963 | +0.931 | 0.268 | 0.505 | 0% |

Paired Wilcoxon on reference NLL (negative = first method better), Holm-corrected:

| Comparison | Mean Δ NLL | 95% CI | p (Holm) |
|---|---|---|---|
| k-means (cluster=16) vs full attention | -0.031 | [-0.052, -0.011] | 0.014 |
| k-means (cluster=16) vs PCA (r=4) | -0.272 | [-0.354, -0.203] | 0.0098 |
| k-means (cluster=16) vs Random proj. (ML baseline, r=4) | -0.914 | [-1.153, -0.687] | 0.0098 |
| PCA (r=16) vs Random proj. (ML baseline, r=16) | -0.429 | [-0.585, -0.306] | 0.0098 |
| k-means (cluster=16) vs Recency | -0.963 | [-1.258, -0.647] | 0.0098 |
