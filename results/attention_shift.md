# Attention shift between answer lines (FAISS q2)

niter = 25 is Clustering.h:24, nredo = 1 is Clustering.h:27. Steps (generated-token index): {'25': 15, '1': 27}.

| Step | Share on niter line | Share on nredo line | Top-32 hits, niter | Top-32 hits, nredo | k-means kept, niter | k-means kept, nredo |
|---|---|---|---|---|---|---|
| writing "25" | 4.204% | 1.005% | 1.38 | 0.51 | 51% | 43% |
| writing "1" | 1.515% | 3.555% | 0.84 | 0.83 | 53% | 46% |

One question only. Values are averaged over all layers and query heads at the step that writes each value. Shares are of attention to code tokens (sinks and question/answer tokens excluded); top-32 hits are out of the 32 highest-q·k code tokens; k-means kept is at a 10% budget. Each line is ~0.1% of the code tokens (niter 9 tokens (0.104%), nredo 8 tokens (0.093%)).
