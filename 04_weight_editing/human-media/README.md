# When should an editor refresh its preservation statistics?

AlphaEdit constrains parameter updates using input second moments. The matched experiment fixes the sample windows and measures them either at clean weights or immediately before each layer solve.

---

### Evidence

After 1,000 edits in one GPT-2 XL order, refreshing changed preference score from 0.8587 to 0.8638 and Wikipedia perplexity from 15.7164 to 15.4863. The original large-corpus static projector reached 0.8659 preference and 15.9220 perplexity.

[AlphaEdit report](../D_reproduced_medium_experiments/alphaedit/muat/README.md) · [Figures](visualizations/README.md)
