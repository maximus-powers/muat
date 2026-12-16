# behavioral-algebra

Install with `python -m pip install -e .`. Align task columns before comparing subjects. Use validation losses for the competence gate and reserve a disjoint panel for scoring.

```python
import torch
from behavioral_algebra import compile_subspace_pareto_target

target = compile_subspace_pareto_target(
    torch.tensor([[1., 2.], [3., 4.]]),
    torch.tensor([[0.1, 0.8], [0.6, 0.2]]),
    torch.tensor([0.4, 0.5]),
    competence_margin=0.2,
)
assert target.tolist() == [1., 4.]
```

`build_hashed_split_spec` rejects duplicated IDs and row contents. Use `verify_valid_alphabet_competence` when the allowable answers depend on the task. The [ablation grid](configs/pareto_and_secant_targets.json) pairs secant forecasts with a temperature control. `summarize_target_vs_weight_realization` separates reference loss minus target loss from the final receiver's excess loss over that target.
