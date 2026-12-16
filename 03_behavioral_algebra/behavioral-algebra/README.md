# behavioral-algebra

Install with `python -m pip install -e .`. Align task columns before comparing subjects. Use validation losses for the competence gate and reserve a disjoint panel for scoring.

```python
import torch
from behavioral_algebra import compile_subspace_pareto_target

target = compile_subspace_pareto_target(
    torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    torch.tensor([[0.1, 0.8], [0.6, 0.2]]),
    torch.tensor([0.4, 0.5]),
    competence_margin=0.2,
)
assert target.tolist() == [1.0, 4.0]
```

`build_hashed_split_spec` rejects duplicated IDs and row contents. Use `verify_valid_alphabet_competence` when the allowable answers depend on the task. The [ablation grid](configs/pareto_and_secant_targets.json) pairs secant forecasts with a temperature control. `summarize_target_vs_weight_realization` separates reference loss minus target loss from the final receiver's excess loss over that target.

## Prompt routing and scale forecasts

Fit `fit_lcb_router` with screen and probe strings and a matrix of paired correctness or negative loss. Call `route` with strings alone. A cluster switches away from its pooled default exactly when the largest admitted challenger bound is positive. Use validation for the grid in [cluster_and_flow.json](configs/cluster_and_flow.json). These normal bounds are selection rules and do not establish post-selection coverage.

Use `competent` with the three per-cluster mean choice losses. Pass the resulting boolean decision for each row to `ScaleFlow.forecast`. Fit `calibrate_flow` on a separate validation panel. It returns the step multiplier and a separate temperature control. The forecast operates in centered log probabilities and penalizes changes in log-scale velocity.
