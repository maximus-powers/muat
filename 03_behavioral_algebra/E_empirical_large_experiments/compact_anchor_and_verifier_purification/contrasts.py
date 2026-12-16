"""Primary estimands. Positive differences favor the proposed method."""

import torch
from torch import Tensor
from torch.nn import functional as F

from analysis_run import DONORS, MEMBERS, RECEIVERS

ALPHA = 0.025 / 3
DRAWS = 10000
SEED = 87109
PLAN = {
    "A": "Mean target accuracy difference over both donors and both receivers, compact minus same scale.",
    "B": "Best individual mean NLL minus precision pool NLL. Also report pool accuracy minus maximum individual accuracy as secondary.",
    "C": "Self orbit plus verifier native accuracy minus unchanged small model accuracy, conditional on anchor PPL ratio <= 1.01.",
    "controls": [
        "pure_scale_delta_transport",
        "unfiltered_self_distillation",
        "matched_lora_rft",
    ],
    "readout": "Teacher-forced log probability per UTF-8 byte, four-way conditional softmax",
    "alpha": ALPHA,
    "draws": DRAWS,
    "seed": SEED,
    "rule": "One-sided lower percentile bound strictly above zero. Resample whole orbits paired across all methods. Reselect the best single for every replicate.",
}


def bootstrap(out: dict[str, Tensor], y: Tensor) -> dict[str, dict[str, float]]:
    n = len(y) // 4
    index = torch.randint(n, (DRAWS, n), generator=torch.Generator().manual_seed(SEED))
    index = torch.cat([torch.arange(n)[None], index])

    def draws(key: str, loss: bool = False) -> Tensor:
        z = out[key][:, :4]
        item = (
            F.cross_entropy(z, y, reduction="none")
            if loss
            else (z.argmax(1) == y).float()
        )
        return item.double().reshape(n, 4).mean(1)[index].mean(1)

    def avg(method: str) -> Tensor:
        return torch.stack(
            [draws(f"target_{r}_{d}_{method}") for r in RECEIVERS for d in DONORS]
        ).mean(0)

    pool = "precision_weighted_log_odds_pool"
    samples = {
        "A": avg("compact_anchor_transport") - avg("same_scale_base_transport"),
        "B": torch.stack([draws(k, True) for k in MEMBERS]).amin(0) - draws(pool, True),
        "B_accuracy_secondary": draws(pool)
        - torch.stack([draws(k) for k in MEMBERS]).amax(0),
        "C": draws("orbit_and_verifier_clamped_compile") - draws("small"),
    }
    return {
        k: {"estimate": float(v[0]), "lower": float(torch.quantile(v[1:], ALPHA))}
        for k, v in samples.items()
    }
