"""Native predictors on concept fingerprints, their fusion and negative controls."""

import copy
from dataclasses import dataclass, replace

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

from experiments.probex.muat.concept_probes import N_RAW, accuracy_summary_features
from experiments.sane.muat.evaluation import classification, regression

ALPHAS = (0.1, 1.0, 10.0, 30.0, 100.0)
FUSION_GRID = tuple(round(0.05 * i, 2) for i in range(21))
CONCEPT_ARMS = (
    "Concept-Probes",
    "Concept-Hybrid",
    "Concept-Shuffled",
    "Concept-Permuted",
    "Noise-Concept-Stats",
)
SOURCES = ("concept_responses", "noise_concept_responses")


def score(predictor, fold) -> dict:
    """Task 2 (category subset) and Task 1 (accuracy) metrics for one fold."""
    logits, accuracy = predictor.outputs(fold)
    return {
        **classification(fold.categories, logits),
        **regression(fold.accuracy, accuracy),
    }


class ConceptSubsetModel(nn.Module):
    """Shared per-concept network that scores membership of each concept.

    Every concept uses the same weights, so the model is equivariant to concept
    order and accepts fingerprints from any architecture with the same features.
    """

    def __init__(self, features: int = N_RAW, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.context = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.shortcut = nn.Linear(features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = h + self.context(h.mean(dim=1, keepdim=True))
        return self.head(h).squeeze(-1) + self.shortcut(x).squeeze(-1)


@dataclass
class AccuracyReadout:
    """Ridge regression on standardised 40-D capability summaries."""

    mean: np.ndarray
    std: np.ndarray
    alpha: float
    ridge: Ridge

    def predict(self, fingerprints: torch.Tensor) -> torch.Tensor:
        x = accuracy_summary_features(fingerprints).double().numpy()
        out = self.ridge.predict((x - self.mean) / self.std)
        return torch.as_tensor(out, dtype=torch.float64)


def fit_accuracy_readout(train_prints, train_y, val_prints, val_y) -> AccuracyReadout:
    """Standardise with training statistics and choose alpha on validation MSE."""
    x = accuracy_summary_features(train_prints).double().numpy()
    v = accuracy_summary_features(val_prints).double().numpy()
    y = np.asarray(train_y, dtype=float)
    target = np.asarray(val_y, dtype=float)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    best = None
    for alpha in ALPHAS:
        ridge = Ridge(alpha=alpha, solver="svd").fit((x - mean) / std, y)
        mse = float(((ridge.predict((v - mean) / std) - target) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, alpha, ridge)
    return AccuracyReadout(mean, std, best[1], best[2])


@dataclass
class ConceptPredictor:
    """Concept-membership network plus accuracy readout on one fingerprint set."""

    model: ConceptSubsetModel
    mean: torch.Tensor
    std: torch.Tensor
    readout: AccuracyReadout
    epoch: int
    val_loss: float
    source: str = "concept_responses"
    shuffle: bool = False
    permutation: torch.Tensor | None = None

    def features(self, fold) -> torch.Tensor:
        prints = select_prints(fold, self.source, self.shuffle)
        if self.permutation is not None:
            prints = prints[:, self.permutation]
        return prints

    @torch.no_grad()
    def outputs(self, fold) -> tuple[torch.Tensor, torch.Tensor]:
        prints = self.features(fold)
        z = prints[..., N_RAW:]
        self.model.eval()
        logits = self.model((z - self.mean) / self.std)
        return logits, self.readout.predict(prints)

    def score(self, fold) -> dict:
        return score(self, fold)

    def parameter_count(self) -> int:
        return sum(t.numel() for t in self.model.parameters())

    def describe(self) -> dict:
        return {
            "source": self.source,
            "shuffled_pairing": self.shuffle,
            "permuted_concepts": self.permutation is not None,
            "ridge_alpha": self.readout.alpha,
            "best_val_bce": self.val_loss,
        }


def select_prints(fold, source: str, shuffle: bool = False) -> torch.Tensor:
    if source not in SOURCES:
        raise ValueError(source)
    prints = getattr(fold, source, None)
    if prints is None or prints.ndim != 3:
        raise ValueError(f"Fold has no {source} fingerprints")
    if prints.size(1) != fold.categories.size(1):
        raise ValueError("Fingerprint concepts do not match category labels")
    prints = prints.float()
    return prints.roll(1, dims=0) if shuffle else prints


def fit_concept_predictor(
    train,
    val,
    seed: int = 0,
    source: str = "concept_responses",
    shuffle: bool = False,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 3e-3,
) -> ConceptPredictor:
    """Train on the training fold; keep the epoch with the lowest val BCE."""
    x = select_prints(train, source, shuffle)
    v = select_prints(val, source, shuffle)
    xz, vz = x[..., N_RAW:], v[..., N_RAW:]
    mean = xz.mean(dim=(0, 1), keepdim=True)
    std = xz.std(dim=(0, 1), unbiased=False, keepdim=True) + 1e-6
    xt, xv = (xz - mean) / std, (vz - mean) / std
    yt, yv = train.categories.float(), val.categories.float()
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = ConceptSubsetModel(xz.size(-1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(xt), generator=order).split(batch_size):
            optimizer.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv), yv))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    readout = fit_accuracy_readout(x, train.accuracy, v, val.accuracy)
    return ConceptPredictor(
        model, mean, std, readout, best_epoch, best_loss, source, shuffle
    )


def derangement(n: int, seed: int = 0) -> torch.Tensor:
    """Seeded permutation of 0..n-1 that moves every index."""
    if n < 2:
        raise ValueError("A derangement needs at least two items")
    generator = torch.Generator().manual_seed(seed)
    while True:
        perm = torch.randperm(n, generator=generator)
        if not (perm == torch.arange(n)).any():
            return perm


@dataclass
class FusionPredictor:
    """Late fusion of weight-based and concept-based predictions."""

    weights: object
    concept: ConceptPredictor
    w_cls: float
    w_reg: float

    @property
    def epoch(self) -> dict:
        return {"DSProbe": self.weights.epoch, "Concept-Probes": self.concept.epoch}

    @torch.no_grad()
    def outputs(self, fold) -> tuple[torch.Tensor, torch.Tensor]:
        w_logits, w_acc = self.weights.outputs(fold)
        c_logits, c_acc = self.concept.outputs(fold)
        logits = self.w_cls * c_logits.float() + (1.0 - self.w_cls) * w_logits.float()
        acc = self.w_reg * c_acc.double() + (1.0 - self.w_reg) * w_acc.double()
        return logits, acc

    def score(self, fold) -> dict:
        return score(self, fold)

    def parameter_count(self) -> int:
        return self.weights.parameter_count() + self.concept.parameter_count()

    def describe(self) -> dict:
        return {"w_cls": self.w_cls, "w_reg": self.w_reg}


def fit_fusion(weights, concept: ConceptPredictor, val) -> FusionPredictor:
    """Choose both blend weights on validation only; ties keep the lower weight."""
    w_logits, w_acc = weights.outputs(val)
    c_logits, c_acc = concept.outputs(val)
    labels = val.categories.float()
    target = val.accuracy.double()
    loss_fn = nn.BCEWithLogitsLoss()

    def bce(w):
        blend = w * c_logits.float() + (1.0 - w) * w_logits.float()
        return float(loss_fn(blend, labels))

    def mse(w):
        blend = w * c_acc.double() + (1.0 - w) * w_acc.double()
        return float(((blend - target) ** 2).mean())

    return FusionPredictor(
        weights, concept, min(FUSION_GRID, key=bce), min(FUSION_GRID, key=mse)
    )


def fit_concept_arms(arms, train, val, weights=None, seed: int = 0) -> dict:
    """Fit the requested concept arms; the permuted control reuses the probe fit."""
    wanted = [arm for arm in CONCEPT_ARMS if arm in arms]
    if not wanted:
        return {}
    fitted = {}
    base = fit_concept_predictor(train, val, seed=seed)
    if "Concept-Probes" in wanted:
        fitted["Concept-Probes"] = base
    if "Concept-Hybrid" in wanted:
        if weights is None:
            raise ValueError("Concept-Hybrid needs the DSProbe predictor")
        fitted["Concept-Hybrid"] = fit_fusion(weights, base, val)
    if "Concept-Shuffled" in wanted:
        fitted["Concept-Shuffled"] = fit_concept_predictor(
            train, val, seed=seed, shuffle=True
        )
    if "Concept-Permuted" in wanted:
        perm = derangement(train.categories.size(1), seed)
        fitted["Concept-Permuted"] = replace(base, permutation=perm)
    if "Noise-Concept-Stats" in wanted:
        fitted["Noise-Concept-Stats"] = fit_concept_predictor(
            train, val, seed=seed, source="noise_concept_responses"
        )
    return fitted


def describe(predictors: dict) -> dict:
    return {
        arm: p.describe() for arm, p in predictors.items() if hasattr(p, "describe")
    }
