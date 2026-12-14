"""Fit all transforms on training families. Rebuild active-set statistics for each K."""

from __future__ import annotations

import json
from pathlib import Path

from behavioral_fingerprinting import (
    SEED,
    DualChannelAnchorExtractor,
    freeze_training_panels,
)
from reporting import alignment, classify, export, regression, write_json
from roster import LLMS

MODES = ("dual", "absolute_only", "relational_only")
TAGS = ("base", "instruct", "math/code", "r1-distilled", "abliterated")


def fold(row: dict) -> str:
    # SmolLM2 and some derivative repositories use the native Llama backbone.
    return {
        "llama": "llama", "qwen2": "qwen2", "mistral": "mistral",
        "gemma2": "gemma2", "phi3": "phi3_olmo", "olmo2": "phi3_olmo",
        "gpt_neox": "pythia",
        "olmoe": "phi3_olmo", "qwen2_moe": "qwen2",
    }[row["architecture"]]


def tier(count: int) -> str:
    if count < 1e9:
        return "<1B"
    if count <= 4.1e9:
        return "1B–4B"
    if 6.5e9 <= count < 10e9:
        return "7B–9B"
    return "other"


def _ridge(x, y, test):
    """Dual ridge, training-fold standardization, unpenalized intercept."""
    import numpy as np

    if not len(x):
        raise ValueError("Empty training split")
    scale = np.maximum(x.std(0), 1e-6)
    query = (test - x.mean(0)) / scale
    x = (x - x.mean(0)) / scale
    gram = x @ x.T + np.eye(len(x)) * x.shape[1] * 0.1
    return query @ x.T @ np.linalg.solve(gram, y - y.mean(0)) + y.mean(0)


def _size_fit(size, y, train):
    import numpy as np

    x = np.column_stack((np.ones(len(size)), np.log10(size)))
    return x @ np.linalg.lstsq(x[train], y[train], rcond=None)[0]


def micro_gate(records, tensors):
    import numpy as np

    if len(records) != 8 or any(
        not x.isfinite().all() for t in tensors for x in t.values()
    ):
        raise ValueError("Incomplete or nonfinite micro sample")
    audio = [r for r in records if r["modality"] == "audio"]
    if len(audio) != 1 or len(audio[0]["frames"]) != 128 or not all(
        0 < n < total for n, total in audio[0]["frames"]
    ):
        raise ValueError("Audio masking failed")
    llms = [
        (r, t) for r, t in zip(records, tensors, strict=True) if r["modality"] == "llm"
    ]
    vocab = np.array([r["vocab_size"] for r, _ in llms])
    size = np.array([r["param_count"] for r, _ in llms])
    y = np.array([r["y_acc"] for r, _ in llms])
    x = np.stack([t["tokens"][128:, 55:57].mean(0).numpy() for _, t in llms])
    if len(llms) != 4 or min(np.ptp(vocab), np.ptp(size), *np.ptp(x, axis=0)) <= 0:
        raise ValueError("Degenerate features or insufficient diversity")
    corr = float(np.max(np.abs(np.corrcoef(np.column_stack((vocab, x)).T)[0, 1:])))
    pred, base = [], []
    for i in range(4):
        train = np.arange(4) != i
        fitted = _size_fit(size, y, train)
        base.append(fitted[i])
        residual = (y - fitted)[train]
        pred.append(fitted[i] + _ridge(x[train], residual, x[[i]])[0])
    metrics = regression(y, pred, base)
    if not corr < 0.98 or (metrics.get("partial_r2") or 0) <= 0:
        raise ValueError(f"Micro gate failed: {corr}, {metrics}")
    return {"max_abs_vocab_correlation": corr, **metrics}


def _embed(model, tokens, ids, mode="dual"):
    import torch

    with torch.inference_mode():
        return torch.cat([
            model(t, ids.expand(len(t), -1), mode)[0] for t in tokens.split(16)
        ]).numpy().astype("float64")


class YonedaBehavioralAtlas:
    def __init__(self, records, tensors):
        import numpy as np
        import torch

        self.records = records
        self.families = np.array([fold(r) for r in records])
        if set(self.families) != set(LLMS):
            raise ValueError("Six complete architecture groups required")
        self.y = np.array([r["y_acc"] for r in records])
        self.size = np.array([r["param_count"] for r in records])
        self.tiers = np.array([tier(s) for s in self.size])
        self.tags = np.array([r["specialist_tag"] for r in records])
        self.quant = np.array([r["quantization"] for r in records])
        self.tokens = torch.stack([t["tokens"] for t in tensors])
        self.gram = torch.stack([t["raw"] @ t["raw"].T for t in tensors])
        self.scores = torch.stack([t["byte_nll"] for t in tensors])
        self.control = np.zeros_like(self.y)
        self.predictions = {}
        self.panels = {}

    def _empty(self):
        import numpy as np

        return {
            "pred": np.zeros_like(self.y), "rank": np.zeros_like(self.y),
            "tags": np.zeros((len(self.y), len(TAGS))),
            "nf": np.zeros((len(self.y), 2)), "pairs": [], "twins": [],
        }

    def _forensics(self, z, train, test, run):
        import numpy as np

        large = (self.tiers == "7B–9B") & (self.quant == "bf16")
        fit = train & large
        labels = (self.tags[:, None] == TAGS).astype(float)
        run["tags"][test] = _ridge(z[fit], labels[fit], z[test])
        nf = self.quant == "nf4"
        binary = np.column_stack((~nf, nf)).astype(float)
        run["nf"][test] = _ridge(z[train], binary[train], z[test])
        refs = {
            r["repo"]: i for i, r in enumerate(self.records) if self.quant[i] == "bf16"
        }
        idx = np.array([
            i for i, r in enumerate(self.records) if nf[i] and r["repo"] in refs
        ], dtype=int)
        base = [refs[self.records[i]["repo"]] for i in idx]
        diff = z[idx] - z[base]
        change = self.y[idx] - self.y[base]
        if test[idx].any():
            pred = _ridge(diff[train[idx]], change[train[idx]], diff[test[idx]])
            for i, value in zip(idx[test[idx]], pred, strict=True):
                ref = refs[self.records[i]["repo"]]
                run["pairs"].append({
                    "slug": self.records[i]["slug"], "delta": self.y[i] - self.y[ref],
                    "predicted_delta": float(value),
                })
        for i in np.flatnonzero(test & large & (self.tags == "r1-distilled")):
            gallery = np.flatnonzero(train & large)
            order = gallery[np.argsort(-(z[gallery] @ z[i]))]
            ranks = np.flatnonzero(self.tags[order] == "r1-distilled")
            run["twins"].append({
                "query": self.records[i]["slug"],
                "nearest": self.records[order[0]]["slug"],
                "twin_rank": int(ranks[0] + 1) if len(ranks) else None,
            })

    def evaluate(self):
        import torch

        from behavioral_fingerprinting import fit_yoneda_trunk_train_only

        ids = torch.arange(256)
        extractor = DualChannelAnchorExtractor()
        for family in LLMS:
            test = self.families == family
            train = ~test
            frozen = freeze_training_panels(
                self.tokens[train], self.families[train].tolist(), family
            )
            models = {
                mode: fit_yoneda_trunk_train_only(
                    self.tokens[train], ids.expand(int(train.sum()), -1),
                    self.families[train].tolist(), [family],
                    torch.Tensor(self.y[train]), mode=mode,
                )
                for mode in MODES
            }
            control = _size_fit(self.size, self.y, train)
            self.control[test] = control[test]
            residual = (self.y - control)[train]
            cache = {}
            for panel in frozen:
                k = len(panel.ids)
                active = torch.tensor(panel.ids)
                key = (panel.strategy, panel.seed, k)
                if k == 256:
                    gram = self.gram
                    tokens = self.tokens
                else:
                    gram = self.gram[:, active][:, :, active]
                    scores = self.scores[:, active]
                    tokens = extractor.from_gram(gram, active, scores)
                centered = gram - gram.mean(-1, keepdim=True)
                centered -= centered.mean(-2, keepdim=True)
                kernel = centered / (centered.norm(dim=(1, 2), keepdim=True) + 1e-8)
                cka = (kernel[train].mean(0) * kernel[test].mean(0)).sum()
                margins = tokens[test][:, active >= 128, 55]
                radius = panel.max_concept_to_panel_distance
                margin = float(margins.mean()) if margins.numel() else None
                self.panels.setdefault(key, {})[family] = {
                    "ids": panel.ids,
                    "max_concept_to_panel_distance": radius,
                    "train_test_cka": float(cka),
                    "mean_byte_margin": margin,
                }
                for mode in MODES:
                    run = self.predictions.setdefault((*key, mode), self._empty())
                    if k == 256 and mode in cache:
                        z = cache[mode]
                    else:
                        z = _embed(models[mode], tokens, active, mode)
                        if k == 256:
                            cache[mode] = z
                    run["pred"][test] = control[test] + _ridge(
                        z[train], residual, z[test]
                    )
                    run["rank"][test] = tokens[test, 0, 48].numpy()
                    self._forensics(z, train, test, run)
        return self._report()

    def _report(self):
        import numpy as np

        large = (self.tiers == "7B–9B") & (self.quant == "bf16")
        result = {}
        runs = []
        for (strategy, seed, k, mode), run in self.predictions.items():
            pred, rank = run["pred"], run["rank"]
            coverage = self.panels[strategy, seed, k]
            fold_reports = {}
            for family, diagnostics in coverage.items():
                held = self.families == family
                fold_reports[family] = {
                    **diagnostics,
                    "capability": regression(
                        self.y[held], pred[held], self.control[held]
                    ),
                    "specialists": classify(
                        self.tags[held & large], run["tags"][held & large], TAGS
                    ),
                    "nf4": classify(
                        np.where(self.quant[held] == "nf4", "nf4", "other"),
                        run["nf"][held], ("other", "nf4"),
                    ),
                }
            radius = np.mean([
                p["max_concept_to_panel_distance"] for p in coverage.values()
            ])
            forensic = {
                "specialists": classify(self.tags[large], run["tags"][large], TAGS),
                "nf4": classify(
                    np.where(self.quant == "nf4", "nf4", "other"),
                    run["nf"], ("other", "nf4"),
                ),
                "breakage": regression(
                    [r["delta"] for r in run["pairs"]],
                    [r["predicted_delta"] for r in run["pairs"]],
                ),
                "pairs": run["pairs"], "retrieval": run["twins"],
            }
            for name in ("all", "<1B", "1B–4B", "7B–9B"):
                subset = self.tiers == name if name != "all" else self.size > 0
                if not subset.any():
                    continue
                metrics = regression(self.y[subset], pred[subset], self.control[subset])
                if name == "all":
                    metrics.update({
                        "specialist_auc": forensic["specialists"]["macro_auc"],
                        "specialist_accuracy": forensic["specialists"]["accuracy"],
                        "nf4_auc": forensic["nf4"]["macro_auc"],
                        "nf4_accuracy": forensic["nf4"]["accuracy"],
                        "breakage_r2": forensic["breakage"].get("r2"),
                        "forensics": forensic,
                        "panel_coverage_by_fold": fold_reports,
                    })
                runs.append({
                    "strategy": strategy, "seed": seed, "k": k, "mode": mode,
                    "tier": name, "effective_rank": float(rank[subset].mean()),
                    "max_concept_to_panel_distance": float(radius), **metrics,
                })
            if (strategy, k, mode) == ("stratified", 256, "dual"):
                result.update(forensic)
                result["capability"] = regression(self.y, pred, self.control)
                result["folds"] = {
                    family: regression(self.y[mask], pred[mask], self.control[mask])
                    for family in LLMS if (mask := self.families == family).any()
                }
                result["out_of_fold"] = [
                    {"slug": r["slug"], "fold": fold(r), "prediction": float(pred[i]),
                     "size_prediction": float(self.control[i])}
                    for i, r in enumerate(self.records)
                ]
        return result, runs


def read_checkpoints(root: Path, conditions):
    from safetensors.torch import load_file

    bases = [root / "models" / c.slug for c in conditions]
    records = [json.loads(Path(f"{b}.json").read_text()) for b in bases]
    tensors = [load_file(f"{b}.safetensors") for b in bases]
    return records, tensors


def analyze(root: Path, completed) -> None:
    import torch

    from behavioral_fingerprinting import fit_yoneda_trunk_train_only, save_yoneda_trunk

    if len(completed) < 120:
        raise ValueError("At least 120 complete conditions required")
    records, tensors = read_checkpoints(root, completed)
    llm = [i for i, r in enumerate(records) if r["modality"] == "llm"]
    study = YonedaBehavioralAtlas([records[i] for i in llm], [tensors[i] for i in llm])
    metrics, runs = study.evaluate()
    metrics["alignment"] = alignment(records, tensors)
    write_json(root / "metrics.json", metrics)
    # A separate all-model fit for downstream use, never used in LOFO metrics.
    rng = torch.Generator().manual_seed(SEED)
    ids = torch.stack([
        torch.randperm(len(t["tokens"]), generator=rng)[:128] for t in tensors
    ])
    train = torch.stack([
        t["tokens"][i] for t, i in zip(tensors, ids, strict=True)
    ])
    model = fit_yoneda_trunk_train_only(
        train, ids, [r["family"] for r in records], [],
        torch.Tensor([r["y_acc"] or 0 for r in records]),
        capability_mask=torch.tensor([r["y_acc"] is not None for r in records]),
    )
    path = root / "trunk" / "yoneda_trunk_v1.safetensors"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_yoneda_trunk(model, tmp)
    tmp.replace(path)
    with torch.inference_mode():
        z = torch.cat([
            model(t["tokens"][None], torch.arange(len(t["tokens"]))[None])[0]
            for t in tensors
        ])
    export(root, records, tensors, z.numpy(), metrics, runs)
