"""Frozen Model-J predictors evaluated on a disjoint cross-precision holdout."""

from dataclasses import dataclass, replace

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from experiments.probex.layer_names import RESNET, VIT
from experiments.probex.muat import concept_models, model_j, runner
from experiments.probex.muat.bootstrap import paired_bootstrap
from experiments.probex.muat.quantization import PRECISIONS, set_precision
from experiments.sane.muat.evaluation import digest, fit_then_score, panel, save_report

CANDIDATES = {"ResNet": (29, 59, 89, 101), "DINO": (19, 39, 59, 73)}
NAMES = {"ResNet": RESNET, "DINO": VIT}
PAPER = "ProbeX-Paper128"
SELECTED = "ProbeX-Paper128-ValLayer"
ARMS = (
    "ProbeX",
    PAPER,
    SELECTED,
    "DSProbe",
    "Concept-Probes",
    "Concept-Hybrid",
    "Generic-Noise-64",
    "qr-64",
    *runner.CONTROL_ARMS,
    "Train-Mean",
)


@dataclass
class LayerFold(model_j.Fold):
    layers: dict | None = None

    def at(self, slot):
        return replace(self, weights=self.layers[slot])


@dataclass
class LayerPredictor:
    predictor: runner.Predictor
    slot: int

    @property
    def epoch(self):
        return self.predictor.epoch

    def outputs(self, fold):
        return self.predictor.outputs(fold.at(self.slot))

    def score(self, fold):
        return concept_models.score(self, fold)

    def parameter_count(self):
        return self.predictor.parameter_count()


@dataclass
class Study:
    train: LayerFold
    val: LayerFold
    predictors: dict
    layer_losses: dict
    losses: dict
    comparator: str


def holdout(fitted):
    """Check both cohorts and the complete prior ID set before downloading."""
    prior, fresh, quarantine = [], {}, {}
    for family in CANDIDATES:
        study = fitted[family]
        for split, fold in (("train", study.train), ("val", study.val)):
            if len(fold.manifest) != model_j.COUNTS[split]:
                raise ValueError("Invalid prior fold size")
            prior.extend(runner.ids(fold))
        rows = model_j.parquet_rows(family, "test")
        if len(rows) != 200:
            raise ValueError("Expected 200 official test rows")
        ranked = model_j.select(rows, family, "test", 120)
        quarantine[family] = [r["hf_model_id"] for r in ranked[:40]]
        prior.extend(quarantine[family])
        fresh[family] = ranked[40:120]
        if len(fresh[family]) != 80:
            raise ValueError("Invalid confirmatory cohort size")
    ids = [r["hf_model_id"] for rows in fresh.values() for r in rows]
    if len(set(prior)) != 320 or len(set(prior + ids)) != 480:
        raise ValueError("Duplicate or overlapping Model-J IDs")
    return fresh, quarantine, digest([prior, ids])


def register_digest(seen, record):
    key = record["sha256"]
    if key in seen:
        raise ValueError("Duplicate confirmatory weight digest")
    seen.add(key)


@torch.no_grad()
def read_subject_confirmatory(row, images, banks, device, slots, seen=None):
    """Collect all required layers from one model and one download."""
    family = row["subset"]
    with model_j.verified_subject(row) as (model, state, record):
        if seen is not None:
            register_digest(seen, record)
        if any("lora" in k.lower() or "adapter" in k.lower() for k in state):
            raise ValueError("Expected full model weights")
        model.to(device).eval()
        samples = {}
        for precision in PRECISIONS if seen is not None else ("FP32",):
            set_precision(model, state, precision)
            weights = model.state_dict()
            layers = {}
            for slot in slots:
                name = NAMES[family][CANDIDATES[family][slot]]
                layers[slot] = model_j.matrix(weights[name], family)
            generic = model_j.generic_response(model, images, device)
            prints = {
                key: model_j.fingerprint(model, bank, device)
                for key, bank in banks.items()
            }
            samples[precision] = layers, generic, prints
    return samples, record


def stream(family, rows, device, slots, seen=None):
    banks, metadata = model_j.probe_banks()
    images = panel(224)
    samples, manifest = [], []
    for row in rows:
        sample, record = read_subject_confirmatory(
            row, images, banks, device, slots, seen
        )
        samples.append(sample)
        manifest.append(record)
    folds = {}
    for precision in samples[0]:
        matrices, responses, prints = zip(*(s[precision] for s in samples), strict=True)
        layers = {i: torch.stack([m[i] for m in matrices]) for i in slots}
        folds[precision] = LayerFold(
            layers[CANDIDATES[family].index(59)],
            torch.stack(responses),
            torch.stack(
                [model_j.categories(r["dataset_chosen_targets"]) for r in rows]
            ),
            torch.tensor([r["best_checkpoint_test_accuracy"] for r in rows]),
            manifest,
            torch.stack([p["concept"] for p in prints]),
            torch.stack([p["noise"] for p in prints]),
            metadata,
            layers,
        )
    return folds


def bce(predictor, val):
    logits, _ = predictor.outputs(val)
    return float(binary_cross_entropy_with_logits(logits, val.categories))


def fit_comparators(family, train, val, predictors, device):
    args = runner.training_args(family)
    args.n_probes = args.proj_dim = args.rep_dim = 128
    candidates, losses = {}, {}
    for slot, index in enumerate(CANDIDATES[family]):
        predictor = runner.train_predictor(
            train.at(slot), val.at(slot), "ProbeX", device, args
        )
        candidates[index] = LayerPredictor(predictor, slot)
        losses[index] = bce(candidates[index], val)
    winner = min(losses, key=losses.get)
    predictors[PAPER] = candidates[59].predictor
    predictors[SELECTED] = candidates[winner]
    scores = {
        "ProbeX": bce(predictors["ProbeX"], val),
        PAPER: losses[59],
        SELECTED: losses[winner],
    }
    return Study(train, val, predictors, losses, scores, min(scores, key=scores.get))


def fit_tree(family, device):
    train, val = [
        stream(family, model_j.official_rows(family, split), device, range(4))["FP32"]
        for split in ("train", "val")
    ]
    base = [a for a in ARMS if a not in (PAPER, SELECTED)]
    _, _, predictors = runner.fit_arms(family, base, train, val, device)
    study = fit_comparators(family, train, val, predictors, device)
    # Only the manifests and training means are needed after selection.
    train.layers = val.layers = None
    return study


def report(study, test, source, target, precision):
    predictors = study.predictors
    slot = predictors[SELECTED].slot
    record = runner.evaluate(
        (study.train, study.val, predictors), test, source, "confirmatory", target
    )
    return {
        **record,
        "version": "0.3.0",
        "precision": precision,
        "layer_validation_bce": study.layer_losses,
        "source_selected_layer": CANDIDATES[source][slot],
        "target_selected_layer": CANDIDATES[target][slot],
        "comparator_validation_bce": study.losses,
        "comparator": study.comparator,
        "paired_bootstrap": paired_bootstrap(
            test,
            predictors[runner.BEHAVIOR].outputs(test),
            predictors[study.comparator].outputs(test),
        ),
    }


def score(fitted, device):
    fresh, quarantine, cohort_hash = holdout(fitted)
    seen = {
        r["sha256"]
        for study in fitted.values()
        for fold in (study.train, study.val)
        for r in fold.manifest
    }
    slots = {s.predictors[SELECTED].slot for s in fitted.values()}
    tests = {
        family: stream(
            family, rows, device, sorted(slots | {CANDIDATES[family].index(59)}), seen
        )
        for family, rows in fresh.items()
    }
    results = {}
    for target, folds in tests.items():
        for source, study in fitted.items():
            name = target if source == target else f"{source} → {target}"
            for precision, test in folds.items():
                results[f"{name} {precision}"] = {
                    **report(study, test, source, target, precision),
                    "quarantined_ids": quarantine,
                    "cohort_sha256": cohort_hash,
                }
    return results


def run_confirmatory(folder, device):
    results = fit_then_score(
        lambda: {family: fit_tree(family, device) for family in CANDIDATES},
        lambda fitted: score(fitted, device),
    )
    save_report(folder, "probex-confirmatory", results)
    return results
