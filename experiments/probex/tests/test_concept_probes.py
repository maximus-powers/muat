"""Deterministic CPU checks for concept-targeted fingerprints and predictors."""

import hashlib
import inspect

import numpy as np
import pytest
import torch
import torchvision

from experiments.probex.muat import concept_models, concept_probes, model_j
from experiments.probex.utils import CIFAR100_ALL_CLASSES
from experiments.sane.muat import evaluation

SHIFT_INVARIANT = concept_probes.FEATURE_NAMES[1:]
CONTROLS = ["Concept-Probes", "Concept-Shuffled", "Concept-Permuted"]


def test_fingerprint_ignores_output_order():
    generator = torch.Generator().manual_seed(1)
    logits = 3.0 * torch.randn(400, 50, generator=generator)
    reference = concept_probes.concept_fingerprint(logits)
    assert reference.shape == (100, 16) and reference.dtype == torch.float32
    for _ in range(5):
        perm = torch.randperm(50, generator=generator)
        moved = concept_probes.concept_fingerprint(logits[:, perm])
        assert (moved - reference).abs().max() < 1e-6


def test_fingerprint_ignores_logit_translation():
    generator = torch.Generator().manual_seed(2)
    logits = 2.0 * torch.randn(400, 50, generator=generator, dtype=torch.float64)
    shift = 7.25
    base = concept_probes.raw_concept_features(logits)
    moved = concept_probes.raw_concept_features(logits + shift)
    torch.testing.assert_close(moved[:, 1:], base[:, 1:], atol=1e-5, rtol=0)
    torch.testing.assert_close(moved[:, 0], base[:, 0] + shift, atol=1e-5, rtol=0)
    assert len(SHIFT_INVARIANT) == 7 and "neg_bar_entropy" in SHIFT_INVARIANT
    z = concept_probes.concept_fingerprint(logits)[:, 8:]
    z_moved = concept_probes.concept_fingerprint(logits + shift)[:, 8:]
    torch.testing.assert_close(z_moved, z, atol=1e-4, rtol=0)


def test_fingerprint_rejects_bad_logits():
    with pytest.raises(ValueError):
        concept_probes.concept_fingerprint(torch.zeros(399, 50))
    with pytest.raises(ValueError):
        concept_probes.concept_fingerprint(torch.zeros(400, 1))
    bad = torch.zeros(400, 50)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        concept_probes.concept_fingerprint(bad)


def test_summary_features_ignore_concept_order():
    prints = torch.randn(6, 100, 16, generator=torch.Generator().manual_seed(3))
    summary = concept_probes.accuracy_summary_features(prints)
    perm = concept_models.derangement(100, seed=4)
    assert summary.shape == (6, 40)
    moved = concept_probes.accuracy_summary_features(prints[:, perm])
    assert torch.equal(summary, moved)
    assert not (perm == torch.arange(100)).any()


def simulate(name, n, scale, seed):
    """Fifty-of-one-hundred subjects with private output order and temperature."""
    generator = torch.Generator().manual_seed(seed)
    quality = 0.3 + 0.6 * torch.rand(n, generator=generator)
    labels = torch.zeros(n, 100)
    images = torch.arange(4)[None]
    concept, noise = [], []
    for m in range(n):
        order = torch.randperm(100, generator=generator)
        chosen, others = order[:50], order[50:]
        labels[m, chosen] = 1
        slots = torch.randperm(50, generator=generator)
        z = torch.randn(100, 4, 50, generator=generator)
        z[chosen[:, None], images, slots[:, None]] += 4.0 + 4.0 * quality[m]
        stray = torch.randint(50, (50, 4), generator=generator)
        z[others[:, None], images, stray] += 1.5
        concept.append(concept_probes.concept_fingerprint(scale * z.reshape(400, 50)))
        blur = (1.0 + quality[m]) * torch.randn(400, 50, generator=generator)
        noise.append(concept_probes.concept_fingerprint(scale * blur))
    accuracy = quality + 0.02 * torch.randn(n, generator=generator)
    return model_j.Fold(
        torch.zeros(n, 2, 2),
        torch.zeros(n, 96, 50),
        labels,
        accuracy,
        [{"id": f"{name}-{i}"} for i in range(n)],
        concept_responses=torch.stack(concept),
        noise_concept_responses=torch.stack(noise),
    )


@pytest.fixture(scope="module")
def trees():
    evaluation.seed_all()
    soft = {
        split: simulate(f"soft-{split}", n, 1.0, seed)
        for split, n, seed in (("train", 96, 10), ("val", 24, 11), ("test", 40, 12))
    }
    sharp_test = simulate("sharp-test", 40, 2.5, 13)
    arms = [*CONTROLS, "Noise-Concept-Stats"]
    fitted = concept_models.fit_concept_arms(arms, soft["train"], soft["val"])
    return soft, sharp_test, fitted


def test_concept_probes_recover_subsets_within_and_across(trees):
    soft, sharp_test, fitted = trees
    predictor = fitted["Concept-Probes"]
    within = predictor.score(soft["test"])
    across = predictor.score(sharp_test)
    assert within["ROC-AUC"] > 0.95
    assert across["ROC-AUC"] > 0.95
    assert across["category accuracy"] > 0.85
    assert within["R²"] > 0.5
    assert predictor.parameter_count() < 15_000
    assert 0 <= predictor.epoch < 200
    assert predictor.readout.alpha in concept_models.ALPHAS


def test_permuted_concepts_lose_subsets_but_keep_accuracy(trees):
    soft, _, fitted = trees
    probes = fitted["Concept-Probes"].score(soft["test"])
    permuted = fitted["Concept-Permuted"].score(soft["test"])
    assert 0.4 < permuted["ROC-AUC"] < 0.6
    assert permuted["R²"] == pytest.approx(probes["R²"], abs=1e-12)
    assert permuted["MAE"] == pytest.approx(probes["MAE"], abs=1e-12)


@pytest.mark.parametrize("arm", ["Concept-Shuffled", "Noise-Concept-Stats"])
def test_controls_stay_near_chance(trees, arm):
    soft, _, fitted = trees
    assert fitted[arm].score(soft["test"])["ROC-AUC"] < 0.60


def test_fusion_weights_come_from_validation(trees):
    soft, _, fitted = trees

    class Constant:
        epoch = 0

        def outputs(self, fold):
            n = len(fold.accuracy)
            return torch.zeros(n, 100), torch.full((n,), 0.6, dtype=torch.float64)

        def parameter_count(self):
            return 7

    concept = fitted["Concept-Probes"]
    fused = concept_models.fit_fusion(Constant(), concept, soft["val"])
    assert 0.0 < fused.w_cls <= 1.0 and fused.w_cls in concept_models.FUSION_GRID
    assert fused.w_reg in concept_models.FUSION_GRID
    assert fused.parameter_count() == 7 + concept.parameter_count()
    assert fused.score(soft["test"])["ROC-AUC"] == pytest.approx(
        concept.score(soft["test"])["ROC-AUC"], abs=1e-6
    )


class FakeCIFAR100:
    """Stands in for torchvision's CIFAR100 and records every split request."""

    calls = []
    tgz_md5 = "eb9058c3a382ffc7106e4002c42a8d85"

    def __init__(self, root, train=True, transform=None, download=False, **_):
        FakeCIFAR100.calls.append({"root": root, "train": train, "download": download})
        if train is not True:
            raise AssertionError("The CIFAR-100 test split must never be requested")
        self.train = train
        self.classes = list(CIFAR100_ALL_CLASSES)
        self.targets = [i % 100 for i in range(700)]
        rng = np.random.default_rng(0)
        self.data = rng.integers(0, 256, size=(700, 32, 32, 3), dtype=np.uint8)


def test_probe_bank_reads_training_split_only(monkeypatch, tmp_path):
    FakeCIFAR100.calls.clear()
    monkeypatch.setattr(torchvision.datasets, "CIFAR100", FakeCIFAR100)
    images, meta = concept_probes.load_concept_probe_bank(4, 40, tmp_path)
    again, meta_again = concept_probes.load_concept_probe_bank(4, 40, tmp_path)
    assert FakeCIFAR100.calls == [
        {"root": str(tmp_path), "train": True, "download": True}
    ] * 2
    assert images.shape == (400, 3, 40, 40) and images.dtype == torch.float32
    assert torch.equal(images, again) and meta == meta_again
    assert meta["probe_source"] == "torchvision_cifar100_train_only"
    assert meta["cifar100_test_split_accessed"] is False
    assert (meta["n_concepts"], meta["n_images"], meta["per_class"]) == (100, 400, 4)
    chosen = meta["selected_train_indices"]
    assert list(chosen) == list(CIFAR100_ALL_CLASSES)
    targets = FakeCIFAR100(tmp_path).targets
    for label, name in enumerate(CIFAR100_ALL_CLASSES):
        assert len(set(chosen[name])) == 4
        assert all(targets[i] == label for i in chosen[name])
        candidates = [i for i, t in enumerate(targets) if t == label]
        ranked = sorted(candidates, key=lambda i: concept_probes.rank_key(name, i))
        assert chosen[name] == ranked[:4]
    order = [i for name in CIFAR100_ALL_CLASSES for i in chosen[name]]
    raw = FakeCIFAR100(tmp_path).data[order]
    assert meta["raw_pixels_sha256"] == hashlib.sha256(raw.tobytes()).hexdigest()
    expected = concept_probes.normalize_images(torch.from_numpy(raw[:4].copy()), 40)
    torch.testing.assert_close(images[:4], expected)


def test_probe_source_never_opens_test_split():
    source = inspect.getsource(concept_probes)
    assert "train=False" not in source and "train=True" in source


def test_probe_bank_rejects_unexpected_classes():
    classes = list(CIFAR100_ALL_CLASSES)
    classes[0] = "not_a_cifar_class"
    with pytest.raises(ValueError, match="class names"):
        concept_probes.select_train_indices(list(range(100)), classes, 1)


def test_normalisation_matches_model_preprocessor():
    white = torch.full((1, 32, 32, 3), 255, dtype=torch.uint8)
    x = concept_probes.normalize_images(white, 224)
    assert x.shape == (1, 3, 224, 224)
    for channel, (mean, std) in enumerate(
        zip(concept_probes.IMAGENET_MEAN, concept_probes.IMAGENET_STD, strict=True)
    ):
        torch.testing.assert_close(
            x[0, channel], torch.full((224, 224), (1.0 - mean) / std)
        )


def test_single_pass_reads_all_probe_sets():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 50))
    state = model.state_dict()
    banks = {"concept": torch.randn(400, 3, 4, 4), "noise": torch.randn(400, 3, 4, 4)}
    images = torch.randn(96, 3, 4, 4)
    weight, response, prints = model_j.extract_all(
        model, state, "1.weight", "DINO", images, banks, "cpu"
    )
    assert weight.shape == (50, 48) and response.shape == (96, 50)
    assert set(prints) == {"concept", "noise"}
    with torch.no_grad():
        logits = model(banks["concept"])
    torch.testing.assert_close(
        prints["concept"], concept_probes.concept_fingerprint(logits)
    )
    assert prints["noise"].shape == (100, 16)
    assert concept_probes.noise_concept_panel(8).shape == (400, 3, 8, 8)
