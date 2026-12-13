"""Functional conditioning, task isolation and family-level transfer tests."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from muat.data import load_lots_of_loras_split
from muat.probes import (
    MEDIUM_MUAT_PROBES_CONCAT,
    MEDIUM_PASSIVE_BACKBONE_CONCAT,
    SFT_TRAINED_MEDIA,
    verify_flop_matched_schedule,
)
from muat.recon_training import resolve_split
from muat.runner_ast import verify_runner_hygiene
from muat.sft_data import encode_response, load_rows, parse_rows, partition
from muat.sft_gate import family_matrix, sft_gate, specificity
from muat.sft_runner import run_sft_core

try:
    import torch
except ImportError:
    torch = None

ACTIVE = MEDIUM_MUAT_PROBES_CONCAT
PASSIVE = MEDIUM_PASSIVE_BACKBONE_CONCAT


def witness(n):
    return [[float(i != j) for j in range(n)] for i in range(n)]


class GateTests(unittest.TestCase):
    def setUp(self):
        self.groups = [str(i) for i in range(18)]
        self.counts = dict.fromkeys(SFT_TRAINED_MEDIA, 100)
        self.diversity = {
            m: {"mean_cosine": 0.5, "min_norm": 0.1} for m in SFT_TRAINED_MEDIA
        }
        self.losses = dict.fromkeys((*SFT_TRAINED_MEDIA, "origin"), [[1] * 18] * 18)
        self.losses[ACTIVE] = witness(18)

    def gate(self):
        return sft_gate(self.losses, self.groups, self.diversity, self.counts)

    def test_identity_swap_and_constant(self):
        gate = self.gate()
        self.assertTrue(gate["gate_passed"][ACTIVE])
        self.assertEqual(gate["media"][ACTIVE]["margin"], 1)
        self.assertEqual(gate["media"]["constant"]["p_value"], 1)
        self.assertFalse(gate["gate_passed"]["constant"])
        self.losses[ACTIVE] = [row[1:] + row[:1] for row in witness(18)]
        self.assertFalse(self.gate()["gate_passed"][ACTIVE])

    def test_exact_small_sample_and_family_weights(self):
        self.assertEqual(specificity(witness(3))["p_value"], 1 / 6)
        self.assertEqual(
            family_matrix(witness(3), ["a", "a", "b"]), [[0.5, 1], [1, 0]]
        )
        split = resolve_split(load_lots_of_loras_split(), "clean_family_disjoint")
        groups = [split["groups"][t] for t in split["dev"]]
        self.assertEqual(len(groups), 28)
        self.assertEqual(len(family_matrix(witness(28), groups)), 18)

    def test_strict_thresholds_and_roster(self):
        self.diversity[ACTIVE]["mean_cosine"] = 0.995
        self.assertFalse(self.gate()["gate_passed"][ACTIVE])
        self.diversity[ACTIVE] = {"mean_cosine": 0.1, "min_norm": 1e-6}
        self.assertFalse(self.gate()["gate_passed"][ACTIVE])
        self.diversity[ACTIVE]["min_norm"] = 1
        self.losses["shuffled"] = witness(18)
        self.assertFalse(self.gate()["gate_passed"][ACTIVE])
        self.losses[ACTIVE][0][0] = math.inf
        with self.assertRaises(ValueError):
            self.gate()
        self.counts[ACTIVE] = 101
        with self.assertRaises(ValueError):
            self.gate()
        del self.counts[ACTIVE]
        with self.assertRaises(ValueError):
            self.gate()

    def test_receipts_before_opening(self):
        score = Mock(return_value={"origin": 1})
        split = {"train": ["train"], "dev": self.groups}
        split["groups"] = {t: t for t in [*self.groups, "train"]}
        with (
            TemporaryDirectory() as folder,
            patch("muat.sft_runner.free_cuda"),
            patch("muat.sft_runner.train_medium") as train,
            patch("muat.sft_runner.dev_scores") as dev,
        ):
            path = Path(folder)
            official = path / "official.json"
            official.write_text(json.dumps({
                "released_t2l": {"openbookqa": 1},
                "reproduction_label": "Exact Upstream Repro",
            }))
            train.return_value = (None, {"trainable_params": 100})
            dev.side_effect = [
                (self.losses[m], self.diversity.get(m, {}))
                for m in ("origin", *SFT_TRAINED_MEDIA)
            ] * 3

            def persisted():
                self.assertTrue((path / "sft_dev_gate_receipts.json").is_file())
                summary = json.loads((path / "train_sft_summary.json").read_text())
                self.assertFalse(summary["benchmarks_opened"])

            options = dict(
                model=Mock(), split=split,
                conditioning={
                    m: {"train": Mock(shape=(1, 1024))} for m in SFT_TRAINED_MEDIA
                },
                examples={}, score=score,
            )
            run_sft_core(path, **options, stop_before_benchmarks=True)
            persisted()
            with self.assertRaises(ValueError):
                run_sft_core(path, **options)
            score.assert_not_called()
            result = run_sft_core(path, **options, official_repro_receipt=official)
            self.assertTrue(result["benchmarks_opened"])
            score.assert_called_once()


class DataTests(unittest.TestCase):
    def test_runner_reservation(self):
        info = verify_runner_hygiene()
        self.assertTrue(info["retries_all_zero"])
        self.assertEqual(info["timeouts"]["run_train_sft_remote"], 10800)

    def test_dataset_revisions_and_default_config(self):
        datasets, hub, utils = Mock(), Mock(), Mock()
        hub.HfApi.return_value.dataset_info.return_value.sha = "a" * 40
        datasets.load_dataset.return_value = [{"input": "question", "output": ["yes"]}]
        utils.get_preprocessing_fn.return_value.return_value = {
            "problem": "question", "task_def": "definition",
        }
        modules = {
            "datasets": datasets, "huggingface_hub": hub,
            "hyper_llm_modulator.utils": utils,
        }
        repo = "Lots-of-LoRAs/task379_agnews_topic_classification"
        adapters = {"lol_379": {"dataset_id": repo}, "lol_000": {"dataset_id": "other"}}
        split = {"train": ["lol_379"], "dev": ["lol_000"]}
        with TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
            root = Path(folder)
            load_rows(split, adapters, root / "cache", root)
            pins = json.loads((root / "dataset_revisions.json").read_text())
            self.assertEqual(pins[repo], "0852ac82298c44905b9e883717630e0793cfee54")
            self.assertEqual(pins["other"], "a" * 40)
            datasets.load_dataset.assert_any_call(
                repo, "default", revision=pins[repo], split="train", streaming=True
            )
            datasets.load_dataset.assert_any_call(
                "other", "default", revision=pins["other"],
                split="valid", streaming=True,
            )
            load_rows(split, adapters, root / "cache", root)
            hub.HfApi.return_value.dataset_info.assert_called_once_with("other")

    def test_response_boundary(self):
        tok = Mock()
        tok.apply_chat_template.side_effect = [[1] * 100, [1] * 100 + [8, 9]]
        row = encode_response(tok, "prompt", "answer", 5)
        self.assertEqual(row["labels"], [-100, -100, -100, 8, 9])
        tok.apply_chat_template.side_effect = [[1], [1]]
        with self.assertRaises(ValueError):
            encode_response(tok, "prompt", "answer")
        with self.assertRaises(ValueError):
            encode_response(tok, "prompt", " ")

    def test_gold_independent_header(self):
        def preprocess(row):
            self.assertEqual(row["output"], [""])
            return {"task_def": "definition", "problem": row["input"]}

        rows = [{"input": "a", "output": ["x"]}, {"input": "b", "output": ["x", "y"]}]
        parsed = list(parse_rows(rows, preprocess))
        self.assertEqual(parsed[1]["prompt"], "definition\n\nb")
        self.assertEqual(parsed[1]["answer"], "x, y")

    def test_stems_and_ngrams(self):
        split = {"train": ["a"], "dev": ["b"], "groups": {"a": "x", "b": "y"}}
        span = " ".join(map(str, range(13)))
        rows = {
            "a": [{"stem": s} for s in ("example", "Example!", span + " other", "ok")],
            "b": [{"stem": "demo"}, {"stem": span + " test"}],
        }
        examples, support = partition(rows, split, support=True, n_dev=1)
        self.assertEqual(examples["a"], [{"stem": "ok"}])
        self.assertEqual(support["a"]["stem"], "example")
        rows["a"].pop()
        with self.assertRaises(ValueError):
            partition(rows, split, support=True, n_dev=1)
        split["groups"]["a"] = "y"
        with self.assertRaises(ValueError):
            partition(rows, split, support=False, n_dev=1)


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class TrainingTests(unittest.TestCase):
    def test_projector_dimensions_dtype_and_schedule(self):
        from muat.sft_conditioning import fit_conditioning, probe_features
        from t2l_tiny import build_tokenizer

        class Backbone:
            device = "cpu"

            def __init__(self):
                self.schedule = []

            def __call__(self, input_ids, **kwargs):
                self.schedule.extend([input_ids.size(1)] * input_ids.size(0))
                values = input_ids.float().cumsum(1).unsqueeze(2)
                return Mock(hidden_states=[values.expand(-1, -1, 4096)])

        model = Backbone()
        tasks = list("abcd")
        split = {"train": tasks[:2], "dev": tasks[2:]}
        raw, audit = probe_features(
            model, build_tokenizer(tasks), {t: [t] for t in tasks}
        )
        width = 8
        active, passive = [], []
        for i in range(0, len(model.schedule), 2 * width):
            active.extend(model.schedule[i : i + width])
            passive.extend(model.schedule[i + width : i + 2 * width])
        self.assertEqual(active, audit["sequence_lengths"])
        self.assertTrue(verify_flop_matched_schedule(active, passive)["matched"])
        gte = {t: torch.randn(1, 1024) for t in tasks}
        inputs, projectors = fit_conditioning(split, gte, raw, 42)
        for task in tasks:
            self.assertFalse(torch.equal(inputs["shuffled"][task], gte[task]))
        for name, dim in ((ACTIVE, 16384), (PASSIVE, 16384), ("muat_probes", 4096)):
            proj = projectors[name]
            self.assertEqual(proj.basis.shape, (dim, 1024))
            self.assertEqual(list(proj.parameters()), [])
            expected = (raw[name]["a"] + raw[name]["b"])[0] / 2
            self.assertTrue(torch.equal(proj.mean, expected))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            features = raw[name]["c"].to(device=device, dtype=torch.bfloat16)
            out = proj(features)
            self.assertEqual(out.device, features.device)
            self.assertEqual(out.dtype, features.dtype)
            self.assertEqual(out.shape, (1, 1024))
            self.assertTrue(torch.isfinite(out).all())

    def test_vendored_loss_and_core(self):
        from muat.runtime import install_optional_import_stubs, setup_import_paths
        from muat.sft_conditioning import fit_conditioning, probe_features
        from peft import PeftModel
        from t2l_tiny import build_model, build_tokenizer

        setup_import_paths()
        install_optional_import_stubs()
        from hyper_llm_modulator.utils.model_loading import get_peft_config

        tasks = list("abcdefghij")
        split = {"train": tasks[:8], "dev": tasks[8:], "groups": {t: t for t in tasks}}
        tok = build_tokenizer(tasks)
        base = build_model(tok)
        cfg = get_peft_config("tiny", "lora", target_modules=["q_proj", "v_proj"])
        model = PeftModel(base, cfg).eval()
        raw, _ = probe_features(model, tok, {t: [t] for t in tasks})
        gte = {t: torch.randn(1, 1024) for t in tasks}
        conditioning, _ = fit_conditioning(split, gte, raw, 42)
        examples = {t: [encode_response(tok, t, "A")] for t in tasks}
        with TemporaryDirectory() as tmp:
            score = Mock()
            result = run_sft_core(
                Path(tmp), model=model, split=split, examples=examples,
                conditioning=conditioning, steps=2, stop_before_benchmarks=True,
                score=score,
            )
            score.assert_not_called()
            self.assertFalse(result["benchmarks_opened"])
            self.assertEqual(set(result["training"]), set(SFT_TRAINED_MEDIA))
            counts = set()
            for row in result["training"].values():
                counts.add(row["trainable_params"])
                self.assertTrue(math.isfinite(row["mean_loss"]))
                self.assertTrue(0 < row["peak_grad_norm"] < math.inf)
                self.assertTrue(Path(row["checkpoint"]).is_file())
            self.assertEqual(len(counts), 1)
            self.assertTrue(Path(result["receipts_path"]).is_file())
            self.assertTrue((Path(tmp) / "train_sft_summary.json").is_file())
