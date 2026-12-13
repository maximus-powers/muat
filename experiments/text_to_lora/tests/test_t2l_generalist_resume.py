"""Read-only reservation replay and synthetic completion without ML dependencies."""

from __future__ import annotations

import json
import sys
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from muat import generalist_panel as panel
from muat import generalist_replay as replay
from muat import generalist_resume as resume
from muat.data import PILLARS
from muat.generalist_candidates import DECODER, MERGE_METHODS, GeneralistConfig
from muat.generalist_custodian import (
    OPENED_LEDGER_NAME,
    load_exposure_index,
    record_opened_items,
)
from muat.generalist_data import FamilyPools, build_quarantine_buckets
from muat.generalist_runner import reserve_generalist_inputs
from muat.runner_ast import verify_runner_ast
from muat.runtime import sha256_file, write_json_atomic


def synthetic_inputs(large):
    packs = []
    for k in range(8 if large else 1):
        pack = {}
        for pillar in PILLARS:
            family = FamilyPools(f"{pillar}:family{k}", pillar)
            for j in range(24 if large else 1):
                n_code = 39 if pillar == "coding" else 0
                limit = replay.VERIFIED_COUNTS[pillar] - n_code
                family.test.append({
                    "prompt": f"{pillar} sample {24 * k + j}",
                    "response": "7" if 24 * k + j < limit else "long " * 12,
                })
            pack[pillar] = family
        packs.append(pack)
    items = [
        {
            "item_id": f"lcb:{i}", "question": f"problem {i}",
            "interface": "stdin", "has_private_tests": True,
            "tests": [{"input": "", "output": "7"}],
        }
        for i in range(40 if large else 0)
    ]
    prior = ["coding sample 191"] if large else []
    upstream = ["problem 39", *[f"coding sample {i}" for i in range(173, 191)]]
    quarantine = build_quarantine_buckets(
        fit_texts=[], dev_texts=[], probe_texts=[],
        upstream_texts=upstream, prior_texts=prior,
    )
    return {
        "packs": packs, "probe_prompts": {}, "lcb_items": items,
        "quarantine": quarantine,
    }


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.source = self.root / "runs" / "source" / "generalist"
        self.out = self.root / "runs" / "result" / "generalist"
        self.ledger = self.root / "cache" / OPENED_LEDGER_NAME
        self.ckpt = self.source / "generalist_checkpoint" / "model_bf16.pt"
        self.ckpt.parent.mkdir(parents=True)
        self.ckpt.write_bytes(b"original checkpoint")
        self.config = self.ckpt.with_name("config.json")
        self.config.write_text("{}")
        self.receipts = self.source / "generalist_dev_receipts.json"

    def fixture(self, large=False):
        self.inputs = synthetic_inputs(large)
        custodian, _, report = reserve_generalist_inputs(
            load_exposure_index(), **self.inputs
        )
        names = [f"pack{k}:single_{p}" for k in range(8) for p in PILLARS]
        self.dev = {
            "config": asdict(GeneralistConfig(n_boot=2)),
            "test_reservation": report,
            "test_opened": False,
            "freeze": {
                "frozen_candidate": DECODER,
                "frozen_setting": {"scale": 1.0},
                "test_opened_during_selection": False,
                "decoder_code": [1.0],
                "hull_weights": [1.0],
                "merge_settings": {method: {} for method in MERGE_METHODS},
                "probe_controls": {"shuffle": {"code": [2]}, "flat": {"code": [3]}},
            },
            "gate0": {
                "passed": False,
                "per_member": {n: {"tau": 0.01, "passed": False} for n in names},
            },
            "bank_members": names,
            "calibration_counts_by_member": {"single": 32},
            "bank_ledgers": {n: {"optimizer_steps": 40} for n in names},
            "mt_lora_ledger": {"supervised_tokens": 128},
            "mt_parity": {"data_matched_parity": True},
        }
        sha = write_json_atomic(self.receipts, self.dev)
        if large:
            record_opened_items(
                self.ledger.parent,
                [{"item_id": "lcb:prior", "stem": "coding sample 191"}],
                run_label="a" * 64,
            )
        record_opened_items(
            self.ledger.parent, custodian.reservation, run_label=sha
        )
        self.pins = replay.SourcePins(
            sha, sha256_file(self.ledger), sha256_file(self.ckpt),
            sha256_file(self.config), self.ckpt.stat().st_size,
        )
        self.inputs_mock = self.stack.enter_context(
            patch.object(replay, "load_generalist_inputs", return_value=self.inputs)
        )

    def witness(self):
        return replay.verify_generalist_resume_rehydration(
            self.root, "source", pins=self.pins
        )

    def run_job(self):
        return resume.resume_generalist_job(
            self.root, "result", "source", pins=self.pins, on_commit=self.commit
        )

    def test_exact_order_and_retention(self):
        self.fixture(large=True)
        witness = self.witness()
        self.assertEqual(witness["ordered_ids_matched"], 788)
        self.assertEqual(witness["ordered_stems_matched"], 788)
        self.assertEqual(witness["n_verified"], 434)
        self.assertEqual(witness["verified_by_pillar"], replay.VERIFIED_COUNTS)
        self.assertEqual(witness["n_dropped"], 20)
        call = self.inputs_mock.call_args
        self.assertEqual(call.args[3], {
            "item_ids": ["lcb:prior"], "texts": ["coding sample 191"],
            "opened_runs": ["a" * 64],
        })
        self.assertTrue(call.kwargs["read_only"])
        self.assertEqual(call.kwargs["lcb_revision"], replay.LCB_REVISION)
        self.assertEqual(sha256_file(self.ledger), self.pins.opened_ledger_sha256)

    def test_reject_ledger_drift_even_with_updated_digest(self):
        self.fixture(large=True)
        original = self.ledger.read_bytes()
        for field in ("item_ids", "texts", "opened_runs"):
            with self.subTest(field=field):
                data = json.loads(original)
                values = data[field]
                if field == "opened_runs":
                    values.append(values[-1])
                else:
                    values[-1], values[-2] = values[-2], values[-1]
                sha = write_json_atomic(self.ledger, data)
                self.pins = replace(self.pins, opened_ledger_sha256=sha)
                with self.assertRaises(ValueError):
                    self.witness()

    def test_reject_one_changed_stem_or_id(self):
        self.fixture(large=True)
        row = self.inputs["lcb_items"][0]
        for key in ("question", "item_id"):
            original = row[key]
            row[key] = "replacement"
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.witness()
            row[key] = original

    def test_binding_drift_despite_matching_aggregates(self):
        self.fixture()
        cust, public, report = reserve_generalist_inputs(
            load_exposure_index(), **self.inputs
        )
        for key, value in (("cluster_id", "other"), ("scorer_kind", "exact_answer"),
                           ("verified", False)):
            with (
                self.subTest(key=key),
                patch.dict(cust.reservation[0], {key: value}),
                patch.object(replay, "reserve_generalist_inputs",
                             return_value=(cust, public, report)),
                self.assertRaisesRegex(ValueError, key.split("_kind")[0]),
            ):
                self.witness()

    def test_pins_and_fresh_directory_before_model_or_inputs(self):
        self.fixture()
        for path in (self.receipts, self.ledger, self.ckpt, self.config):
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + b"!")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "SHA"):
                self.witness()
            path.write_bytes(raw)
        self.ckpt.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "size"):
            self.witness()
        for run_id in ("source", "../source", "", "."):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                resume.resume_generalist_job(
                    self.root, run_id, "source", on_commit=Mock()
                )
        self.out.parent.mkdir()
        with self.assertRaises(FileExistsError):
            resume.resume_generalist_job(
                self.root, "result", "source", on_commit=Mock()
            )
        self.inputs_mock.assert_not_called()

    def fake_training(self):
        self.fixture()
        self.commit = Mock()
        self.model = Mock()
        self.base = Mock()
        self.base.detach.return_value.cpu.return_value.clone.return_value = self.base
        self.model.state_dict.return_value = {"q.weight": self.base}
        self.bank = [
            {"name": n, "weights": (1,), "single_pillar": "coding",
             "factors": {}, "ledger": {"optimizer_steps": 40}}
            for n in self.dev["bank_members"]
        ]
        self.mt = {
            "ledger": {"supervised_tokens": 128},
            "parity": {"data_matched_parity": True},
            "factors": {},
        }
        self.stack.enter_context(patch.multiple(
            resume,
            load_backbone=Mock(
                return_value=(self.model, SimpleNamespace(pad_token_id=0))
            ),
            prepare_generalist_model=Mock(),
            state_covariances=Mock(return_value=({(1,): "sigma"}, {"single": 32})),
            fit_bank=Mock(return_value=self.bank),
            fit_mt_lora=Mock(return_value=self.mt),
            protected_member=Mock(return_value={}),
        ))
        self.freeze = self.stack.enter_context(
            patch("muat.generalist_runner.freeze_on_dev", side_effect=AssertionError)
        )

    def test_comparator_drift_prevents_generation(self):
        self.fake_training()
        self.bank[0]["ledger"]["optimizer_steps"] += 1
        with (
            patch.object(resume, "run_confirmatory") as generate,
            self.assertRaisesRegex(ValueError, "bank_ledgers"),
        ):
            self.run_job()
        generate.assert_not_called()
        self.freeze.assert_not_called()

    def test_rebuilt_evidence_must_match(self):
        self.fake_training()
        source = replay.rehydrate(self.root, "source", pins=self.pins)
        for key in (
            "calibration_counts_by_member", "bank_members",
            "mt_lora_ledger", "mt_parity",
        ):
            with (
                self.subTest(key=key),
                patch.dict(source.dev, {key: None}),
                self.assertRaises(ValueError),
            ):
                tokenizer = SimpleNamespace(pad_token_id=0)
                resume.rebuild_comparators(source, self.model, tokenizer)
        resume.protected_member.assert_not_called()

    def fake_generation(self):
        self.original = SimpleNamespace(dtype="bfloat16")

        def load(handle, *, map_location, weights_only):
            self.assertEqual(Path(handle.name), self.ckpt)
            self.assertEqual(map_location, "cpu")
            self.assertTrue(weights_only)
            self.original.data = handle.read()
            return self.state

        self.state = {"q.weight": self.original}
        self.torch = SimpleNamespace(
            bfloat16="bfloat16", equal=Mock(return_value=True),
            load=Mock(side_effect=load),
        )
        session = Mock(stats={"n_cap_hits": 0})

        def generate(prompts):
            self.assertIs(self.model.load_state_dict.call_args.args[0], self.state)
            return ["7"] * len(prompts)

        session.generate_texts.side_effect = generate
        backend = SimpleNamespace(HFPeftSession=Mock(return_value=session))
        self.stack.enter_context(patch.dict(sys.modules, {
            "torch": self.torch, "muat.hf_fishfarm_backend": backend,
        }))
        self.stack.enter_context(patch.object(resume, "materialize_bf16_weights"))

        def comparator(*args, ckpt_path, items, **kwargs):
            self.assertNotEqual(ckpt_path, self.ckpt)
            self.assertEqual(self.model.load_state_dict.call_args.args[0],
                             {"q.weight": self.base})
            ckpt_path.write_bytes(b"comparator")
            return {"texts": ["0"] * len(items), "cap_hits": 0}

        self.stack.enter_context(patch.multiple(
            panel,
            materialize_and_generate=Mock(side_effect=comparator),
            combination_dense=Mock(return_value={"q": Mock()}),
            hull_dense=Mock(), member_dense=Mock(), merge_dense=Mock(),
            rouge_l_diagnostic=Mock(return_value=0.0),
        ))
        self.session = session

    def test_direct_candidate_and_grading_after_last_arm(self):
        self.fake_training()
        self.fake_generation()
        generations = self.out / "arm_generations"
        scores = panel._score_arms

        def grade(*args):
            self.assertEqual(len(list(generations.glob("*.json"))), 42)
            self.assertGreaterEqual(self.commit.call_count, 15)
            return scores(*args)

        with patch.object(panel, "_score_arms", side_effect=grade):
            result = self.run_job()
        self.freeze.assert_not_called()
        self.torch.load.assert_called_once()
        self.assertEqual(self.original.data, self.ckpt.read_bytes())
        self.assertEqual(sha256_file(self.ledger), self.pins.opened_ledger_sha256)
        self.assertEqual(sha256_file(self.receipts), self.pins.dev_receipts_sha256)
        self.assertFalse((self.out / "generalist_checkpoint").exists())
        self.assertEqual(
            result["evaluated_candidate_checkpoint_paths"], [str(self.ckpt)]
        )
        self.assertEqual(result["iut"]["candidate_macro"], 1.0)
        self.assertEqual(len(result["iut_comparators"]), 39)
        self.assertEqual(len(resume.protected_member.call_args_list), 32)
        resume.protected_member.assert_called_with({}, "sigma", 0.01, 2.0)
        for name in ("generalist_confirmatory.json", "train_generalist_summary.json"):
            doc = json.loads((self.out / name).read_text())
            self.assertIs(doc["gate0_passed"], False)
            disclosure = doc["provenance_disclosure"]
            self.assertIs(disclosure["gate0_passed"], False)
            self.assertEqual(disclosure["disconnect_utc"], "02:54:03Z")
            self.assertIn("Zero prior", disclosure["exposure"])
            for key, value in asdict(self.pins).items():
                self.assertEqual(disclosure[key], value)

    def test_candidate_restored_on_generation_error(self):
        self.fake_training()
        self.fake_generation()
        self.session.generate_texts.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_job()
        self.model.load_state_dict.assert_called_with(
            {"q.weight": self.base}, strict=True
        )

    def test_code_witness_blocks_generation(self):
        self.fake_training()
        self.fake_generation()
        self.torch.equal.return_value = False
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            self.run_job()
        self.session.generate_texts.assert_not_called()

    def test_checkpoint_reverified_after_training(self):
        self.fake_training()
        self.fake_generation()
        def change_checkpoint(*args):
            self.ckpt.write_bytes(b"x" * self.pins.model_bytes)
            return self.mt

        resume.fit_mt_lora.side_effect = change_checkpoint
        with self.assertRaisesRegex(ValueError, "model SHA-256"):
            self.run_job()
        self.torch.load.assert_not_called()

    def test_runner_resources(self):
        info = verify_runner_ast()
        self.assertTrue(info["retries_all_zero"])
        self.assertEqual(info["timeouts"]["run_train_generalist_remote"], 10800)
        self.assertEqual(info["timeouts"]["run_resume_generalist_remote"], 12600)
