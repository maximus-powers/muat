"""Independent workers, deterministic resume and the persisted benchmark gate."""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from muat import modal_runner
from muat.probes import SFT_V03_TRAINED_MEDIA
from muat.released_checkpoint import RELEASED_HYPERMOD_SHA256
from muat.runtime import sha256_file, write_json_atomic
from muat.sft_bank import digest, read_manifest, settings
from muat.sft_shards import (
    GATE,
    PARAMETERS,
    SUMMARY,
    finalize,
    select_arms,
    verify_official,
)
from muat.sft_steps import StepCheckpoint, family_tasks, sample_batch

try:
    import torch
except ImportError:
    torch = None


class ShardTests(unittest.TestCase):
    def test_dispatch(self):
        runner = modal_runner
        meta = runner.verify_runner_ast()
        billing = Mock()
        billing.reserve_run.return_value = (None, "")
        with (
            patch.object(runner, "run_train_sft_remote") as worker,
            patch.object(runner, "_load_sibling", return_value=billing),
            patch.object(runner, "verify_runner_ast", return_value=meta),
            patch("builtins.print"),
        ):
            worker.remote.return_value = {}
            runner.main(mode="train-sft", run_id="new", approve_7b=True)
            opts = worker.remote.call_args.kwargs
            for key in (
                "gate_medium",
                "sft_steps",
                "n_descs",
                "lr",
                "warmup_frac",
                "checkpoint_every",
            ):
                self.assertEqual(opts[key], settings("descriptions_only")[key])
            self.assertEqual(opts["arms"], "all")
            runner.main(
                mode="train-sft", run_id="old", approve_7b=True, sft_version="0.2.0"
            )
            self.assertEqual(worker.remote.call_args.kwargs["sft_steps"], 2500)

    def test_roster_and_family_sampling(self):
        self.assertEqual(select_arms("none"), ())
        self.assertEqual(select_arms("all"), SFT_V03_TRAINED_MEDIA)
        self.assertEqual(select_arms("gte,origin", evaluation=True), ("gte", "origin"))
        for invalid in ("gte,gte", "other", "origin", "../gte"):
            with self.assertRaises(ValueError):
                select_arms(invalid)
        tasks = list(range(32))
        groups = {i: i % 9 for i in tasks}
        families = family_tasks({"train": tasks, "groups": groups})
        data = {i: [i] for i in tasks}
        args = families, data, data
        a = sample_batch(random.Random(7), *args)
        self.assertEqual(a, sample_batch(random.Random(7), *args))
        self.assertEqual(a[0], a[1])
        self.assertEqual(len({groups[i] for i in a[0]}), 8)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = settings("descriptions_only", seed=42)
        tasks = list("abcde")
        self.split = {"dev": tasks, "groups": {t: t for t in tasks}}
        baseline = [[1] * 5] * 5
        origin = self.root / "bank/origin_dev.json"
        checksum = write_json_atomic(origin, {"task_nll": baseline})
        self.manifest = {
            "config": self.config,
            "sha256": {origin.name: checksum},
            "config_sha256": digest([self.config, self.split]),
        }
        self.official = self.root / "official.json"
        self.release = {
            "mode": "eval-published",
            "backend": "vllm",
            "eval_limit": 0,
            "reproduction_label": "Exact Upstream Repro",
            "released_t2l": {"openbookqa": 74.4},
            "checkpoint_sha256": RELEASED_HYPERMOD_SHA256,
        }
        write_json_atomic(self.official, self.release)
        for name in SFT_V03_TRAINED_MEDIA:
            folder = self.root / "arms" / name
            folder.mkdir(parents=True)
            path = folder / "hypermod.pt"
            path.write_text(name)
            losses = baseline
            if name == "muat_probes":
                losses = [[int(i != j) for j in tasks] for i in tasks]
            write_json_atomic(
                folder / "dev_eval.json",
                {
                    "identity": digest([digest(self.manifest), name]),
                    "task_nll": losses,
                    "diversity": {"mean_cosine": 0.25, "min_norm": 1.0},
                    "training_stats": {"trainable_params": PARAMETERS},
                    "hypermod_sha256": sha256_file(path),
                },
            )
        self.commits = []
        self.score = Mock(return_value={})

    def finish(self, **opts):
        def commit():
            summary = json.loads((self.root / SUMMARY).read_text())
            self.assertEqual(summary["receipts_sha256"], sha256_file(self.root / GATE))
            self.commits.append(summary["benchmarks_opened"])

        return finalize(
            self.root,
            self.manifest,
            self.split,
            eval_benchmarks=True,
            stop_before_benchmarks=opts.get("stop", False),
            official_repro_receipt=self.official,
            benchmarks="openbookqa,piqa",
            eval_arms=opts.get("arms", "all"),
            descs_per_benchmark=3,
            on_commit=commit,
            score=self.score,
        )

    def test_gate_before_scoring_and_tamper(self):
        self.assertTrue(self.finish(stop=True)["gate_passed"])
        self.assertEqual(self.commits, [False])
        self.score.assert_not_called()
        self.finish(arms="gte,origin")
        self.assertEqual(self.commits, [False, True])
        self.assertEqual(self.score.call_args.args[3], ("gte", "origin"))
        self.assertEqual(self.score.call_args.args[4], "openbookqa,piqa")
        (self.root / GATE).write_text("{}")
        with self.assertRaises(ValueError):
            self.finish()
        self.score.assert_called_once()

    def test_failed_gate_stays_closed(self):
        path = self.root / "arms/muat_probes/dev_eval.json"
        doc = json.loads(path.read_text())
        doc["diversity"]["mean_cosine"] = 0.995
        write_json_atomic(path, doc)
        self.assertFalse(self.finish()["gate_passed"])
        self.score.assert_not_called()

    def test_incomplete_or_changed_arms(self):
        with self.assertRaises(ValueError):
            self.finish(arms="gte")
        (self.root / "arms/gte/hypermod.pt").write_text("changed")
        with self.assertRaises(ValueError):
            self.finish()
        self.score.assert_not_called()

    def test_multi_receipt(self):
        self.release["released_t2l"]["piqa"] = 75.0
        write_json_atomic(self.official, self.release)
        self.assertEqual(verify_official(self.official), sha256_file(self.official))
        self.release["backend"] = "hf_peft"
        write_json_atomic(self.official, self.release)
        with self.assertRaises(ValueError):
            self.finish()
        self.score.assert_not_called()

    def test_bank_config_mismatch(self):
        bank = self.root / "bank"
        write_json_atomic(bank / "conditioning_manifest.json", self.manifest)
        for key in ("n_descs", "seed", "regime"):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                read_manifest(bank, self.split, {**self.config, key: 99})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            read_manifest(bank, {}, self.config)


@unittest.skipIf(torch is None, "requires PyTorch")
class AdapterTests(unittest.TestCase):
    def test_scoring_shard_reuses_verified_scores(self):
        from muat.sft_benchmarks import _benchmarks

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checksum = write_json_atomic(root / GATE, {"gate_passed": True})
            args = (
                root,
                {"backbone_revision": "rev"},
                {},
                ("origin",),
                "openbookqa,piqa",
                3,
                checksum,
                Mock(),
            )
            engine = Mock()
            engine.eval.return_value = {"result": Mock(aggregate_metrics={"acc": 0.5})}
            with (
                patch.dict("sys.modules", {"vllm": Mock(__version__="0.5.4")}),
                patch("muat.sft_benchmarks.tokenizers", return_value=(None, Mock())),
                patch("muat.sft_benchmarks.load_sakana_vllm_eval", return_value=engine),
                patch("muat.sft_benchmarks.free_cuda"),
            ):
                expected = {"origin": {"openbookqa": 50.0, "piqa": 50.0}}
                self.assertEqual(_benchmarks(*args), expected)
                self.assertEqual(_benchmarks(*args), expected)
                self.assertEqual(engine.eval.call_count, 2)
                write_json_atomic(root / GATE, {"gate_passed": False})
                with self.assertRaises(ValueError):
                    _benchmarks(*args)

    def test_support_bank_and_last_layer(self):
        from contextlib import nullcontext

        from muat.sft_bank import (
            INPUTS,
            build_bank,
            load_artifact,
            probe_features,
            shared_spans,
            unpack,
        )
        from t2l_tiny import build_tokenizer
        from weight_decoding import extract_behavioral_probe_features

        tasks = list("abcd")
        tok = build_tokenizer(tasks)
        split = {
            "train": tasks[:2],
            "dev": tasks[2:],
            "groups": {t: t for t in tasks},
        }
        cfg = settings("support_examples", seed=42)
        texts = {t: [t] * (4 if t in split["train"] else 1) for t in tasks}
        support = {t: {"stem": "B", "answer": "A"} for t in tasks}
        spans, full = shared_spans(texts, support, (tok, tok))

        class Model:
            config = Mock(hidden_size=3)
            disable_adapter = nullcontext

            def __call__(self, input_ids, **kwargs):
                h = input_ids.float().cumsum(1).unsqueeze(-1)
                values = torch.cat([h, h.sin(), h.cos()], dim=-1)
                return Mock(
                    hidden_states=[values] * 16,
                    logits=h * torch.linspace(-0.1, 0.1, len(tok)),
                )

        model = Model()
        raw, audit = probe_features(model, tok, spans, cfg)
        self.assertTrue(audit["matched"])
        self.assertEqual(audit["n_passes"], 100)
        direct, _ = extract_behavioral_probe_features(
            model,
            tok,
            texts["a"],
            probe_mode="v02_lastlayer",
            support_examples=[support["a"]] * 4,
        )
        torch.testing.assert_close(raw["muat_probes_lastlayer"]["a"], direct)
        examples = {t: [{"prompt": t, "answer": "B"}] for t in tasks}
        gte = {t: torch.randn(len(texts[t]), 1024) for t in tasks}
        with (
            TemporaryDirectory() as tmp,
            patch("huggingface_hub.HfApi.model_info", return_value=Mock(sha="a" * 40)),
            patch("muat.sft_bank.tokenizers", return_value=(tok, tok)),
            patch("muat.sft_bank.load_rows"),
            patch("muat.sft_bank.partition", return_value=(examples, support)),
            patch(
                "muat.sft_bank.load_task_descriptions",
                side_effect=lambda names, **kw: {t: texts[t] for t in names},
            ),
            patch("muat.sft_bank.gte_embeddings", return_value=gte) as embed,
            patch("muat.sft_bank.backbone", return_value=model),
            patch("muat.sft_bank.dev_scores", return_value=([[1, 1], [1, 1]], {})),
        ):
            bank = Path(tmp) / "bank"
            write_json_atomic(bank / "dataset_revisions.json", {})
            commit = Mock()
            manifest = build_bank(bank, Path(tmp), split, {}, cfg, commit)
            commit.assert_called_once()
            self.assertEqual(embed.call_args.args[0], full)
            self.assertEqual(read_manifest(bank, split, cfg), manifest)
            data = load_artifact(bank, manifest, INPUTS)
            self.assertEqual(set(unpack(data["examples"])), set(tasks))
            self.assertEqual(set(data["conditioning"]), set(SFT_V03_TRAINED_MEDIA))
            for rows in data["conditioning"].values():
                self.assertEqual(rows["a"].shape, (4, 1024))
                self.assertEqual(rows["c"].shape, (1, 1024))
            (bank / INPUTS).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_artifact(bank, manifest, INPUTS)

    def test_resume_and_generated_forward(self):
        from muat.recon_runner import _save_generated_lora, lora_scale
        from muat.recon_training import generate_lora_from_embedding
        from muat.runtime import install_optional_import_stubs, setup_import_paths
        from muat.sft_bank import peft_config
        from muat.sft_data import encode_response
        from muat.sft_training import MODULES, train_medium
        from peft import PeftModel, set_peft_model_state_dict
        from t2l_tiny import build_model, build_tokenizer

        setup_import_paths()
        install_optional_import_stubs()
        from hyper_llm_modulator.hooks import remove_hook_handles_
        from hyper_llm_modulator.sft_trainer import generate_and_hook_delta_w

        tasks = list("abcdefgh")
        split = {"train": tasks, "groups": {t: t for t in tasks}}
        tok = build_tokenizer(tasks)
        model = PeftModel(build_model(tok), peft_config()).eval()
        self.assertEqual(lora_scale(model), 2.0)
        examples = {t: [encode_response(tok, t, "A")] for t in tasks}
        inputs = {t: torch.randn(4, 1024) for t in tasks}

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "hypermod.pt"
            args = model, tasks, examples, inputs
            opts = dict(steps=3, seed=42, split=split, path=path)
            full, stats = train_medium(*args, **opts)
            interrupted = Mock(side_effect=InterruptedError)
            ckpt = StepCheckpoint(folder, "test", 1, interrupted)
            with self.assertRaises(InterruptedError):
                train_medium(*args, checkpoint=ckpt, **opts)
            ckpt.on_commit = Mock()
            restored, actual = train_medium(*args, checkpoint=ckpt, **opts)
            self.assertEqual(stats, actual)
            for name, tensor in full.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.state_dict()[name]))
            self.assertEqual(restored.scaling, 2.0)
            emb = inputs["a"][:1]
            depth = model.config.num_hidden_layers
            sd = generate_lora_from_embedding(restored, emb, depth)
            _save_generated_lora(restored, sd, folder)
            cfg = json.loads((folder / "adapter_config.json").read_text())
            self.assertFalse(cfg["use_rslora"])
            self.assertEqual(cfg["lora_alpha"] / cfg["r"], 2.0)
            ids = torch.tensor([examples["a"][0]["input_ids"]])
            with torch.no_grad():
                base = model(input_ids=ids).logits
                encoded = restored.encode_task_embedding(emb)["encoded_task_emb"]
                _, handles = generate_and_hook_delta_w(
                    list(MODULES),
                    0.0,
                    model,
                    torch.arange(depth),
                    restored,
                    encoded,
                    1,
                    False,
                )
                try:
                    hooked = model(input_ids=ids).logits
                finally:
                    remove_hook_handles_(handles)
                set_peft_model_state_dict(model, sd)
                loaded = model(input_ids=ids).logits
                self.assertFalse(torch.equal(loaded, base))
                torch.testing.assert_close(hooked, loaded, atol=1e-5, rtol=1e-5)
