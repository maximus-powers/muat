import ast
import json
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import security
from app import inspect_condition, load_atlas, local_command, viewer_family_map


class SpaceTests(unittest.TestCase):
    def test_repo(self):
        for invalid in (
            "x", "a/../b", "a/-b", "a/b.git", "a/b%2Fc", "a/b\n", "a/b?x",
            "x@a/b", "a/$HOME", "file:///abc", "a/b;id", "x/é", "a/b--c",
        ):
            with self.subTest(repo=invalid), self.assertRaises(ValueError):
                local_command(invalid)
        self.assertTrue(local_command("Qwen/Qwen2.5-7B").endswith("Qwen/Qwen2.5-7B"))

    def test_response(self):
        data = {"bank": security.BANK, "byte_nll": [[1, 2, 3, 4] for _ in range(128)]}
        raw = json.dumps(data).encode()
        self.assertEqual(len(security.validate_response(raw)), 128)
        for bad in (True, None, -1, 1e7, float("nan"), float("inf"), "0"):
            data["byte_nll"][0][0] = bad
            with self.assertRaises(ValueError):
                security.validate_response(json.dumps(data).encode())
        for bad in (b"{}", b"[]" * 50000, b'{"bank":1,"bank":2}'):
            with self.assertRaises(ValueError):
                security.validate_response(bad)

    def test_header(self):
        def inspect(size):
            raw = json.dumps({
                "layer": {
                    "dtype": "F32", "shape": [size], "data_offsets": [0, size * 4]
                }
            }).encode()
            with patch.object(
                security, "_read", side_effect=[struct.pack("<Q", len(raw)), raw]
            ) as reader:
                result = security.inspect_header("file")
                self.assertEqual(reader.call_args.args, ("file", len(raw), 8))
                return result

        self.assertEqual(inspect(3), (3, {"layer"}))
        with self.assertRaises(ValueError):
            inspect(4_000_000_001)
        with (
            patch.object(security, "_read", return_value=struct.pack("<Q", 2**63)),
            self.assertRaises(ValueError),
        ):
            security.inspect_header("file")

    def test_config(self):
        config = {
            "model_type": "llama", "architectures": ["LlamaForCausalLM"],
            "hidden_size": 2048, "num_hidden_layers": 12, "vocab_size": 32000,
            "num_attention_heads": 16, "intermediate_size": 8192,
            "max_position_embeddings": 2048,
        }
        security.check_config(config)
        for change in ({"auto_map": {}}, {"model_type": "other"}, {"vocab_size": 0}):
            with self.assertRaises(ValueError):
                security.check_config({**config, **change})

    def test_safe_loads(self):
        root = Path(security.__file__).parent
        for file in root.glob("*.py"):
            for node in ast.walk(ast.parse(file.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                name = ast.unparse(node.func)
                self.assertNotIn(name, {"eval", "exec", "pickle.load", "torch.load"})
                if name.endswith(".from_pretrained"):
                    opts = {k.arg: ast.unparse(k.value) for k in node.keywords}
                    self.assertEqual(opts["trust_remote_code"], "False")
                    self.assertEqual(opts["token"], "False")
                    if "Model" in name:
                        self.assertEqual(opts["use_safetensors"], "True")

    def test_sample(self):
        atlas = load_atlas()
        self.assertEqual(len({m["modality"] for m in atlas["models"]}), 4)

    def test_smollm2_llama_family_lookup_and_cross_filter(self):
        atlas = load_atlas()
        families = viewer_family_map(atlas)
        smol = "HuggingFaceTB--SmolLM2-1.7B-Instruct-llm-bf16"
        llama = "unsloth--Llama-3.2-1B-llm-bf16"
        phi = "microsoft--Phi-3.5-mini-instruct-llm-bf16"
        if smol not in families:
            return
        self.assertEqual(families[smol], "llama")
        self.assertEqual(families[llama], "llama")
        self.assertEqual(families[phi], "phi3_olmo")
        meta, matches = inspect_condition(atlas, smol, True, "All")
        self.assertEqual(meta["family"], "llama")
        self.assertEqual(meta["roster_group"], "phi3_olmo")
        self.assertTrue(all(row[1] != "llama" for row in matches))
        self.assertNotIn(llama, [row[0] for row in matches])
        eligible = [
            r["slug"] for r in atlas["models"]
            if r["slug"] != smol and families[r["slug"]] != families[smol]
        ]
        self.assertNotIn(llama, eligible)
        self.assertIn(phi, eligible)
        eligible_from_llama = [
            r["slug"] for r in atlas["models"]
            if r["slug"] != llama and families[r["slug"]] != families[llama]
        ]
        self.assertNotIn(smol, eligible_from_llama)
        self.assertIn(phi, eligible_from_llama)

    def test_aggregate_parameter_ceiling_and_pinned_ranges(self):
        names = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
        sha = "a" * 40
        info = {
            "sha": sha, "private": False, "gated": False,
            "siblings": [{"rfilename": n} for n in names],
        }
        index = {"weight_map": {"a": names[0], "b": names[1]}}
        raw = [json.dumps(x).encode() for x in (info, {}, index)]
        headers = [(3_000_000_000, {"a"}), (1_000_000_001, {"b"})]
        with (
            patch.object(security, "_read", side_effect=raw),
            patch.object(security, "check_config"),
            patch.object(security, "inspect_header", side_effect=headers) as read,
            self.assertRaises(ValueError),
        ):
            security.inspect_repo("org/model")
        self.assertEqual(len(read.call_args_list), 2)
        self.assertTrue(all(sha in c.args[0] for c in read.call_args_list))
