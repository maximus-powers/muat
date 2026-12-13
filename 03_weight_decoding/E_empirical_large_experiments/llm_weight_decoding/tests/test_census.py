"""Census verification logic (standard library only)."""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

from llm_weight_decoding import census
from llm_weight_decoding.qwen2_spec import (
    classify_format,
    linear_shape,
    trunk_bias_entries,
    trunk_linear_entries,
    trunk_norm_entries,
    verify_dense_trunk,
)

CENSUS_PATH = Path(__file__).resolve().parents[1] / "qwen2p5_1p5b_models.json"


def _dense_header(dtype: str = "BF16") -> dict[str, dict]:
    tensors = {}
    for entries in (trunk_linear_entries(), trunk_norm_entries(), trunk_bias_entries()):
        for name, _layer, _role, shape in entries:
            tensors[name] = {"dtype": dtype, "shape": list(shape)}
    tensors["model.embed_tokens.weight"] = {"dtype": dtype, "shape": [151936, 1536]}
    return tensors


def test_trunk_inventory_counts() -> None:
    assert len(trunk_linear_entries()) == 196
    assert len(trunk_norm_entries()) == 57
    assert len(trunk_bias_entries()) == 84


def test_linear_shapes_match_qwen2p5_1p5b() -> None:
    assert linear_shape("q") == [1536, 1536]
    assert linear_shape("k") == [256, 1536]
    assert linear_shape("gate") == [8960, 1536]
    assert linear_shape("down") == [1536, 8960]


def test_dense_header_is_accepted() -> None:
    rep = verify_dense_trunk(_dense_header())
    assert rep["failures"] == []
    assert rep["trunk_dtype"] == "BF16"
    assert (rep["n_linear_matrices"], rep["n_rmsnorm_vectors"]) == (196, 57)


def test_lora_tensors_are_rejected() -> None:
    hdr = _dense_header()
    hdr["model.layers.0.self_attn.q_proj.lora_A.weight"] = {
        "dtype": "BF16", "shape": [16, 1536]}
    fails = verify_dense_trunk(hdr)["failures"]
    assert any(f.startswith("adapter_or_quant") for f in fails)


def test_quantized_tensors_are_rejected() -> None:
    hdr = _dense_header()
    hdr["model.layers.0.mlp.up_proj.weight"] = {"dtype": "U32", "shape": [8960, 192]}
    hdr["model.layers.0.mlp.up_proj.scales"] = {"dtype": "F16", "shape": [8960, 24]}
    fails = verify_dense_trunk(hdr)["failures"]
    assert any(f.startswith("non_dense_dtypes") for f in fails)
    assert any(f.startswith("adapter_or_quant") for f in fails)


def test_missing_and_misshaped_tensors_are_rejected() -> None:
    hdr = _dense_header()
    del hdr["model.norm.weight"]
    hdr["model.layers.3.mlp.down_proj.weight"]["shape"] = [1536, 4096]
    fails = verify_dense_trunk(hdr)["failures"]
    assert "missing:model.norm.weight" in fails
    assert any(f.startswith("shape:model.layers.3.mlp.down_proj") for f in fails)


def test_mixed_trunk_dtypes_are_rejected() -> None:
    hdr = _dense_header()
    hdr["model.layers.5.self_attn.o_proj.weight"]["dtype"] = "F32"
    fails = verify_dense_trunk(hdr)["failures"]
    assert any(f.startswith("mixed_trunk_dtypes") for f in fails)


def test_parse_safetensors_header_roundtrip() -> None:
    body = json.dumps({
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
    }).encode()
    blob = struct.pack("<Q", len(body)) + body
    parsed = census.parse_safetensors_header(blob)
    assert parsed == {"a": {"dtype": "BF16", "shape": [2, 3]}}


def test_classify_format_cases() -> None:
    chatml = "{% for m in messages %}<|im_start|>{{ m }}<|im_end|>{% endfor %}"
    def fmt(repo: str, tags: list[str], template: str, eos: str) -> str:
        return classify_format(repo, tags, template, eos, set())[0]

    assert fmt("a/b", [], chatml, "<|im_end|>") == "chat_instruct_compatible"
    assert fmt("a/b", [], chatml, "<|endoftext|>") == "base_completion"
    assert fmt("a/b", [], chatml + "<think>", "<|im_end|>") == "long_cot_think_tagged"
    assert fmt("nvidia/OpenReasoning-X", [], chatml, "<|im_end|>") == (
        "long_cot_think_tagged")
    tags = ["dataset:AI-MO/NuminaMath-CoT"]
    assert fmt("a/b", tags, chatml, "<|im_end|>") == "chat_instruct_compatible"


def _rec(rid: str, fmt: str, sha: str, official: bool = False) -> dict:
    return {"repo_id": rid, "admitted": True, "interface_format": fmt,
            "file_sha256": {"model.safetensors": sha}, "official": official}


def test_dedup_and_caps() -> None:
    recs = [
        _rec("Qwen/A", "chat_instruct_compatible", "s0", official=True),
        _rec("x/clone", "chat_instruct_compatible", "s0"),
        *[_rec(f"ns/m{i}", "chat_instruct_compatible", f"n{i}") for i in range(6)],
        *[_rec(f"b{i}/m", "base_completion", f"b{i}") for i in range(3)],
    ]
    census.dedup_and_select(recs, max_total=45, max_quarantined=2)
    kept = {r["repo_id"] for r in recs if r["admitted"]}
    assert "x/clone" not in kept and recs[1]["duplicate_of"] == "Qwen/A"
    assert sum(r.startswith("ns/") for r in kept) == census.MAX_PER_NAMESPACE
    assert sum(r.startswith("b") for r in kept) == 2


def test_committed_census_is_valid() -> None:
    doc = json.loads(CENSUS_PATH.read_text())
    rep = census.verify_census_document(doc)
    assert 24 <= rep["n_admitted"] <= 45
    assert rep["by_format"]["chat_instruct_compatible"] >= 24
    assert doc["admitted"][0]["repo_id"] == census.ANCHOR_REPO


def test_census_verifier_rejects_bad_sha() -> None:
    doc = copy.deepcopy(json.loads(CENSUS_PATH.read_text()))
    doc["admitted"][3]["commit_sha"] = "main"
    try:
        census.verify_census_document(doc)
    except ValueError as exc:
        assert "commit sha" in str(exc)
    else:
        raise AssertionError("bad sha accepted")


class _FakeClient:
    def __init__(self, rows: dict[str, list[dict]]) -> None:
        self.rows = rows

    def get_json(self, url: str) -> list[dict]:
        if "Instruct" in url:
            return self.rows["Qwen/Qwen2.5-1.5B-Instruct"]
        return self.rows["Qwen/Qwen2.5-1.5B"]


def test_candidate_order_officials_then_downloads() -> None:
    rows = {
        "Qwen/Qwen2.5-1.5B-Instruct": [{"id": "u/low", "downloads": 1},
                                       {"id": "u/high", "downloads": 9}],
        "Qwen/Qwen2.5-1.5B": [{"id": "Qwen/Qwen2.5-1.5B-Instruct", "downloads": 99},
                              {"id": "u/mid", "downloads": 5}],
    }
    order = [c["repo_id"] for c in census.list_candidates(_FakeClient(rows), 10)]
    assert order[: len(census.OFFICIAL_REPOS)] == list(census.OFFICIAL_REPOS)
    assert order[len(census.OFFICIAL_REPOS):] == ["u/high", "u/mid", "u/low"]


def test_snapshot_files_are_exact_root_paths() -> None:
    doc = json.loads(CENSUS_PATH.read_text())
    for rec in doc["admitted"]:
        files = census.snapshot_files(rec)
        assert all("/" not in f and "*" not in f for f in files), rec["repo_id"]
        assert set(rec["safetensors_files"]) <= set(files)
        assert {"config.json", "tokenizer.json", "tokenizer_config.json"} <= set(files)
    bad = {"repo_id": "x/y", "safetensors_files": ["checkpoint-9/model.safetensors"]}
    try:
        census.snapshot_files(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("nested shard accepted")


def test_root_shard_files_never_descend_and_follow_index(tmp_path=None) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "checkpoint-5").mkdir()
        (root / "checkpoint-5" / "model.safetensors").write_bytes(b"x")
        (root / "adapter").mkdir()
        (root / "adapter" / "adapter_model.safetensors").write_bytes(b"x")
        (root / "model.safetensors").write_bytes(b"x")
        assert [p.name for p in census.root_shard_files(root)] == ["model.safetensors"]
        (root / "model.safetensors").unlink()
        for k in (1, 2):
            (root / f"model-0000{k}-of-00002.safetensors").write_bytes(b"x")
        (root / "stray.safetensors").write_bytes(b"x")
        index = {"weight_map": {"a": "model-00001-of-00002.safetensors",
                                "b": "model-00002-of-00002.safetensors"}}
        (root / census.SAFETENSORS_INDEX).write_text(json.dumps(index))
        names = [p.name for p in census.root_shard_files(root)]
        assert names == ["model-00001-of-00002.safetensors",
                         "model-00002-of-00002.safetensors"]
        index["weight_map"]["c"] = "checkpoint-5/model.safetensors"
        (root / census.SAFETENSORS_INDEX).write_text(json.dumps(index))
        try:
            census.root_shard_files(root)
        except ValueError:
            pass
        else:
            raise AssertionError("nested index entry accepted")
