"""Anonymous allowlisted reads. No repository code or deserialized Python objects."""

from __future__ import annotations

import json
import math
import re
import struct
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

BANK = "yoneda_rosetta_v1"
MAX_PARAMS = 4_000_000_000
LIMIT = 1024 * 1024
ARCHITECTURES = {
    "llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM",
    "gemma2": "Gemma2ForCausalLM", "mistral": "MistralForCausalLM",
    "phi3": "Phi3ForCausalLM", "gpt_neox": "GPTNeoXForCausalLM",
}
WEIGHT = re.compile(r"model(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors")
PART = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,93}[A-Za-z0-9_])?"


def validate_repo_id(repo: str) -> str:
    if (
        not isinstance(repo, str) or len(repo) > 96
        or not re.fullmatch(f"{PART}/{PART}", repo)
        or ".." in repo or "--" in repo or repo.endswith(".git")
    ):
        raise ValueError("Use a public owner/model identifier")
    return repo


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Repeated JSON field")
        result[key] = value
    return result


def _json(raw: bytes):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)


def validate_response(raw: bytes) -> list[list[float]]:
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 65536:
        raise ValueError("Expected a small JSON response")
    data = _json(raw)
    if not isinstance(data, dict) or set(data) != {"bank", "byte_nll"}:
        raise ValueError("Invalid response fields")
    rows = data["byte_nll"]
    if data["bank"] != BANK or not isinstance(rows, list) or len(rows) != 128:
        raise ValueError("Expected 128 diagnostic rows from this bank")
    for row in rows:
        if not isinstance(row, list) or len(row) != 4 or not all(
            type(v) in (int, float) and 0 <= v <= 10000 and math.isfinite(v)
            for v in row
        ):
            raise ValueError("Invalid byte loss")
    return rows


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ""
        if (
            target.scheme != "https" or target.username
            or target.port not in (443, None)
            or not (
                host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co"))
            )
        ):
            raise ValueError("Unexpected download host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read(path: str, limit: int = LIMIT, start: int | None = None) -> bytes:
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + limit - 1}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Redirect())
    request = urllib.request.Request("https://huggingface.co/" + path, headers=headers)
    with opener.open(request, timeout=15) as stream:
        if start is not None:
            expected = f"bytes {start}-{start + limit - 1}/"
            if stream.status != 206 or not stream.headers.get(
                "Content-Range", ""
            ).startswith(expected):
                raise ValueError("Range response required")
        raw = stream.read(limit + 1)
    if len(raw) > limit or (start is not None and len(raw) != limit):
        raise ValueError("Unexpected response length")
    return raw


def inspect_header(path: str) -> tuple[int, set[str]]:
    size = struct.unpack("<Q", _read(path, 8, 0))[0]
    if not 2 <= size <= 8 * LIMIT:
        raise ValueError("Invalid SafeTensors header length")
    header = _json(_read(path, size, 8))
    header.pop("__metadata__", None)
    total = 0
    ranges = []
    for spec in header.values():
        dims = spec["shape"]
        if not isinstance(dims, list) or len(dims) > 4 or not all(
            type(d) is int and 0 < d <= MAX_PARAMS for d in dims
        ):
            raise ValueError("Invalid tensor dimensions")
        count = math.prod(dims)
        total += count
        width = {"F32": 4, "F16": 2, "BF16": 2}.get(spec["dtype"])
        a, b = spec["data_offsets"]
        if (
            not width or type(a) is not int or type(b) is not int
            or b - a != count * width
        ):
            raise ValueError("Invalid tensor storage")
        ranges.append((a, b))
    end = 0
    for a, b in sorted(ranges):
        if a != end:
            raise ValueError("Noncontiguous tensor storage")
        end = b
    if not 0 < total <= MAX_PARAMS:
        raise ValueError("Live limit is four billion parameters")
    return total, set(header)


def check_config(config: dict) -> None:
    arch = ARCHITECTURES.get(config.get("model_type"))
    if not arch or config.get("architectures") != [arch] or any(
        k in config for k in ("auto_map", "quantization_config", "custom_pipelines")
    ):
        raise ValueError("Only native dense causal architectures are eligible")
    bounds = {
        "hidden_size": 8192, "num_hidden_layers": 64, "vocab_size": 300000,
        "intermediate_size": 32768, "num_attention_heads": 128,
        "max_position_embeddings": 262144,
    }
    for key, limit in bounds.items():
        value = config.get(key)
        if type(value) is not int or not 0 < value <= limit:
            raise ValueError("Unsupported model dimensions")
    for key, limit in (("head_dim", 512), ("num_key_value_heads", 128)):
        value = config.get(key, 1)
        if type(value) is not int or not 0 < value <= limit:
            raise ValueError("Unsupported attention dimensions")


@dataclass(frozen=True)
class Approved:
    repo: str
    revision: str
    parameters: int
    config: dict
    weights: tuple[str, ...]


def inspect_repo(repo: str) -> Approved:
    repo = validate_repo_id(repo)
    info = _json(_read("api/models/" + repo))
    sha = info["sha"]
    if info["private"] or info["gated"] or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Public immutable revision required")
    path = f"{repo}/resolve/{sha}/"
    config = _json(_read(path + "config.json"))
    check_config(config)
    names = {s["rfilename"] for s in info["siblings"]}
    weights = tuple(sorted(n for n in names if WEIGHT.fullmatch(n)))
    if not 1 <= len(weights) <= 16:
        raise ValueError("Expected one to sixteen SafeTensors files")
    if weights != ("model.safetensors",):
        if weights != tuple(
            f"model-{i:05d}-of-{len(weights):05d}.safetensors"
            for i in range(1, len(weights) + 1)
        ):
            raise ValueError("Invalid shard set")
        index = _json(_read(path + "model.safetensors.index.json"))
        if set(index["weight_map"].values()) != set(weights):
            raise ValueError("Unexpected weight map")
    count = 0
    seen = set()
    for name in weights:
        n, keys = inspect_header(path + name)
        count += n
        if count > MAX_PARAMS or seen.intersection(keys):
            raise ValueError("Oversized model or duplicate weights")
        seen.update(keys)
    return Approved(repo, sha, count, config, weights)


def run_live(repo: str) -> list[list[float]]:
    """Resolve again inside the GPU function. No untrusted approval object crosses."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from behavioral_fingerprinting.scoring import probe_response

    approved = inspect_repo(repo)
    config = AutoConfig.for_model(
        approved.config["model_type"],
        **{k: v for k, v in approved.config.items() if k != "model_type"},
    )
    with init_empty_weights(include_buffers=True):
        shape = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    if shape.num_parameters() > MAX_PARAMS:
        raise ValueError("Oversized architecture")
    tokenizer = AutoTokenizer.from_pretrained(
        repo, revision=approved.revision, trust_remote_code=False, token=False,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        repo, config=config, trust_remote_code=False, use_safetensors=True,
        torch_dtype="auto", device_map={"": 0}, token=False, revision=approved.revision,
    ).eval()
    return probe_response(model, tokenizer)["byte_nll"]
