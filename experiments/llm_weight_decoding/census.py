"""Hugging Face census of dense full-weight Qwen2.5-1.5B checkpoints.

Standard library only. For every candidate repository the census pins the
commit SHA, reads `config.json` and `tokenizer_config.json` at that commit and
reads only the JSON header of each `.safetensors` shard through HTTP `Range`
requests. No weight payload is downloaded.

A checkpoint is admitted when it is public (HTTP 200 without credentials),
carries a complete dense `Qwen2ForCausalLM` trunk (196 linear matrices and 57
RMSNorm vectors at the Qwen2.5-1.5B shapes), stores it in BF16, FP16 or FP32,
and has no adapter, packed or quantized tensors. Admitted checkpoints are
tagged by interface format so that long chain-of-thought and base-completion
models never enter direct-chat target synthesis.

Usage:
    python census.py --out qwen2p5_1p5b_models.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from .qwen2_spec import (
        ALLOWED_DENSE_DTYPES,
        QWEN2P5_1P5B,
        classify_format,
        verify_dense_trunk,
    )
except ImportError:  # executed as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qwen2_spec import (  # type: ignore[no-redef]
        ALLOWED_DENSE_DTYPES,
        QWEN2P5_1P5B,
        classify_format,
        verify_dense_trunk,
    )

HUB = "https://huggingface.co"
ANCHOR_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
OFFICIAL_REPOS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B",
    "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "Qwen/Qwen2.5-Math-1.5B",
)
LISTING_BASES: tuple[str, ...] = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B")
ADAPTER_FILES = frozenset({"adapter_config.json", "adapter_model.safetensors"})
MAX_TOTAL = 45
MAX_PER_QUARANTINED_FORMAT = 8
MAX_PER_NAMESPACE = 4
REPACKAGING_NAMESPACES = frozenset({"mlx-community", "unsloth"})
_LORA_NAME = re.compile(r"(?:^|[-_/.])(?:q?lora|peft)(?:$|[-_/.])", re.I)
QUARANTINED_FORMATS = ("long_cot_think_tagged", "base_completion")
REJECTED_FIELDS = ("repo_id", "commit_sha", "reject_reasons", "duplicate_of")


class HubClient:
    """Anonymous Hub reader that counts every transferred byte."""

    def __init__(self, user_agent: str = "stdlib-weight-census/1.0") -> None:
        self.user_agent = user_agent
        self.bytes_in = 0
        self.requests = 0

    def _open(self, url: str, headers: dict[str, str] | None = None) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        for key, val in (headers or {}).items():
            req.add_header(key, val)
        for attempt in range(5):
            try:
                self.requests += 1
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                self.bytes_in += len(data)
                return data
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                    wait = float(exc.headers.get("Retry-After") or 2 ** attempt)
                    time.sleep(min(wait, 60.0))
                    continue
                raise
        raise RuntimeError(f"unreachable retry loop for {url}")

    def get_json(self, url: str) -> Any:
        return json.loads(self._open(url).decode("utf-8"))

    def get_range(self, url: str, start: int, end: int) -> bytes:
        data = self._open(url, {"Range": f"bytes={start}-{end}"})
        if len(data) != end - start + 1:
            raise RuntimeError(f"Range {start}-{end} returned {len(data)} bytes")
        return data


def resolve_url(repo: str, sha: str, filename: str) -> str:
    quoted = urllib.parse.quote(filename)
    return f"{HUB}/{repo}/resolve/{sha}/{quoted}"


def parse_safetensors_header(prefix: bytes) -> dict[str, dict[str, Any]]:
    """Decode the JSON header from the first `8 + n` bytes of a shard."""
    if len(prefix) < 8:
        raise ValueError("safetensors prefix shorter than 8 bytes")
    (n_bytes,) = struct.unpack("<Q", prefix[:8])
    if len(prefix) < 8 + n_bytes:
        raise ValueError(f"need {8 + n_bytes} bytes, have {len(prefix)}")
    header = json.loads(prefix[8 : 8 + n_bytes].decode("utf-8"))
    header.pop("__metadata__", None)
    return {
        name: {"dtype": meta["dtype"], "shape": list(meta["shape"])}
        for name, meta in header.items()
    }


def fetch_shard_header(client: HubClient, url: str) -> dict[str, dict[str, Any]]:
    head = client.get_range(url, 0, 7)
    (n_bytes,) = struct.unpack("<Q", head)
    if n_bytes > 4_000_000:
        raise ValueError(f"implausible safetensors header length {n_bytes}")
    body = client.get_range(url, 8, 7 + n_bytes)
    return parse_safetensors_header(head + body)


def list_candidates(client: HubClient, per_listing: int) -> list[dict[str, Any]]:
    """Official repos first, then fine-tunes ordered by downloads, then id."""
    seen: dict[str, dict[str, Any]] = {}
    for base in LISTING_BASES:
        query = urllib.parse.urlencode(
            [
                ("filter", f"base_model:finetune:{base}"),
                ("filter", "safetensors"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", str(per_listing)),
            ]
        )
        for row in client.get_json(f"{HUB}/api/models?{query}"):
            rid = row["id"]
            if rid not in seen:
                seen[rid] = {
                    "repo_id": rid,
                    "downloads_at_listing": int(row.get("downloads") or 0),
                    "listing_base": base,
                    "tags": list(row.get("tags") or []),
                }
    official = [
        seen.pop(r, {"repo_id": r, "downloads_at_listing": 0, "listing_base": None})
        for r in OFFICIAL_REPOS
    ]
    rest = sorted(
        seen.values(), key=lambda r: (-r["downloads_at_listing"], r["repo_id"])
    )
    return official + rest


def _base_models(card: dict[str, Any], tags: list[str]) -> list[str]:
    raw = card.get("base_model") if isinstance(card, dict) else None
    out = [raw] if isinstance(raw, str) else list(raw or [])
    out += [t.split(":", 2)[2] for t in tags if t.startswith("base_model:finetune:")]
    return sorted(set(out))


def inspect_repo(client: HubClient, cand: dict[str, Any]) -> dict[str, Any]:
    """Pin, verify and tag one repository. Never downloads weights."""
    repo = cand["repo_id"]
    rec: dict[str, Any] = {"repo_id": repo, "official": repo in OFFICIAL_REPOS}
    rec["downloads_at_listing"] = cand.get("downloads_at_listing", 0)
    info = client.get_json(f"{HUB}/api/models/{repo}/revision/main?blobs=true")
    sha = str(info.get("sha") or "")
    tags = list(info.get("tags") or cand.get("tags") or [])
    rec.update(commit_sha=sha, gated=info.get("gated"), private=info.get("private"))
    rec["base_models"] = _base_models(info.get("cardData") or {}, tags)
    rec["downloads_at_listing"] = max(
        rec["downloads_at_listing"], info.get("downloads") or 0
    )
    siblings = {s["rfilename"]: s for s in info.get("siblings") or []}
    shards = sorted(f for f in siblings if f.endswith(".safetensors") and "/" not in f)
    rec["safetensors_files"] = shards
    rec["file_sha256"] = {
        f: (siblings[f].get("lfs") or {}).get("sha256") for f in shards
    }
    reasons: list[str] = []
    if len(sha) != 40:
        reasons.append("missing_commit_sha")
    if info.get("gated") not in (False, None) or info.get("private"):
        reasons.append("gated_or_private")
    if "custom_code" in tags:
        reasons.append("custom_code")
    if repo.split("/")[0] in REPACKAGING_NAMESPACES:
        reasons.append("repackaging_namespace")
    own_tags = [t for t in tags if not t.startswith(("dataset:", "base_model:"))]
    if any(_LORA_NAME.search(s) for s in [repo, *own_tags]):
        reasons.append("merged_lora_lineage")
    if ADAPTER_FILES & set(siblings) and "model.safetensors" not in siblings:
        reasons.append("adapter_only")
    if any(f.endswith(".gguf") for f in siblings) and not shards:
        reasons.append("gguf_only")
    if not shards or "config.json" not in siblings:
        reasons.append("no_root_safetensors_or_config")
    if reasons:
        return {**rec, "admitted": False, "reject_reasons": reasons}

    config = client.get_json(resolve_url(repo, sha, "config.json"))
    rec["config"] = {
        k: config.get(k)
        for k in (
            "architectures", "model_type", "hidden_size", "intermediate_size",
            "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "vocab_size", "tie_word_embeddings", "torch_dtype",
        )
    }
    if config.get("quantization_config") is not None:
        reasons.append("quantization_config_present")
    if config.get("architectures") != ["Qwen2ForCausalLM"]:
        reasons.append(f"architecture={config.get('architectures')}")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size"):
        if config.get(key) != QWEN2P5_1P5B[key]:
            reasons.append(f"{key}={config.get(key)}")
    if reasons:
        return {**rec, "admitted": False, "reject_reasons": reasons}

    tok: dict[str, Any] = {}
    if "tokenizer_config.json" in siblings:
        tok = client.get_json(resolve_url(repo, sha, "tokenizer_config.json"))
    template = tok.get("chat_template")
    if isinstance(template, list):
        template = "\n".join(str(t.get("template", "")) for t in template)
    if template is None and "chat_template.jinja" in siblings:
        raw = client._open(resolve_url(repo, sha, "chat_template.jinja"))
        template = raw.decode("utf-8", "replace")
    eos = tok.get("eos_token")
    eos = eos.get("content") if isinstance(eos, dict) else eos
    added = {
        str(v.get("content"))
        for v in (tok.get("added_tokens_decoder") or {}).values()
        if isinstance(v, dict)
    }
    fmt, evidence = classify_format(repo, tags, template, eos, added)
    rec.update(interface_format=fmt, format_evidence=evidence, eos_token=eos)
    rec["chat_template_markers"] = sorted(
        m for m in ("<|im_start|>", "<|im_end|>", "<think>") if m in (template or "")
    )

    tensors: dict[str, dict[str, Any]] = {}
    for shard in shards:
        tensors.update(fetch_shard_header(client, resolve_url(repo, sha, shard)))
    trunk = verify_dense_trunk(tensors, QWEN2P5_1P5B)
    rec["trunk_verification"] = trunk
    reasons += trunk["failures"]
    if fmt == "nonstandard_template":
        reasons.append("nonstandard_chat_template")
    return {**rec, "admitted": not reasons, "reject_reasons": reasons}


def dedup_and_select(
    records: list[dict[str, Any]],
    max_total: int = MAX_TOTAL,
    max_quarantined: int = MAX_PER_QUARANTINED_FORMAT,
) -> list[dict[str, Any]]:
    """Drop exact file-SHA clones, then apply the total and per-format caps."""
    seen_files: dict[tuple[str, ...], str] = {}
    per_format: dict[str, int] = {}
    per_namespace: dict[str, int] = {}
    n_admitted = 0
    for rec in records:
        if not rec.get("admitted"):
            continue
        key = tuple(sorted(str(v) for v in rec["file_sha256"].values()))
        if all(rec["file_sha256"].values()) and key in seen_files:
            rec.update(admitted=False, duplicate_of=seen_files[key])
            rec["reject_reasons"] = ["exact_file_sha_clone"]
            continue
        seen_files[key] = rec["repo_id"]
        fmt = rec["interface_format"]
        space = rec["repo_id"].split("/")[0]
        capped = (
            n_admitted >= max_total
            or (
                fmt in QUARANTINED_FORMATS
                and per_format.get(fmt, 0) >= max_quarantined
            )
            or per_namespace.get(space, 0) >= MAX_PER_NAMESPACE
        )
        if capped and not rec["official"]:
            rec.update(admitted=False, reject_reasons=["selection_cap_reached"])
            continue
        per_format[fmt] = per_format.get(fmt, 0) + 1
        per_namespace[space] = per_namespace.get(space, 0) + int(not rec["official"])
        n_admitted += 1
    return records


def run_census(per_listing: int = 200, max_total: int = MAX_TOTAL) -> dict[str, Any]:
    client = HubClient()
    candidates = list_candidates(client, per_listing)
    records: list[dict[str, Any]] = []
    n_ok = 0
    for cand in candidates:
        if n_ok >= 2 * max_total:
            break
        try:
            rec = inspect_repo(client, cand)
        except (urllib.error.URLError, ValueError, KeyError, RuntimeError) as exc:
            rec = {"repo_id": cand["repo_id"], "admitted": False}
            rec["reject_reasons"] = [f"inspection_error:{type(exc).__name__}"]
        records.append(rec)
        n_ok += int(bool(rec.get("admitted")))
    dedup_and_select(records, max_total=max_total)
    admitted = [r for r in records if r.get("admitted")]
    counts: dict[str, int] = {}
    for rec in admitted:
        counts[rec["interface_format"]] = counts.get(rec["interface_format"], 0) + 1
    return {
        "schema": "dense_full_weight_census",
        "anchor": ANCHOR_REPO,
        "retrieved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "selection_rule": (
            "official repos first, then Hub fine-tune listings of "
            f"{list(LISTING_BASES)} with safetensors, ordered by downloads then id; "
            f"admit at most {max_total} after exact file-SHA dedup, at most "
            f"{MAX_PER_QUARANTINED_FORMAT} per quarantined format and at most "
            f"{MAX_PER_NAMESPACE} per non-official namespace"
        ),
        "architecture_spec": QWEN2P5_1P5B,
        "allowed_dtypes": sorted(ALLOWED_DENSE_DTYPES),
        "n_candidates_listed": len(candidates),
        "n_inspected": len(records),
        "n_admitted": len(admitted),
        "admitted_by_format": dict(sorted(counts.items())),
        "network": {"bytes_in": client.bytes_in, "requests": client.requests},
        "admitted": admitted,
        "rejected": [
            {k: r.get(k) for k in REJECTED_FIELDS}
            for r in records
            if not r.get("admitted")
        ],
    }


ROOT_SNAPSHOT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
)
SAFETENSORS_INDEX = "model.safetensors.index.json"


def _root_name(name: str) -> str:
    if "/" in name or "\\" in name or any(c in name for c in "*?[]") or not name:
        raise ValueError(f"not an exact root-level file name: {name!r}")
    return name


def snapshot_files(record: dict[str, Any]) -> list[str]:
    """Exact root-level files to download for one census record.

    Only the root `.safetensors` shards recorded by the census plus the
    tokenizer and config files; nested folders (training checkpoints,
    adapters) never match because every entry is an exact root path.
    """
    shards = [_root_name(f) for f in record["safetensors_files"]]
    if not shards or not all(f.endswith(".safetensors") for f in shards):
        raise ValueError(f"{record['repo_id']}: no root safetensors shards")
    return [*ROOT_SNAPSHOT_FILES, *shards]


def root_shard_files(directory: Path) -> list[Path]:
    """Root-level shards of a snapshot, following the index `weight_map`.

    Never descends into sub-folders. With an index, exactly the shards it
    names are returned (each must be a root file that exists); without one,
    every `*.safetensors` file directly inside `directory`.
    """
    directory = Path(directory)
    index = directory / SAFETENSORS_INDEX
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        names = sorted({_root_name(str(v)) for v in weight_map.values()})
        paths = [directory / n for n in names]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"index names missing shards: {missing}")
        return paths
    return sorted(p for p in directory.glob("*.safetensors") if p.is_file())


def verify_census_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Re-check a census file offline; raises on any violation."""
    admitted = doc["admitted"]
    if not 24 <= len(admitted) <= MAX_TOTAL:
        raise ValueError(f"{len(admitted)} admitted checkpoints, expected 24..45")
    if doc["n_admitted"] != len(admitted):
        raise ValueError("n_admitted does not match the admitted list")
    ids = [r["repo_id"] for r in admitted]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate repo ids")
    if ANCHOR_REPO not in ids:
        raise ValueError("anchor missing from the census")
    formats = {"chat_instruct_compatible", *QUARANTINED_FORMATS}
    file_keys: set[tuple[str, ...]] = set()
    for rec in admitted:
        rid = rec["repo_id"]
        trunk = rec["trunk_verification"]
        if len(rec["commit_sha"]) != 40 or not all(
            c in "0123456789abcdef" for c in rec["commit_sha"]
        ):
            raise ValueError(f"{rid}: bad commit sha")
        if rec.get("gated") not in (False, None):
            raise ValueError(f"{rid}: gated")
        if trunk["n_linear_matrices"] != 196 or trunk["n_rmsnorm_vectors"] != 57:
            raise ValueError(f"{rid}: incomplete trunk")
        if trunk["failures"] or trunk["forbidden_tensor_examples"]:
            raise ValueError(f"{rid}: trunk failures recorded")
        if trunk["trunk_dtype"] not in ALLOWED_DENSE_DTYPES:
            raise ValueError(f"{rid}: dtype {trunk['trunk_dtype']}")
        if rec["interface_format"] not in formats:
            raise ValueError(f"{rid}: format {rec['interface_format']}")
        if rec["config"]["vocab_size"] != QWEN2P5_1P5B["vocab_size"]:
            raise ValueError(f"{rid}: vocab size")
        key = tuple(sorted(str(v) for v in rec["file_sha256"].values()))
        if key in file_keys:
            raise ValueError(f"{rid}: exact file clone of another admitted repo")
        file_keys.add(key)
    by_format: dict[str, int] = {}
    for rec in admitted:
        fmt = rec["interface_format"]
        by_format[fmt] = by_format.get(fmt, 0) + 1
    return {"n_admitted": len(admitted), "by_format": by_format, "ok": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("qwen2p5_1p5b_models.json"))
    parser.add_argument("--per-listing", type=int, default=200)
    parser.add_argument("--max-total", type=int, default=MAX_TOTAL)
    args = parser.parse_args(argv)
    doc = run_census(args.per_listing, args.max_total)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(
        f"admitted={doc['n_admitted']} by_format={doc['admitted_by_format']} "
        f"inspected={doc['n_inspected']} bytes_in={doc['network']['bytes_in']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
