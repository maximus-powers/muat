"""Bounded open survey with content identities and explicit adapter dependencies."""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from analyze import infrastructure
from behavioral_algebra.wild_hub_ingestor import fetch, scan
from behavioral_fingerprinting.isotropic_rosetta_whitening import (
    is_parent_surrogate_precision_eligible,
)

Row = dict[str, Any]


def inspect_open(row: Row) -> Row:
    if row["stage"] != 1 or row["trust_remote_code"] is not False:
        raise ValueError("sealed")
    return inspect_candidate(row)


def inspect_candidate(row: Row) -> Row:
    if row["trust_remote_code"] is not False:
        raise ValueError("remote code")
    item = scan(row)
    try:
        if item["status"] == "eligible":
            config = "adapter_config.json" if "base" in item else "config.json"
            raw, _, _ = fetch(row, config, 0, 65535, json_file=True)
            item["read"] += len(raw)
            cfg = json.loads(raw)
            if "base" not in item:
                item["architecture"] = [
                    cfg.get(k)
                    for k in (
                        "num_hidden_layers",
                        "hidden_size",
                        "intermediate_size",
                        "num_key_value_heads",
                    )
                ]
                item["architecture"][-1] = (
                    item["architecture"][-1] or cfg["num_attention_heads"]
                )
            else:
                item["base_revision"] = cfg.get("revision")
            if item["precision"] not in ("NF4", "4BIT_TAG"):
                dtype = cfg.get("dtype", cfg.get("torch_dtype", ""))
                item["precision"] = {
                    "float16": "FP16",
                    "bfloat16": "BF16",
                    "float32": "FP32",
                }.get(dtype, "unknown")
        if item["stratum"] == "giant" and not infrastructure(item):
            response = requests.get(
                "https://huggingface.co/api/models/"
                + row["repo"]
                + "/revision/"
                + row["revision"],
                params={"blobs": "true"},
                timeout=45,
            )
            response.raise_for_status()
            meta = response.json()
            if meta["sha"] != row["revision"]:
                raise ValueError("revision")
            item["shards"] = {
                f["rfilename"]: f["lfs"]["sha256"]
                for f in meta["siblings"]
                if re.fullmatch(r"model-\d+-of-\d+\.safetensors", f["rfilename"])
            }
            if not item["shards"]:
                raise ValueError("no shards")
            item["status"] = "stream"
    except (OSError, requests.RequestException, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            item["status"] = f"http_{exc.response.status_code}"
        elif isinstance(exc, ValueError) and re.fullmatch(
            r"(?:range_)?http_\d+", str(exc)
        ):
            item["status"] = str(exc)
        else:
            item["status"] = "metadata_error_" + type(exc).__name__
    item["parent_eligible"] = is_parent_surrogate_precision_eligible(item["precision"])
    return item


def group(rows: list[Row]) -> None:
    bases = {
        r["repo"]: r
        for r in rows
        if r["stratum"] == "reference" and r["status"] == "eligible"
    }
    admitted: set[str] = set()
    seen: dict[tuple[str, str], str] = {}
    for r in sorted(rows, key=lambda x: x["stratum"] != "reference"):
        if r["status"] == "eligible" and "base" in r:
            base = bases.get(r["base"])
            if not base or r["base_revision"] not in (None, "main", base["revision"]):
                r["status"] = "unsupported_base"
            else:
                r.update(base_sha=base["revision"], architecture=base["architecture"])
        if not re.fullmatch("[0-9a-f]{64}", r.get("sha256", "")):
            continue
        key = (r["sha256"], str(r.get("base_sha", r.get("base", ""))))
        if key in seen:
            r["clone_alias_of"] = seen[key]
            if r["status"] == "eligible" and seen[key] in admitted:
                r["status"] = "mirror"
        if key not in seen or r["status"] == "eligible":
            seen[key] = r["repo"]
        if r["status"] == "eligible":
            admitted.add(r["repo"])


if __name__ == "__main__":
    root = Path(__file__).parent
    roster = json.loads((root / "manifest.json").read_bytes())
    with ThreadPoolExecutor(12) as pool:
        result = []
        for record in pool.map(inspect_open, [r for r in roster if r["stage"] == 1]):
            result.append(record)
            if len(result) % 500 == 0:
                print(len(result), Counter(r["status"] for r in result), flush=True)
    group(result)
    print(Counter(r["status"] for r in result))
    (root / "headers.json").write_text(json.dumps(result, sort_keys=True) + "\n")
