"""Build a revision-locked candidate list using only public Hub metadata."""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

LIMIT = 11 * 2**30 // 10
FIELDS = ("sha", "safetensors", "gated", "config", "cardData", "siblings", "tags")
BASE = "https://huggingface.co/api/models"
MIN_PARAMS = 10_000_000
EXCLUDE = r"random|dummy|internal.testing|(?:^|[-_./])test(?:ing|s|[0-9]|[-_./]|$)|untrained|placeholder|smoke.test|tiny.rnd|mlx|gguf|gptq|awq|bnb|[48].?bit|quantized|tiny.dev|tiny.bench|onnx|speculative|draft.model|(?:^|/)tiny-"
TRANSFER = 85 * 2**30


def request(url: str) -> tuple[object, str | None]:
    if not url.startswith(BASE):
        raise ValueError("Unexpected metadata endpoint")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                body = response.read(24 * 2**20)
                link = response.headers.get("Link", "")
                match = re.search(r'<([^>]+)>; rel="next"', link)
                return json.loads(body), match[1] if match else None
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            delay = max(1, int(exc.headers.get("retry-after", "90")) + 2)
            print("Hub metadata rate limit, retry in", delay, "s")
            time.sleep(delay)
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("No metadata")


def candidate(row: dict) -> dict | None:
    config = row.get("config") or {}
    size = (row.get("safetensors") or {}).get("parameters") or {}
    family = config.get("model_type")
    arch = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(family)
    if not arch or arch not in (config.get("architectures") or []):
        return None
    if not size or not set(size) <= {"F16", "BF16", "F32"}:
        return None
    count = sum(size.values())
    estimate = sum(n * (4 if kind == "F32" else 2) for kind, n in size.items())
    files = {v["rfilename"] for v in row.get("siblings", [])}
    if (
        not MIN_PARAMS <= count <= 500_000_000
        or estimate > LIMIT
        or row.get("gated") is not False
        or not re.fullmatch("[a-f0-9]{40}", row.get("sha", ""))
        or config.get("auto_map")
        or config.get("quantization_config")
        or not {"config.json", "model.safetensors", "tokenizer.json"} <= files
    ):
        return None
    name = row["id"]
    tags = row.get("tags") or []
    if re.search(EXCLUDE, name, re.IGNORECASE) or {
        "test",
        "random",
        "dummy",
        "mlx",
        "untrained",
    } & set(tags):
        return None
    parents = (row.get("cardData") or {}).get("base_model") or []
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or not all(isinstance(k, str) for k in parents):
        return None
    parents = list(parents)
    parents.extend(
        t.split(":", 1)[1]
        for t in tags
        if t.startswith("base_model:") and t.count(":") == 1
    )
    # A missing base_model field on a fine-tune is insufficient evidence of independence.
    if not parents and any(
        re.search(
            r"fine.?tun|merge|distill|quantiz|lora|adapt|instruct|chat|step[-_]?\d",
            t,
            re.IGNORECASE,
        )
        for t in [name, *tags]
    ):
        return None
    return {
        "repo_id": name,
        "revision_sha": row["sha"],
        "model_type": family,
        "parents": sorted(set(parents)),
        "parameters": count,
        "estimated_weights": estimate,
        "license": (row.get("cardData") or {}).get("license"),
    }


def group(rows: list[dict]) -> list[dict]:
    roots = {}

    def root(x):
        x = x.casefold()
        while x in roots:
            x = roots[x]
        return x

    for row in rows:
        keys = {root(x) for x in row["parents"]}
        if keys:
            parent = min(keys)
            for key in (keys | {root(row["repo_id"])}) - {parent}:
                roots[key] = parent
    return [dict(row, parent_lineage_id=root(row["repo_id"])) for row in rows]


def pool(pages: int = 240) -> tuple[list[dict], int]:
    params = dict(
        pipeline_tag="text-generation",
        library="transformers",
        filter="safetensors",
        sort="downloads",
        limit=100,
        **{"expand[]": FIELDS},
    )
    url = BASE + "?" + urllib.parse.urlencode(params, doseq=True)
    rejected = 0
    rows = {}
    for i in range(pages):
        data, url = request(url)
        for row in data:
            if re.search(EXCLUDE, row["id"], re.IGNORECASE):
                rejected += 1
            item = candidate(row)
            if item:
                rows[item["repo_id"]] = item
        grouped = group(list(rows.values()))
        print(
            "page",
            i,
            "eligible",
            len(grouped),
            "lineages",
            len({x["parent_lineage_id"] for x in grouped}),
        )
        if not url or (
            len(grouped) >= 420
            and len({x["parent_lineage_id"] for x in grouped}) >= 170
        ):
            break
    return grouped, rejected


def prelock(rows: list[dict], initial: tuple[dict, ...] = ()) -> list[dict]:
    # Prefer a first representative of every lineage, then balance architecture counts.
    counts, families = collections.Counter(), collections.Counter()
    digests, chosen = set(), []
    for row in initial:
        chosen.append(row)
        digests.add(row["files"]["model.safetensors"]["sha256"])
        counts[row["parent_lineage_id"]] += 1
        families[row["model_type"]] += 1
    candidates = sorted(rows, key=lambda r: (r["estimated_weights"], r["repo_id"]))
    while candidates and len(chosen) < 260:
        row = min(
            candidates,
            key=lambda r: (
                counts[r["parent_lineage_id"]] if len(counts) < 130 else 0,
                min(4, families[r["model_type"]]) if len(families) < 10 else 0,
                r["estimated_weights"],
            ),
        )
        candidates.remove(row)
        if counts[row["parent_lineage_id"]] >= 8:
            continue
        url = (
            BASE
            + "/"
            + urllib.parse.quote(row["repo_id"], safe="/")
            + "/revision/"
            + row["revision_sha"]
            + "?blobs=true"
        )
        try:
            meta, _ = request(url)
        except (OSError, ValueError):
            continue
        if meta["sha"] != row["revision_sha"] or meta.get("gated") is not False:
            continue
        allowed = {
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
        }
        files = {
            x["rfilename"]: {
                "size": x["size"],
                "sha256": x.get("lfs", {}).get("sha256"),
                "blob": x.get("blobId"),
            }
            for x in meta["siblings"]
            if x["rfilename"] in allowed
        }
        total = sum(x["size"] for x in files.values())
        digest = files.get("model.safetensors", {}).get("sha256")
        if not digest or total > LIMIT or digest in digests:
            continue
        if (
            len(chosen) < 200
            and sum(r["expected_bytes"] for r in chosen) + total > TRANSFER
        ):
            continue
        config_url = (
            "https://huggingface.co/"
            + urllib.parse.quote(row["repo_id"], safe="/")
            + "/resolve/"
            + row["revision_sha"]
            + "/config.json"
        )
        try:
            with urllib.request.urlopen(config_url, timeout=15) as response:
                raw = response.read(2**20)
                config = json.loads(raw)
        except (ValueError, OSError):
            continue
        if (
            config.get("quantization_config")
            or config.get("auto_map")
            or config.get("model_type") != row["model_type"]
            or (
                config.get("num_hidden_layers")
                or config.get("n_layer")
                or config.get("n_layers")
                or 3
            )
            <= 2
        ):
            continue
        if any(
            v["model_type"] != row["model_type"]
            and v["parent_lineage_id"] == row["parent_lineage_id"]
            for v in chosen
        ):
            continue
        digests.add(digest)
        chosen.append(
            dict(
                row,
                expected_bytes=total,
                files=files,
                role="primary" if len(chosen) < 200 else "reserve",
            )
        )
        counts[row["parent_lineage_id"]] += 1
        families[row["model_type"]] += 1
        if len(chosen) % 20 == 0:
            print(
                "pinned",
                len(chosen),
                "families",
                len(families),
                "lineages",
                len(counts),
            )
    return chosen


def main():
    state = Path(os.environ["MUAT_STATE"])
    target = state / "roster_filtered.json"
    if target.exists():
        raise FileExistsError(target)
    rows, rejected = pool()
    (state / "eligible_filtered.json").write_text(json.dumps(rows, sort_keys=True))
    pinned = prelock(rows)
    payload = json.dumps(
        {
            "protocol_v2_sha256": os.environ["MUAT_PROTOCOL_SHA256"],
            "entries": pinned,
            "metadata_rules": {
                "name_exclusion_regex": EXCLUDE,
                "name_exclusion_count": rejected,
                "parameter_range": [MIN_PARAMS, 500000000],
                "max_bytes": LIMIT,
                "aggregate_transfer_limit": TRANSFER,
                "float_types": ["F16", "BF16", "F32"],
                "min_known_layers": 3,
                "native_causal_lm": True,
                "allow_remote_code": False,
                "require_single_safetensors": True,
                "max_per_lineage": 8,
                "grouping": "transitive union of declared base models",
                "max_primary_bytes": TRANSFER,
            },
        },
        sort_keys=True,
        indent=2,
    ).encode()
    target.with_suffix(".tmp").write_bytes(payload)
    target.with_suffix(".tmp").replace(target)
    print("metadata only", len(pinned), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
