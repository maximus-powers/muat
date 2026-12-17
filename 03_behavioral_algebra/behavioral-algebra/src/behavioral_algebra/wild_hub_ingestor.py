"""Bounded public Hub ingestion and contamination diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from behavioral_fingerprinting import decontamination as dc
from torch import Tensor, nn

Row = dict[str, Any]
LIMIT = 65536
SIZES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "U8": 1,
    "BOOL": 1,
    "I8": 1,
}


def url(row: Row, file: str) -> str:
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", row["repo"], re.ASCII)
        or ".." in row["repo"]
        or not re.fullmatch("[0-9a-f]{40}", row["revision"])
        or not re.fullmatch(r"[a-z_.0-9]+", file)
    ):
        raise ValueError("invalid Hub identity")
    return f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{file}"


def fetch(
    row: Row, file: str, start: int, end: int, *, json_file: bool = False
) -> tuple[bytes, int, str]:
    if not 0 <= start <= end < LIMIT:
        raise ValueError("range")
    for attempt in range(3):
        with requests.get(
            url(row, file),
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=30,
        ) as response:
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if response.status_code != 206 or not match:
                raise ValueError(f"range_http_{response.status_code}")
            lo, hi, size = map(int, match.groups())
            if lo != start or hi != min(end, size - 1) or (json_file and size > LIMIT):
                raise ValueError("inconsistent_range")
            data = response.raw.read(hi - lo + 1)
            if len(data) != hi - lo + 1:
                raise ValueError("short_read")
            linked = next(
                (
                    h.headers["x-linked-etag"].strip('"')
                    for h in response.history
                    if "x-linked-etag" in h.headers
                ),
                "",
            )
            return data, size, linked
    raise ValueError("unavailable")


def unique(pairs: list[tuple[str, Any]]) -> Row:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate_key")
    return data


def layout(raw: bytes, payload: int) -> str:
    if not raw.startswith(b"{"):
        raise ValueError("header")
    tensors = json.loads(raw, object_pairs_hook=unique)
    tensors.pop("__metadata__", None)
    if any(name.endswith((".qweight", ".qzeros")) for name in tensors):
        raise ValueError("packed_weights")
    if not tensors:
        raise ValueError("empty")
    cursor = 0
    for t in sorted(tensors.values(), key=lambda x: x["data_offsets"]):
        start, end = t["data_offsets"]
        shape = t["shape"]
        if not isinstance(shape, list) or any(
            type(d) is not int or d < 0 for d in shape
        ):
            raise ValueError("shape")
        if (
            type(start) is not int
            or type(end) is not int
            or start != cursor
            or end - start != math.prod(shape) * SIZES[t["dtype"]]
        ):
            raise ValueError("extent")
        cursor = end
    if cursor != payload:
        raise ValueError("size")
    return hashlib.sha256(json.dumps(tensors, sort_keys=True).encode()).hexdigest()


def scan(row: Row) -> Row:
    out: Row = dict(row, read=0)
    try:
        file = row["file"]
        if not file:
            return out | {
                "status": "gguf" if row["stratum"] == "gguf" else "missing_safetensors"
            }
        if file.endswith(".json"):
            raw, _, _ = fetch(row, file, 0, LIMIT - 1, json_file=True)
            out["read"] += len(raw)
            return out | {
                "status": "sharded"
                if json.loads(raw).get("weight_map")
                else "bad_index"
            }
        pre, size, digest = fetch(row, file, 0, 7)
        out.update(read=len(pre), size=size, sha256=digest)
        n = int.from_bytes(pre, "little")
        if n < 2 or n + 8 >= size:
            raise ValueError("invalid_size")
        if n + 8 > LIMIT:
            return out | {"status": "large_header"}
        raw, _, _ = fetch(row, file, 8, n + 7)
        out["read"] += len(raw)
        out["layout"] = layout(raw, size - n - 8)
        if not re.fullmatch("[0-9a-f]{64}", digest):
            return out | {"status": "unverified_object"}
        adapter = file == "adapter_model.safetensors"
        config, _, _ = fetch(
            row,
            "adapter_config.json" if adapter else "config.json",
            0,
            LIMIT - 1,
            json_file=True,
        )
        out["read"] += len(config)
        cfg = json.loads(config, object_pairs_hook=unique)
        if adapter:
            out["base"] = cfg["base_model_name_or_path"]
            if (
                cfg.get("peft_type") != "LORA"
                or cfg.get("bias") != "none"
                or cfg.get("fan_in_fan_out")
                or any(
                    cfg.get(k)
                    for k in (
                        "use_dora",
                        "modules_to_save",
                        "use_rslora",
                        "rank_pattern",
                        "alpha_pattern",
                        "lora_bias",
                        "alora_invocation_tokens",
                    )
                )
            ):
                return out | {"status": "unsupported_adapter"}
            out["scale"] = float(cfg["lora_alpha"]) / int(cfg["r"])
            out["rank"] = int(cfg["r"])
        elif (
            cfg.get("model_type") not in ("llama", "qwen2", "gpt_neox")
            or not row["tokenizer"]
            or cfg.get("quantization_config")
            or cfg.get("auto_map")
            or not any(a.endswith("ForCausalLM") for a in cfg.get("architectures", []))
        ):
            return out | {"status": "incompatible"}
        out["status"] = (
            "eligible"
            if size <= (160_000_000 if adapter else 1_100_000_000)
            else "size_cap"
        )
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        ArithmeticError,
        requests.RequestException,
        OSError,
        RecursionError,
    ) as exc:
        out["status"] = (
            str(exc)
            if type(exc) is ValueError and re.fullmatch("[a-z_0-9]+", str(exc))
            else type(exc).__name__
        )
    return out


class WildHubStreamingIngestor:
    """Keep the first compatible object per LFS SHA. Layout alone cannot identify weights."""

    @staticmethod
    def deduplicate(rows: list[Row]) -> list[Row]:
        bases = {
            r["repo"]
            for r in rows
            if r["stratum"] == "reference"
            and r["stage"] == 1
            and r["status"] == "eligible"
        }
        seen: dict[str, str] = {}
        for r in sorted(rows, key=lambda r: (r["stage"], r["stratum"] != "reference")):
            if r["status"] != "eligible":
                continue
            if "base" in r and r["base"] not in bases:
                r["status"] = "unsupported_base"
            elif r["sha256"] in seen:
                r.update(status="mirror", source=seen[r["sha256"]])
            else:
                seen[r["sha256"]] = r["repo"]
        return rows

    def survey(self, rows: list[Row]) -> list[Row]:
        with ThreadPoolExecutor(8) as pool:
            return self.deduplicate(list(pool.map(scan, rows)))


class CachedBaseLoRAHotSwapper:
    """Apply B(Ax) on linear projections without modifying resident base weights."""

    def __init__(self, model: nn.Module):
        self.layers = dict(model.named_modules())
        self.handles: list[Any] = []

    def clear(self) -> None:
        while self.handles:
            self.handles.pop().remove()

    @staticmethod
    def hook(a: Tensor, b: Tensor, scale: float) -> Any:
        def forward(
            module: nn.Module, args: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            return output + ((args[0] @ a.T) @ b.T) * scale

        return forward

    def swap(self, state: dict[str, Tensor], scale: float, rank: int) -> None:
        self.clear()
        if not state or not math.isfinite(scale) or rank < 1:
            raise ValueError("adapter")
        pairs = []
        prefix = "base_model.model."
        for key, a in state.items():
            if not key.startswith(prefix) or not key.endswith(".lora_A.weight"):
                continue
            name = key.removeprefix(prefix).removesuffix(".lora_A.weight")
            layer = self.layers.get(name)
            other = prefix + name + ".lora_B.weight"
            if not isinstance(layer, nn.Linear) or other not in state:
                raise ValueError("target")
            b = state[other]
            if a.shape != (rank, layer.in_features) or b.shape != (
                layer.out_features,
                rank,
            ):
                raise ValueError("rank")
            pairs.append(
                (
                    layer,
                    a.to(layer.weight, non_blocking=True),
                    b.to(layer.weight, non_blocking=True),
                )
            )
        if 2 * len(pairs) != len(state):
            raise ValueError("unmatched weights")
        for layer, a, b in pairs:
            self.handles.append(layer.register_forward_hook(self.hook(a, b, scale)))


def micro_gate(scores: Tensor) -> str:
    if scores.shape != (16, 4) or not bool(scores.isfinite().all()):
        return "nonfinite"
    if (
        bool((scores.argmax(1) == scores.argmax(1)[0]).all())
        and float(scores.softmax(1).amax(1).amin()) > 0.999999
    ):
        return "collapsed"
    return "pass"


class BenchmarkContaminationQuarantine:
    @staticmethod
    def evidence(
        vault: tuple[str, ...],
        log_likelihoods: dict[tuple[str, ...], float],
        verbatim: list[float],
        twin: list[float],
    ) -> Row:
        p = dc.oren_permutation_p_value(
            vault, log_likelihoods.__getitem__, method="exact"
        )
        score = dc.min_k_percent_prob(verbatim)
        return {
            "p_value": p,
            "min_k_score": score,
            "gap": dc.canary_gap(score, dc.min_k_percent_prob(twin)),
        }

    @staticmethod
    def decide(
        evidence: Row, observed: float, predicted: float, sigma: float
    ) -> dc.DonorQuarantineDecision:
        return dc.donor_quarantine(
            **evidence,
            residual=dc.manifold_residual(observed, predicted, sigma),
            min_k_threshold=-2.0,
            gap_threshold=2.0,
        )
