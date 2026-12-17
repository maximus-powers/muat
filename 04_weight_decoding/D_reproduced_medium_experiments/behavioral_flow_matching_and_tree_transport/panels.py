"""Open contexts and deterministic coarse next-byte classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import canonical_banks, certificate_json
from torch import Tensor
from weight_decoding.decoder_bakeoff_contract import SplitRecord

HERE = Path(__file__).resolve().parent
CONFIG = (
    HERE.parents[1] / "weight-decoding/configs"
    if HERE.name != "study"
    else HERE.parent / "configs"
)
Banks = dict[str, tuple[str, ...]]
Data = dict[str, tuple[Tensor, Tensor]]


def settings() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (CONFIG / "behavioral_flow_transport_ablation.json").read_text()
    )
    return data


def fingerprints(banks: Banks) -> dict[str, tuple[SplitRecord, ...]]:
    records = {}
    used: set[str] = set()
    for key, texts in banks.items():
        group = tuple(
            SplitRecord.from_text(f"{key}/{i}", text) for i, text in enumerate(texts)
        )
        marks = {x for item in group for x in (item.item_id, item.sha256, *item.ngrams)}
        if not group or used & marks:
            raise ValueError("Contaminated panel")
        used.update(marks)
        records[key] = group
    return records


def opened() -> Banks:
    expected = (CONFIG / "decontamination_certificate.json").read_text()
    if certificate_json() != expected or json.loads(expected)["passed"] is not True:
        raise ValueError("Uncertified sources")
    banks = canonical_banks()
    fingerprints(banks)
    return banks


def tokens(banks: Banks, device: str) -> Data:
    data = {}
    seen: set[tuple[int, ...]] = set()
    for name, group in banks.items():
        rows = []
        for text in group:
            b = text.encode()
            # Eight contiguous byte sums before a next byte at 3/4 length.
            j = 3 * len(b) // 4
            rows.append(
                [sum(b[j * k // 8 : j * (k + 1) // 8]) % 8 for k in range(8)]
                + [b[j] % 8]
            )
        codes = {tuple(row[:-1]) for row in rows}
        if codes & seen:
            raise ValueError("Identical compressed context across banks")
        seen.update(codes)
        ids = torch.tensor(rows, device=device)
        data[name] = (torch.nn.functional.one_hot(ids[:, :-1], 8).float(), ids[:, -1])
    return data
