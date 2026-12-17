from __future__ import annotations

import re

from behavioral_fingerprinting.decontamination import canonical_banks, certificate_json
from weight_decoding.decoder_bakeoff_contract import BakeoffSplitManifest, SplitRecord

from common import CERT, check

Banks = dict[str, tuple[str, ...]]


def records(banks: Banks) -> dict[str, tuple[SplitRecord, ...]]:
    return {
        k: tuple(SplitRecord.from_text(f"{k}/{i}", text) for i, text in enumerate(v))
        for k, v in banks.items()
    }


def banks_open() -> Banks:
    check(CERT.read_text() == certificate_json(), "Certificate drift")
    banks = canonical_banks()
    seen: set[str] = set()
    for bank in records(banks).values():
        current = {h for r in bank for h in (r.sha256, r.item_id, *r.ngrams)}
        check(bool(bank) and seen.isdisjoint(current), "Open split overlap")
        seen.update(current)
    return banks


def manifest(banks: Banks) -> BakeoffSplitManifest:
    return BakeoffSplitManifest(**records(banks))


def task(texts: tuple[str, ...]) -> tuple[list[str], list[int]]:
    prompts = [s + "\nLast number modulo four (0,1,2,3) =" for s in texts]
    return prompts, [int(re.findall(r"\d+", s)[-1]) % 4 for s in texts]
