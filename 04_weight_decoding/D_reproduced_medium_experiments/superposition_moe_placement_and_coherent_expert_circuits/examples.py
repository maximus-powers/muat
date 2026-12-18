"""Balanced worked trajectories and independent general-language panels."""

import random
from collections.abc import Iterator

from weight_decoding.resilient_stage2_custody import PILLARS


def worked(fit: bool) -> Iterator[tuple[str, str]]:
    for i in range(1, 121):
        a, b, c = 7 + 3 * i, 13 + 5 * i, 17 + 8 * i
        if fit:
            examples = [
                f"Verify a parity certificate for spool {a} after {b} twin turns. Each twin adds two; the winding tally is {a}+2*{b}={a + 2 * b}. Subtracting {2 * b} recovers {a}, so the parity bit stays {a % 2}.",
                f"Trace a circular cursor of circumference {c} starting at {b}. The displacement {a} reaches {a + b}. Reduce by complete revolutions. Python gives divmod({a + b}, {c}) = {divmod(a + b, c)}, hence slot {(a + b) % c}.",
                f"Relay {a} implies signal {b}, and signal {b} entails latch {c}. A silent latch {c} rules out signal {b} by contraposition. Consequently relay {a} cannot fire.",
                f"Encode badges {c}, {a}, {b} in ascending order with slashes and no spaces. Compare {a} with {b}, then {b} with {c}. Both comparisons increase. The label reads {a}/{b}/{c}.",
            ]
        else:
            examples = [
                f"Can {a} crates of {b} prisms tile a tray containing {a * b + 1} grooves? Their product gives {a * b}. The tray has one more groove, proving an exact cover impossible.",
                f"Simulate a stack reading {b} followed by {a}. On pop the later arrival leaves first, returning {a}. A peek now yields {b} without mutation.",
                f"Tunnel {a} or chamber {c} houses a moth. Inspection clears tunnel {a}. Exhaustiveness forces the moth into chamber {c}.",
                f"Only the outer marks of strip {b}:{a}:{c} belong on a tag. Discard the middle mark {a}. Reverse the surviving pair to print {c}:{b}.",
            ]
        yield from zip(PILLARS, examples, strict=True)


def passages() -> list[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
        repo_type="dataset",
    )
    items = [
        row["text"].strip()
        for row in pq.read_table(path).to_pylist()
        if 220 < len(row["text"]) < 420 and row["text"].strip().endswith(".")
    ]
    random.Random(4401).shuffle(items)
    return list(dict.fromkeys(items))[:700]
