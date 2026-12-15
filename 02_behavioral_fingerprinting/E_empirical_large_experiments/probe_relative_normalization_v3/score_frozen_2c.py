"""Single-use future scoring. A failed read consumes the authorization."""

import argparse
import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import relative_models as m
from dev_inputs import (
    HERE,
    PINS,
    Inputs,
    check_closed,
    checked,
    metadata,
    panel,
    require,
)
from frozen_fit import MANIFEST, START, predict, sources
from slice_metrics import family_macro, metrics


def gate(folder: Path, confirmed: bool, pin: str, load: Callable[[], Inputs]) -> dict:
    require(confirmed is True, "Explicit confirmation required")
    path = folder / MANIFEST
    record = json.loads(checked(path, pin))
    check_closed(record)
    require(
        path.with_suffix(".sha256").read_text() == f"{pin}  {MANIFEST}\n", "Sidecar"
    )
    require(record["source_sha256"] == sources(folder), "Source drift")
    checked(folder / "dev_forensics.json", record["dev_forensics_sha256"])
    receipt = {
        "manifest_sha256": pin,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    fd = os.open(folder / START, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(receipt, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    data = load()
    require(
        record["input_sha256"] == PINS and data.splits == record["splits"],
        "Split or pin drift",
    )
    records = data.development()
    for i in data.splits["full"]["reserved"]:
        records[i] = data._decode(i)
    result = {}
    for key, split in data.splits.items():
        cohort = record["cohorts"][key]
        ids = split["dev"] + split["reserved"]
        p = panel(records, data.rows, ids)
        n = len(split["dev"])
        fit = cohort["final_fit"]
        pred = predict(p, np.arange(n), fit)
        y, group = p.y["open_relative"][n:], p.groups[n:]
        mean = np.asarray(fit["training_mean"])
        ladder = {}
        for arm in m.ARMS:
            by_family = {
                str(f): metrics(y[group == f], pred[arm][group == f], mean)
                for f in np.unique(group)
            }
            ladder[arm] = (
                metrics(y, pred[arm], mean)
                | family_macro(by_family)
                | {"by_family": by_family, "predictions": pred[arm].tolist()}
            )
        result[key] = {
            "indices": split["reserved"],
            "lead": cohort["lead"],
            "ladder": ladder,
            "scale_floor_hits": int(m.observed(p).floor[n:].sum()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unseal-confirmed", action="store_true", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    results = gate(
        HERE,
        args.unseal_confirmed,
        args.manifest_sha256,
        metadata,
    )
    with (HERE / "reserved_results.json").open("x") as handle:
        json.dump(
            {
                "manifest_sha256": args.manifest_sha256,
                "cohorts": results,
                "scope": "Exploratory post-lockbox diagnostic reuse only.",
            },
            handle,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )


if __name__ == "__main__":
    main()
