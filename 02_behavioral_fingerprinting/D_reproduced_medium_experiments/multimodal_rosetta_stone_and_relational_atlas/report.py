"""Write development results from a trusted, local extraction in this CPU driver."""

import json
import pickle
from pathlib import Path

from behavioral_fingerprinting.multimodal_rosetta_atlas import (
    exact_integer_paired_family_lower_bound,
)
from collect import deltas
from metrics import gauge, measure
from models import CONFIG, ROOT
from replay import summarize
from scenes import pairs


def main() -> None:
    data = pickle.loads(Path("/tmp/rosetta-open.pkl").read_bytes())
    panel = data["panel"]
    n = CONFIG["pairs"]["validation"]
    bank = pairs(CONFIG["pairs"]["fit"] + n, CONFIG["seed"])
    families = [x[5] for x, _ in bank[-n:]]
    raw = measure(data["validation"], panel, families)
    summary = summarize(raw, n, exact_integer_paired_family_lower_bound)
    fit = {
        v: gauge(deltas(x), deltas(x)[panel["active"]])
        for v, x in data["fit"]["representations"].items()
    }
    summary["fit"] = {"receipts": data["fit"]["receipts"], "ranks": fit}
    summary["runtime"] = data["runtime"]
    for name, value in (("panel", panel), ("validation", raw), ("summary", summary)):
        (ROOT / "results" / (name + ".json")).write_text(
            json.dumps(
                value,
                sort_keys=True,
                indent=None if name == "validation" else 2,
                allow_nan=False,
            )
            + "\n"
        )
    print(
        {k: v for k, v in summary.items() if k not in ("fit", "pairs", "family_counts")}
    )
    print({v: r["rank"] for v, r in raw["ranks"].items()})


if __name__ == "__main__":
    main()
