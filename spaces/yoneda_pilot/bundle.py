"""Package completed receipts without exposing private inputs to the workbench."""

import json
import statistics
from pathlib import Path

from stage import sha

OUT = Path("/pilot/release")


def read(path):
    return json.loads((OUT / path).read_text())


def scaling(metrics, swap):
    # Scenario mix is fixed, and only the measured checkpoints supply time constants.
    def timing(k):
        return metrics[k]["warm128_s"] + (metrics[k]["cold_s"] or 0)

    small = statistics.mean(timing(k) for k in ("tiny", "text", "audio", "vision"))
    adapter = statistics.mean(
        timing(k) for k in ("lol_379", "lol_400")
    ) + statistics.mean(swap)
    full = statistics.mean(timing(k) for k in ("base", "olmoe", "qwen"))
    rows = []
    for n in (10000, 50000):
        for strategy in ("Cache one base", "Reload each base"):
            seconds = n * (0.60 * small + 0.30 * adapter + 0.10 * full)
            seconds += (1 if strategy == "Cache one base" else n * 0.30) * metrics[
                "base"
            ]["cold_s"]
            rows.append(
                {
                    "models": n,
                    "policy": strategy,
                    "hours": seconds / 3600,
                    "usd": seconds * 2.4352 / 3600,
                    "per_model": seconds * 2.4352 / (3600 * n),
                }
            )
    return rows


def package():
    metrics = read("metrics.json")
    plan = read("preregistration.json")
    gates = {"encode/" + key: row["pass_gate"] for key, row in metrics.items()}
    for key in ("vision", "audio"):
        if (OUT / f"{key}-bridge.json").exists():
            gates[key + "/retrieval"] = read(key + "-bridge.json")["pass_gate"]
    for key in ("olmoe", "qwen", "tiny"):
        if (OUT / f"{key}-edit.json").exists():
            gates[key + "/edit"] = read(key + "-edit.json")["pass_gate"]
        if (OUT / f"{key}-routes.json").exists():
            route = read(key + "-routes.json")
            gates[key + "/reconstruction"] = route["pass_gate"]
            gates[key + "/alignment"] = route["merge_pass"]
    if (OUT / "lora.json").exists():
        lora = read("lora.json")
        gates["mixed batch and hot swap"] = lora["swap"]["pass_gate"]
        for t, r in lora["tasks"].items():
            gates[t + "/merge"] = r["pass_gate"]
    if (OUT / "transfer.json").exists():
        for t, r in read("transfer.json").items():
            gates[t + "/transfer"] = r["pass_gate"]
    if len(metrics) == 9 and (OUT / "lora.json").exists():
        (OUT / "scaling.json").write_text(
            json.dumps(scaling(metrics, lora["swap"]["swap_seconds"]), indent=2)
        )
    files = {
        p.relative_to(OUT).as_posix(): sha(p)
        for p in OUT.rglob("*")
        if p.is_file()
        and p.name != "manifest.json"
        and p.suffix in (".json", ".safetensors", ".csv")
    }
    assert all(files[k] == v for k, v in plan["artifacts"].items())
    manifest = {
        "version": "Yoneda-v1-pilot",
        "registration": sha(OUT / "preregistration.json"),
        "trunk": files["trunk.safetensors"],
        "files": files,
        "gates": gates,
        "complete": (OUT / "completed.json").exists(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(gates)


if __name__ == "__main__":
    package()
