"""Fixed design and input provenance for study 0.5.3."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results"
V3 = HERE.with_name("transformer_lora_conic_multitoken_v3")
REVISION = "ad6e20567f3610ed3ea16a604ce851f53afcbd98"
for folder in (
    V3,
    HERE.with_name("transformer_lora_hillclimb_v2"),
    HERE.with_name("transformer_lora_synthesis"),
):
    sys.path.insert(0, str(folder))

PENALTY = {"part1": 0.0001, "compositional": 10.0}
CAPS = (1.0, 1.5)
KINDS = ("FiniteSecant", "TangentJ0")
SIGNALS = ("OwnProbe", "MeanProbe", "ShuffledProbe")
GRID = [
    {"mu": mu, "steps": steps, "proposal_budget": 8 * len(steps)}
    for steps in ([0.125], [0.125, 0.03125])
    for mu in (0.0, 0.1)
]
PRIMARY = ["OwnProbe/FiniteSecant/1.0/Top4Refined", "OwnProbe/FiniteSecant/1.0/Linear"]
DESIGN = {
    "study": "0.5.3",
    "ridge_penalty": PENALTY,
    "caps": CAPS,
    "grid": GRID,
    "primary_subtraction": PRIMARY,
    "selection": "Lowest mean gated own KL over 4 variants x 2 dictionaries x 2 caps per panel, first grid tie",
    "loss": "Answer NLL in nats per byte. Average a/b first, then average four units equally per panel.",
    "solver": "Squared log shift residual divided by 12672 plus ridge penalty times squared mass vector norm",
    "refinement": "Best strict KL plus mu times squared norm reduction per sweep. Descending initial weight, correlation, ascending index. Minus then plus. Clip to feasible interval. Skip unchanged proposals.",
    "gate": "Keep start unless unpenalized KL falls by more than 1e-12. Emit zero unless winner beats Base by more than 1e-12.",
    "controls": "Use mean training probabilities or next unit at matching replicate, including for both gates.",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    payload = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x") as stream:
        stream.write(payload + "\n")
    return sha(path)


def relative(path):
    return str(path.relative_to(ROOT))


def historical():
    paths = [
        *V3.glob("*.py"),
        *(V3 / f"{n}_{s}.json" for n in PENALTY for s in ("grid", "v3_val_manifest")),
    ]
    for p in paths:
        if (
            subprocess.check_output(
                ["git", "show", f"{REVISION}:{relative(p)}"], cwd=ROOT
            )
            != p.read_bytes()
        ):
            raise ValueError(f"Historical file mismatch {p.name}")
    return {relative(p): sha(p) for p in sorted(paths)}


def sources():
    paths = [*HERE.rglob("*.py")]
    for name in PENALTY:
        for key, expected in read(V3 / f"{name}_v3_val_manifest.json")[
            "sources"
        ].items():
            if key.endswith((".py", ".yaml", "lora_synthesis.json")):
                if sha(ROOT / key) != expected:
                    raise ValueError(f"Source mismatch {key}")
                paths.append(ROOT / key)
    return {relative(p): sha(p) for p in sorted(set(paths))}
