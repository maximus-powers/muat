"""Study 0.6.0. Fixed development and post-approval rules."""

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results"
STATE = ROOT / ".local_agent_state/overnight"
FACTORS = STATE / "wave5b_factors"
CACHE = STATE / "wave5b_hf_cache"
FREEZE = OUT / "dev_5b_freeze_manifest.json"
V4 = HERE.with_name("transformer_lora_secant_kl_v4")
V3 = HERE.with_name("transformer_lora_conic_multitoken_v3")
V2 = HERE.with_name("transformer_lora_hillclimb_v2")
V1 = HERE.with_name("transformer_lora_synthesis")
PRIOR = V4 / "results/compositional_v4_val_manifest.json"
sys.path[:0] = [str(p) for p in (HERE, V4, V3, V2, V1)]
MODEL = "EleutherAI/pythia-410m"
REV = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
SMALL = "EleutherAI/pythia-70m"
SMALL_REV = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
REF = "Ref70M-FiniteSecant-"
VAL = "Val410M-FiniteSecant-"
LINEAR = "Linear"
TOP = "Top4Refined"
SIGNALS = ["OwnProbe", "MeanProbe", "ShuffledProbe"]
LAMBDAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
STEPS = [[0.125, 0.03125], [0.0625, 0.015625]]
GRID = {
    LINEAR: [{"lambda": x, "mu_kl": 0.0, "steps": []} for x in LAMBDAS],
    TOP: [
        {"lambda": x, "mu_kl": mu, "steps": steps}
        for x in LAMBDAS
        for mu in (0.0, 0.1)
        for steps in STEPS
    ],
}
LOCKED = {REF + k: next(p for p in v if p["lambda"] == 10.0) for k, v in GRID.items()}
DESIGN = {
    "study": "0.6.0",
    "model": MODEL,
    "revision": REV,
    "tokenizer_reference": [SMALL, SMALL_REV],
    "reference_commit": "334d282f502cf632498438f8d8c96c22b2c37a87",
    "block": 23,
    "sites": [
        "attention.query_key_value.Q",
        "attention.query_key_value.V",
        "mlp.dense_4h_to_h",
    ],
    "rank": 8,
    "alpha": 16,
    "adapter_steps": 24,
    "adapter_lr": 0.003,
    "batch": 8,
    "seed": 20261215,
    "optimizer": "AdamW defaults, foreach disabled, CPU seeded initialization, FP32 MPS",
    "grid": GRID,
    "locked": LOCKED,
    "cap": 1.0,
    "refinement_proposals": 16,
    "selection": "First minimum of mean gated own grouped KL across four validation pairs separately for each method.",
    "solver": "Nonnegative ridge, mean squared log shifts over 384 x 33. Top four positive starts by weight, correlation then index. Fixed tail counts against cap. Strict improvement by more than 1e-12 over start then Base, zero on Base ties.",
    "controls": "Mean training probabilities and next unit at matching seed supply both objective and gates.",
    "prefix": "ConditionalPrefix on 64 x 32 position-zero log shifts. AdamW 0.001 for 96 cyclic train steps. First minimum validation byte NLL at 32, 64 or 96.",
    "metrics": "Teacher-forced all answer tokens correct, no EOS. Pool token NLL over component answer bytes including leading space. Average a/b within pairs, then four equal pairs.",
    "contrasts": "Per-pair exact counts and comparator minus refined byte NLL versus Base, matching Linear, MeanProbe, ShuffledProbe, ConditionalPrefix and direct Oracle pair teacher. Oracle is an upper-bound reference only, never selected.",
    "scope": "Paired exploratory lineage scaling. Both teacher and receiver change size.",
}


def configure():
    sys.dont_write_bytecode = True
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "3"
    os.environ.update(
        HF_HOME=str(CACHE),
        HF_HUB_CACHE=str(CACHE),
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_TELEMETRY="1",
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    payload = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(payload + "\n")
    return sha(path)
