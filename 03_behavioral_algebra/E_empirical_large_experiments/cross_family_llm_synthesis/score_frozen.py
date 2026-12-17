"""Offline replay, including checks for partial or unauthenticated releases."""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
from datetime import datetime, timedelta
from hashlib import sha256
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).absolute().parent
MANIFEST = "results/dev_freeze_manifest.json"
BINDING = "stage2_scorer/scorer_binding.json"
HELD = "results/heldout.json"


def authorization_pin() -> str:
    """Read the shared pin without importing Modal during offline replay."""
    source = (
        ROOT.parents[2]
        / "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis/custody.py"
    )
    (pin,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_bytes()).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "AUTHORIZED_HUMAN_TOKEN_SHA256"
            for t in node.targets
        )
    ]
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Invalid authorization pin")
    return pin


AUTHORIZED_HUMAN_TOKEN_SHA256 = authorization_pin()
# This UUID appears in historical receipts. It cannot authorize a new release.
REVOKED_TOKEN_SHA256 = (
    "a5474fbe8a1cc9f2479d922c38b902bfebdd14847f7018c90243fbcc83473f1e"
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def canonical(data: Record) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def package_inventory(repo: Path) -> dict[str, str]:
    return {
        str(p.relative_to(repo)): digest(p)
        for pkg in (
            "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
            "03_behavioral_algebra/behavioral-algebra/src",
            "04_weight_decoding/weight-decoding/src",
        )
        for p in (repo / pkg).rglob("*.py")
    }


def utc(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    require(stamp.utcoffset() == timedelta(0), "Expected UTC")
    return stamp


def approval_record(study: str, key: str, binding: str, auth: str) -> Record:
    require(key == f"{study}:upstream_v1:stage2", "Wrong approval key")
    require(
        isinstance(auth, str)
        and bool(re.fullmatch("[0-9a-f]{64}", auth))
        and auth != sha256(b"").hexdigest(),
        "Missing authorization",
    )
    message = f"muat-stage2-approval:v1:{study}:{key}:{binding}:{auth}"
    commitment = sha256(message.encode("utf-8")).hexdigest()
    require(auth not in (binding, commitment), "Authorization collision")
    return {
        "study": study,
        "key": key,
        "binding_sha256": binding,
        "authorization_sha256": auth,
        "approval_binding_sha256": commitment,
    }


def verify_custody(body: Record, key: str, binding: str, manifest: str = "") -> None:
    require(bool(re.fullmatch("[0-9a-f]{64}", manifest)), "Missing manifest commitment")
    claim = body["claim"]
    lock = body["lock"]
    owner = body.get("owner_id")
    auth = body.get("authorization_sha256", "")
    require(
        auth not in (manifest, owner, lock.get("claim_sha256")),
        "Authorization collision",
    )
    approval = approval_record(
        key.removesuffix(":upstream_v1:stage2"), key, binding, auth
    )
    require(
        isinstance(owner, str)
        and bool(re.fullmatch("[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}", owner)),
        "Invalid owner",
    )
    require(
        auth == AUTHORIZED_HUMAN_TOKEN_SHA256 and auth != REVOKED_TOKEN_SHA256,
        "Unauthorized receipt",
    )
    require(
        len(
            {
                auth,
                binding,
                manifest,
                approval["approval_binding_sha256"],
                body.get("approval_sha256"),
                lock.get("claim_sha256"),
                body.get("lock_sha256"),
            }
        )
        == 7,
        "Digest collision",
    )
    require(body.get("approval") == approval, "Approval mismatch")
    identity = {
        **approval,
        "owner_id": owner,
        "manifest_sha256": manifest,
        "approval_sha256": sha256(canonical(approval)).hexdigest(),
    }
    require(
        all(
            body.get(k) == claim.get(k) == lock.get(k) == v for k, v in identity.items()
        ),
        "Custody mismatch",
    )
    require(
        lock["claim_sha256"] == sha256(canonical(claim)).hexdigest()
        and body["lock_sha256"] == sha256(canonical(lock)).hexdigest(),
        "Commitment mismatch",
    )
    require(
        utc(claim["claimed_at_utc"]) <= utc(lock["locked_at_utc"]),
        "Lock precedes claim",
    )


def paired(stock: Record, edit: Record) -> Record:
    """Percentile interval from 10,000 paired resamples and two-sided exact sign test."""
    require(stock["questions"] == edit["questions"], "Unpaired questions")
    require(
        utc(stock["evaluated_at_utc"]) < utc(edit["started_at_utc"]),
        "Stock must precede edit",
    )
    differences = [
        b - a for a, b in zip(stock["outcomes"], edit["outcomes"], strict=True)
    ]
    rng = random.Random(1729)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10000))
    wins = differences.count(1)
    losses = differences.count(-1)
    m = wins + losses
    return {
        "delta": sum(differences) / n,
        "ci95": [samples[249], samples[9749]],
        "p": min(1.0, 2 * sum(comb(m, k) for k in range(min(wins, losses) + 1)) / 2**m),
    }


def authenticate(public: str, body: Record, signature: str) -> None:
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "public").write_text(public)
        (path / "body").write_bytes(canonical(body))
        (path / "signature").write_bytes(bytes.fromhex(signature))
        subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                "public",
                "-rawin",
                "-in",
                "body",
                "-sigfile",
                "signature",
            ],
            cwd=path,
            check=True,
            capture_output=True,
        )


def verify_score(row: Record, raw: bytes, screen: Record, held: bool) -> None:
    require(sha256(raw).hexdigest() == row["json_sha256"], "Upstream JSON changed")
    result = json.loads(raw)
    task = "arc_challenge" if held else "gsm8k"
    metric = "acc,none" if held else "exact_match,flexible-extract"
    ids = sorted(map(int, screen["reserved"])) if held else list(range(64))
    expected = [screen["reserved"][str(i)] for i in ids] if held else screen["dev"]
    require(row["questions"] == expected, "Question mismatch")
    require(
        result["lm_eval_version"] == "0.4.13"
        and result["n-shot"][task] == (0 if held else 5)
        and result["n-samples"][task]["effective"] == len(ids)
        and result["config"]["gen_kwargs"] == {"max_gen_toks": 1536, "until": []}
        and result["config"]["fewshot_seed"] == 1234
        and bool(result["chat_template_sha"]),
        "Run configuration mismatch",
    )
    outcomes = row["outcomes"]
    require(
        len(outcomes) == len(ids)
        and all(type(v) is int and v in (0, 1) for v in outcomes)
        and sum(outcomes) / len(ids) == row["score"],
        "Outcome mismatch",
    )
    require(
        utc(row["started_at_utc"]) <= utc(row["evaluated_at_utc"]),
        "Invalid measurement time",
    )
    rec = row["receipt"]
    args = rec["cli_argv"]
    require(
        rec["upstream_package"] == "lm_eval" and rec["upstream_version"] == "0.4.13",
        "Unexpected harness",
    )
    require(
        args[:5] == ["lm_eval", "run", "--model", "hf", "--model_args"]
        and args[5] == "pretrained=" + result["config"]["model_args"]["pretrained"]
        and args[-1].startswith("/tmp/harness/")
        and args[6:]
        == [
            "--tasks",
            task,
            "--num_fewshot",
            "0" if held else "5",
            "--gen_kwargs",
            "max_gen_toks=1536",
            "until=[]",
            "--apply_chat_template",
            "--batch_size",
            "32",
            "--samples",
            json.dumps({task: ids}),
            "--log_samples",
            "--output_path",
            args[-1],
        ],
        "Unexpected evaluation command",
    )
    require(
        row["metric"] == metric
        and row["score"] == result["results"][task][metric]
        and 0 <= row["score"] <= 1,
        "Metric mismatch",
    )


def verify(root: Path = ROOT) -> Record:
    binding = json.loads((root / BINDING).read_bytes())
    require(binding["manifest_sha256"] == digest(root / MANIFEST), "Manifest mismatch")
    manifest: Record = json.loads((root / MANIFEST).read_bytes())
    key = root.name + ":upstream_v1:stage2"
    require(
        binding["claim_key"] == key and manifest["study"] == root.name, "Study mismatch"
    )
    require(
        binding
        == {
            "authorized_human_token_sha256": AUTHORIZED_HUMAN_TOKEN_SHA256,
            "claim_key": key,
            "manifest_sha256": digest(root / MANIFEST),
            "verification_key": manifest["verification_key"],
            "task": "arc_challenge",
            "stock_floor": 0.25,
            "metric": "acc,none",
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
        "Invalid scorer policy",
    )
    for name, expected in manifest["sha256"].items():
        require(digest(root / name) == expected, name)
    repo = root.parents[2]
    packages = package_inventory(repo)
    require(
        len(packages) == 102 and packages == manifest["packages"],
        "Package inventory mismatch",
    )
    shared = (
        repo
        / "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis"
    )
    for source, expected in manifest["shared"].items():
        require(digest(shared / source) == expected, "Shared source changed")
    panel = json.loads((root / "results/screen.json").read_bytes())
    require(
        len(panel["reserved"]) == 128
        and len(set(panel["dev"])) == 64
        and len(panel["reports"]) == 15,
        "Incomplete panel",
    )
    for row in panel["reports"].values():
        require(
            all(
                row[k] == 0
                for k in [
                    "exact_overlap_count",
                    "ngram_overlap_count",
                    "token_overlap_count",
                    "verbatim50_overlap_count",
                    "ast_overlap_count",
                ]
            )
            and row["max_sim"] < row["tau_decontam"] == 0.5,
            "Contamination",
        )
    arms = manifest["arms"]
    base = arms["stock"]["natural"]["eos_rate"]
    require(arms["stock"]["score"] >= manifest["stock_floor"] == 0.268, "Stock floor")
    for name in ("stock", "edit"):
        arm = arms[name]
        verify_score(arm, (root / f"results/{name}.json").read_bytes(), panel, False)
        require(
            arm["stock_evaluated_at_utc"] == arms["stock"]["evaluated_at_utc"],
            "Stock timestamp mismatch",
        )
        metrics = arm["natural"]
        tokens = json.loads((root / f"results/{name}_tokens.json").read_bytes())
        require(
            metrics == tokens["metrics"]
            and metrics["count"] == len(tokens["rows"])
            and metrics["eos_rate"]
            == sum(tokens["eos"] in row for row in tokens["rows"])
            / len(tokens["rows"]),
            "Natural stop mismatch",
        )
        require(
            arm["receipt"]["cli_argv"][5].endswith("/" + arm["checkpoint"])
            and json.loads((root / f"results/{name}.json").read_bytes())[
                "chat_template_sha"
            ]
            == arm["files"]["chat_template.jinja"],
            "Checkpoint or template mismatch",
        )
        require(
            metrics["count"] >= 64
            and metrics["eos_rate"] >= max(0.5, base - 0.01)
            and 0 <= metrics["repetition_rate"] <= 1,
            "Rollout gate",
        )
        require(
            arm["fc_id"].startswith("fc-") and "model.safetensors" in arm["files"],
            "Missing checkpoint receipt",
        )
    require(
        arms["stock"]["files"]["model.safetensors"]
        != arms["edit"]["files"]["model.safetensors"],
        "Unchanged weights",
    )
    require(
        paired(arms["stock"], arms["edit"]) == manifest["paired"],
        "Paired results mismatch",
    )
    held = root / HELD
    extras = {
        p.name
        for p in (root / "results").iterdir()
        if p.name.startswith(("heldout", "lock", "claim", "unseal"))
    }
    require(extras == ({"heldout.json"} if held.exists() else set()), "Partial release")
    if held.exists():
        record = json.loads(held.read_bytes())
        body = record["body"]
        authenticate(binding["verification_key"], body, record["signature"])
        verify_custody(body, key, digest(root / BINDING), binding["manifest_sha256"])
        require(set(body["outputs"]) == {"stock", "edit"}, "Incomplete release")
        for name, result in body["outputs"].items():
            require(
                result["receipt"]["cli_argv"][5].endswith(
                    "/" + arms[name]["checkpoint"]
                ),
                "Wrong checkpoint",
            )
            verify_score(result, result["raw"].encode(), panel, True)
        stock = body["outputs"]["stock"]
        require(
            stock["score"] >= 0.25
            and body["stock_evaluated_at_utc"] == stock["evaluated_at_utc"]
            and utc(body["lock"]["locked_at_utc"]) <= utc(stock["started_at_utc"]),
            "Invalid stock gate",
        )
        require(
            paired(stock, body["outputs"]["edit"]) == body["paired"],
            "Held comparison mismatch",
        )
    return manifest


if __name__ == "__main__":
    verify()
    print(
        "Held-out replay verified."
        if (ROOT / HELD).exists()
        else "Development freeze verified. Stage 2 remains sealed."
    )
