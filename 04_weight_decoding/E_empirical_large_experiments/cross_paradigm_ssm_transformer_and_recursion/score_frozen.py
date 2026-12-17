"""Offline replay, including checks for partial or unauthenticated releases."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).absolute().parent
MANIFEST = "results/dev_freeze_manifest.json"
BINDING = "stage2_scorer/scorer_binding.json"
HELD = "results/heldout.json"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def canonical(data: Record) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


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
    require(sorted(row["questions"]) == sorted(expected), "Question mismatch")
    require(
        result["lm_eval_version"] == "0.4.13"
        and result["n-shot"][task] == (0 if held else 5)
        and result["n-samples"][task]["effective"] == len(ids)
        and result["config"]["gen_kwargs"] == {"max_gen_toks": 1536, "until": []}
        and result["config"]["fewshot_seed"] == 1234
        and bool(result["chat_template_sha"]),
        "Run configuration mismatch",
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
            "claim_key": key,
            "manifest_sha256": digest(root / MANIFEST),
            "verification_key": manifest["verification_key"],
            "task": "arc_challenge",
            "metric": "acc,none",
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
        "Invalid scorer policy",
    )
    for name, expected in manifest["sha256"].items():
        require(digest(root / name) == expected, name)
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
    require(arms["stock"]["score"] >= manifest["stock_floor"] > 0, "Stock floor")
    for name in ("stock", "edit"):
        arm = arms[name]
        verify_score(arm, (root / f"results/{name}.json").read_bytes(), panel, False)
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
        require(
            body["claim"] == {"key": key, "binding_sha256": digest(root / BINDING)},
            "Claim mismatch",
        )
        require(set(body["outputs"]) == {"stock", "edit"}, "Incomplete release")
        for name, result in body["outputs"].items():
            require(
                result["receipt"]["cli_argv"][5].endswith(
                    "/" + arms[name]["checkpoint"]
                ),
                "Wrong checkpoint",
            )
            verify_score(result, result["raw"].encode(), panel, True)
    return manifest


if __name__ == "__main__":
    verify()
    print(
        "Held-out replay verified."
        if (ROOT / HELD).exists()
        else "Development freeze verified. Stage 2 remains sealed."
    )
