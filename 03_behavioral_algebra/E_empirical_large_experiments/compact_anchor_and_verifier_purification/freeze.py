"""Bind the tested source, local captures, native rows and development tables."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import load_file

from contrasts import PLAN, bootstrap
from problems import COUNTS, anchors, development, verify
from report import report
from resources import CLAIM, HERE, PINS, STATE, digest, tokenizer, write
from score_frozen import BINDING, MANIFEST, PROGRAM, SCORER, preflight


def sums(root: Path, paths: list[Path], name: str) -> None:
    (root / name).write_text(
        "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths))
    )


def freeze() -> None:
    if CLAIM.exists() or (STATE / "final").exists():
        raise PermissionError("Cannot freeze after release")
    torch.set_num_threads(4)
    val = development()[448:]
    branch = load_file(STATE / "branches.safetensors")["accepted"]
    if branch.shape != (256, 256) or not torch.all(branch.sum(1) == 1):
        raise ValueError("Invalid verifier receipt")
    lex = json.loads((STATE / "lexicon.json").read_text())
    if len(set(lex["words"])) != 4096 or any(
        len(set(lex["ids"][k])) != 4096 for k in PINS
    ):
        raise ValueError("Lexicon mismatch")
    reports = [
        HERE / "results/validation.json",
        HERE / "results/validation_contrasts.json",
        HERE / "results/validation_native.json",
    ]
    out = load_file(STATE / "validation.safetensors")
    write(reports[1], bootstrap(out, torch.tensor([verify(p) for p in val])))
    counts = HERE / "results/validation_digit_counts.json"
    write(
        counts,
        {
            "reference": torch.bincount(
                torch.tensor([verify(p) for p in val]), minlength=4
            ).tolist(),
            "predictions": {
                k: torch.bincount(z.argmax(1), minlength=4).tolist()
                for k, z in out.items()
            },
        },
    )
    reports.append(counts)
    report()
    reports.append(HERE / "results/validation.md")
    native = json.loads(reports[0].read_text())["native"]
    full = json.loads(reports[2].read_text())
    if set(full) != set(native) or any(
        abs(full[k]["full_vocab_ppl"] - native[k]["ppl"]) > 0.001 for k in native
    ):
        raise ValueError("Missing native audit")
    local = ["lexicon.json", "branches.safetensors", "validation.safetensors"] + [
        f"{k}.safetensors" for k in set(PINS) | set(native)
    ]
    captures = {k: json.loads((STATE / f"{k}.json").read_text()) for k in PINS}
    if any(
        r["rows"] != 640 or r["sha256"] != digest(STATE / f"{k}.safetensors")
        for k, r in captures.items()
    ):
        raise ValueError("Capture mismatch")
    # Reconstruct the token sequences from development inputs independently of capture.
    items = development()
    for key, (repo, revision) in PINS.items():
        tok = tokenizer(key)
        prefix = tok.encode(":", add_special_tokens=False)
        decoded = tok.batch_decode(
            [prefix + [i] for i in lex["ids"][key]], clean_up_tokenization_spaces=False
        )
        if decoded != [":" + s for s in lex["words"]]:
            raise ValueError("Nonidentical UTF-8 continuation")
        prompts = [tok.encode(p.prompt, add_special_tokens=False) for p in items]
        general = (
            [tok.encode(p, add_special_tokens=False) for p in anchors()]
            if key == "small"
            else []
        )
        payload = [repo, revision, prompts, general, lex["ids"][key]]
        if (
            hashlib.sha256(json.dumps(payload).encode()).hexdigest()
            != captures[key]["inputs"]
        ):
            raise ValueError("Capture is not the development panel")
    sources = (
        sorted(HERE.glob("*.py")) + reports + [HERE / "pytest.ini", HERE / "ruff.toml"]
    )
    write(
        MANIFEST,
        {
            "pins": PINS,
            "counts": COUNTS,
            "heldout_access": sum(
                int(r["rows"]) - len(items) for r in captures.values()
            ),
            "plan": PLAN,
            "captures": captures,
            "lexicon_size": 4096,
            "branch_checks": branch.numel(),
            "accepted": int(branch.sum()),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                k: version(k)
                for k in (
                    "torch",
                    "transformers",
                    "safetensors",
                    "behavioral-algebra",
                    "huggingface-hub",
                )
            },
            "sources": {str(p.relative_to(HERE)): digest(p) for p in sources},
            "artifacts": {name: digest(STATE / name) for name in local},
        },
    )
    write(
        BINDING,
        {
            "manifest": digest(MANIFEST),
            "program": digest(PROGRAM),
            "claim": str(CLAIM),
            "plan": PLAN,
        },
    )
    stage = [*SCORER.glob("*.py"), SCORER / "README.md", BINDING]
    sums(SCORER, stage, "SHA256SUMS_STAGE2")
    sums(
        HERE,
        sources + [HERE / "README.md", MANIFEST, SCORER / "SHA256SUMS_STAGE2"],
        "SHA256SUMS",
    )
    preflight()


if __name__ == "__main__":
    freeze()
