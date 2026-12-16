"""Bind the tested source, local captures, native rows and development tables."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import load_file

from capture import encode
from contrasts import PLAN, bootstrap
from problems import COUNTS, development, partition
from references import references
from report import report
from resources import CLAIM, HERE, PINS, STATE, digest, tokenizer, write
from score_frozen import BINDING, MANIFEST, PROGRAM, SCORER, preflight
from training import accepted_pairs


def sums(root: Path, paths: list[Path], name: str) -> None:
    (root / name).write_text(
        "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths))
    )


def freeze() -> None:
    if CLAIM.exists() or (STATE / "final").exists():
        raise PermissionError("Cannot freeze after release")
    torch.set_num_threads(4)
    val = development()[448:]
    branch = accepted_pairs()
    if branch.shape != (256, 4) or not torch.all(branch.sum(1) == 1):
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
    write(reports[1], bootstrap(out, references(val)))
    counts = HERE / "results/validation_digit_counts.json"
    write(
        counts,
        {
            "reference": torch.bincount(references(val), minlength=4).tolist(),
            "predictions": {
                k: torch.bincount(z.argmax(1), minlength=4).tolist()
                for k, z in out.items()
            },
        },
    )
    reports.extend([counts, HERE / "results/pilot_digit_index_diagnostic.json"])
    report()
    reports.append(HERE / "results/validation.md")
    native = json.loads(reports[0].read_text())["native"]
    full = json.loads(reports[2].read_text())
    if set(full) != set(native) or any(
        abs(full[k]["full_vocab_ppl"] - native[k]["ppl"]) > 0.001 for k in native
    ):
        raise ValueError("Missing native audit")
    local = [
        "budget.json",
        "native.json",
        "pairs.json",
        "lexicon.json",
        "branches.safetensors",
        "validation.safetensors",
    ] + [f"{k}.safetensors" for k in set(PINS) | set(native)]
    captures = {k: json.loads((STATE / f"{k}.json").read_text()) for k in PINS}
    if any(
        r["rows"] != 640 or r["sha256"] != digest(STATE / f"{k}.safetensors")
        for k, r in captures.items()
    ):
        raise ValueError("Capture mismatch")
    # Rebuild the exact token sequences and compare to the capture fingerprints.
    items = development()
    heldout = set(partition()["heldout"])
    if any(p.orbit in heldout for p in items):
        raise ValueError("Split overlap")
    for key in PINS:
        tok = tokenizer(key)
        prefix = tok.encode(":", add_special_tokens=False)
        decoded = tok.batch_decode(
            [prefix + [i] for i in lex["ids"][key]], clean_up_tokenization_spaces=False
        )
        if decoded != [":" + s for s in lex["words"]]:
            raise ValueError("Nonidentical UTF-8 continuation")
        if encode(key, items, False)[-1] != captures[key]["inputs"]:
            raise ValueError("Capture is not the development panel")
    sources = (
        sorted(HERE.glob("*.py")) + reports + [HERE / "pytest.ini", HERE / "ruff.toml"]
    )
    write(
        MANIFEST,
        {
            "pins": PINS,
            "counts": COUNTS,
            "heldout_access": sum(p.orbit in heldout for p in items),
            "fit_pair_orbits": partition()["fit_unlabeled"],
            "precision": "BF16 backbone and rotary buffers, FP32 output projection",
            "plan": PLAN,
            "captures": captures,
            "lexicon_size": 4096,
            "budget": json.loads((STATE / "budget.json").read_text()),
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
    sums(HERE, stage, "stage2_scorer/SHA256SUMS_STAGE2")
    sums(
        HERE,
        sources + [HERE / "README.md", MANIFEST, SCORER / "SHA256SUMS_STAGE2"],
        "SHA256SUMS",
    )
    preflight()


if __name__ == "__main__":
    freeze()
