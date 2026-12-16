"""Run with python -m orthogonal_1b_8b_bridge_gate.capture_open_splits from the study parent."""

# Set thread limits and the MPS fallback before importing Torch.
# ruff: noqa: E402
import fcntl
import gc
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import anchors, panel

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / ".local_agent_state"
STATE = LOCAL / "refinement_state" / HERE.name
CAPTURES = STATE / "open_captures"
CACHE = STATE / "hf" / "hub"
LOCK = LOCAL / "overnight" / "mps.lock"
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[key] = "4"
os.environ.update(
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    TOKENIZERS_PARALLELISM="false",
    HF_HOME=str(STATE / "hf"),
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
)

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from transformers import AutoModelForCausalLM

from . import observables as obs

torch.set_num_threads(4)

CODER = "Qwen/Qwen2.5-Coder-3B"
MATH = "Qwen/Qwen2.5-Math-1.5B"
SMOL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
TINY = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
MAMBA = "state-spaces/mamba-1.4b-hf"
LADDER = [f"Qwen/Qwen2.5-{size}B" for size in ("0.5", "1.5", "3")]


def revisions() -> dict[str, str]:
    data = json.loads((HERE / "revisions.json").read_text())
    pins: dict[str, str] = {
        k: data["open"][k] for k in (CODER, MATH, SMOL, TINY, MAMBA, *LADDER)
    }
    if (
        set(pins) != {CODER, MATH, SMOL, TINY, MAMBA, *LADDER}
        or data["sealed"]
        != {"Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796"}
        or not all(re.fullmatch("[a-f0-9]{40}", r) for r in pins.values())
    ):
        raise ValueError("Unexpected cohort or revision")
    return pins


def inputs() -> tuple[list[panel.Item], list[str]]:
    opened = panel.load_open_splits()
    if {k: len(v) for k, v in opened.items()} != {
        "screen": 150,
        "probe": 300,
        "fit": 300,
        "val": 375,
    }:
        raise ValueError("Unexpected panel")
    groups = anchors.CALIBRATION, anchors.UNSEEN_GENERAL, anchors.UNSEEN_TECHNICAL
    if tuple(map(len, groups)) != (64, 32, 32) or any(
        i.split != k or i.choices != tuple("ABCD")
        for k, rows in opened.items()
        for i in rows
    ):
        raise ValueError("Unexpected anchors or choices")
    return [i for rows in opened.values() for i in rows], sum(groups, [])


def reserve(gib: int = 22) -> None:
    free = shutil.disk_usage("/Users/max").free / 2**30
    print(f"free {free:.3f} GiB", flush=True)
    if free < gib:
        raise OSError(f"Need {gib} GiB free")


@contextmanager
def exclusive() -> Iterator[None]:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        reserve()
        yield


def target(repo: str) -> Path:
    return CAPTURES / (repo.replace("/", "--") + ".safetensors")


def download(repo: str, revision: str, folder: Path) -> Path:
    if revisions().get(repo) != revision:
        raise ValueError("Checkpoint outside open cohort")
    names = ["config.json", "model.safetensors"]
    if repo in (CODER, LADDER[-1], MAMBA):
        names = [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ]
    for name in names:
        print("fetch", repo, name, flush=True)
        path = hf_hub_download(repo, name, revision=revision, cache_dir=folder)
    return Path(path).parent


def capture(
    repo: str,
    metadata: dict[str, str],
    tok: Tokenizer,
    vocab: dict[str, int],
    words: list[str],
    items: list[panel.Item],
    prose: list[str],
) -> None:
    path = target(repo)
    if path.exists():
        with safe_open(path, framework="pt") as f:
            if f.metadata() != metadata:
                raise ValueError(f"Capture inputs changed for {repo}")
        return
    print("waiting", repo, flush=True)
    with exclusive(), tempfile.TemporaryDirectory(dir=STATE, prefix="weights-") as tmp:
        try:
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS required")
            folder = download(repo, metadata["revision"], Path(tmp))
            model: Any = AutoModelForCausalLM.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32 if repo == MAMBA else torch.bfloat16,
            )
            model.eval().to("mps:0")
            try:
                tensors = obs.collect(
                    model, tok, vocab, words, [i.prompt for i in items], prose
                )
            finally:
                del model
            temp = path.with_suffix(".tmp")
            save_file(tensors, temp, metadata=metadata)
            temp.replace(path)
            print("saved", path, flush=True)
        finally:
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    reserve()
    time.sleep(1)


def metadata(
    repo: str,
    revision: str,
    words: list[str],
    items: list[panel.Item],
    prose: list[str],
) -> dict[str, str]:
    return dict(
        repo=repo,
        revision=revision,
        lexicon=json.dumps(words),
        item_ids=json.dumps([i.item_id for i in items]),
        input_sha256=hashlib.sha256(
            json.dumps([[i.prompt for i in items], prose]).encode()
        ).hexdigest(),
        anchor_groups="calibration:64,general:32,technical:32",
        schema="1",
    )


SPECIALISTS = (CODER, MATH, SMOL)
DOMAINS = panel.DOMAINS
SPLITS = ("screen", "val")
NAMES = ("Python", "SQL", "Math", "Clinical", "Logic")


def score(
    items: list[panel.Item], indices: list[int], data: dict[str, torch.Tensor]
) -> tuple[dict[str, Any], set[int]]:
    answers = []
    for i in indices:
        item = items[i]
        if item.split not in SPLITS or item.answer is None:
            raise ValueError("Only screen and validation have audit scores")
        answers.append(item.choices.index(item.answer))
    predictions = data["prediction"][indices]
    hits = {
        i
        for i, p, a in zip(indices, predictions.tolist(), answers, strict=True)
        if p == a
    }
    # Under random within-family permutations, a guess succeeds with the
    # empirical frequency of its letter among that family's answer keys.
    counts: dict[str, Counter[int]] = defaultdict(Counter)
    families = [items[i].cluster_id for i in indices]
    for family, key in zip(families, answers, strict=True):
        counts[family][key] += 1
    expected = sum(
        counts[f][p] / counts[f].total()
        for f, p in zip(families, predictions.tolist(), strict=True)
    )
    n = len(indices)
    return dict(
        n=n,
        correct=len(hits),
        family_permutation_accuracy=expected / n,
        accuracy=len(hits) / n,
        byte_nll=data["byte_nll"][indices, answers].double().mean().item(),
        choice_entropy=data["choice_entropy"][indices].double().mean().item(),
        prediction_counts=predictions.bincount(minlength=4).tolist(),
    ), hits


def comparison(hits: dict[str, set[int]], n: int) -> dict[str, Any]:
    best = max(map(len, hits.values()))
    trio = {k: hits[k] for k in SPECIALISTS}
    top = max(map(len, trio.values()))
    return dict(
        max_accuracy=best / n,
        below_95_percent=best / n < 0.95,
        specialist_leaders=[k for k, v in trio.items() if len(v) == top],
        specialist_union_correct=len(set.union(*trio.values())),
        specialist_best_correct=top,
        specialist_unique_correct={
            k: len(v.difference(*(s for r, s in trio.items() if r != k)))
            for k, v in trio.items()
        },
    )


def audit(
    items: list[panel.Item],
    prose: list[str],
    tokens: dict[str, Tokenizer],
    vocabs: dict[str, dict[str, int]],
    words: list[str],
) -> None:
    models: dict[str, Any] = {}
    hits: dict[tuple[str, str], dict[str, set[int]]] = {}
    for repo, rev in revisions().items():
        path = target(repo)
        with safe_open(path, framework="pt") as f:
            if f.metadata() != metadata(repo, rev, words, items, prose):
                raise ValueError("Mismatched capture metadata")
            data = {k: f.get_tensor(k) for k in f.keys()}
        lengths = [
            len(tokens[repo].encode(p, add_special_tokens=False).ids) - 1 for p in prose
        ]
        obs.validate(data, len(items), lengths)
        for field, strings in (("lexicon_ids", words), ("choice_ids", list("ABCD"))):
            if data[field].tolist() != [vocabs[repo][x] for x in strings]:
                raise ValueError("Mismatched token IDs")
        record: dict[str, Any] = dict(
            revision=rev,
            capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            anchor_tokens=sum(lengths),
        )
        for split in SPLITS:
            record[split] = {}
            for domain in DOMAINS:
                ids = [
                    i
                    for i, x in enumerate(items)
                    if (x.split, x.domain) == (split, domain)
                ]
                metrics, correct = score(items, ids, data)
                record[split][domain] = metrics
                hits.setdefault((split, domain), {})[repo] = correct
        models[repo] = record
    comparisons = {
        s: {d: comparison(hits[s, d], 30 if s == "screen" else 75) for d in DOMAINS}
        for s in SPLITS
    }
    repeated = {
        d: leaders[0].split("/")[-1]
        for d in DOMAINS
        if len(leaders := comparisons["screen"][d]["specialist_leaders"]) == 1
        and leaders == comparisons["val"][d]["specialist_leaders"]
    }
    report = dict(
        models=models,
        comparisons=comparisons,
        repeated_sole_leaders=repeated,
        splits=dict(screen=150, probe=300, fit=300, val=375),
        anchors=[64, 32, 32],
        lexicon_size=len(words),
        lexicon_sha256=hashlib.sha256(json.dumps(words).encode()).hexdigest(),
        input_sha256=metadata(repo, rev, words, items, prose)["input_sha256"],
        versions={
            k: version(k)
            for k in (
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
                "huggingface_hub",
            )
        },
        device="mps:0",
        threads=4,
    )
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    base = folder / "open_split_competence_audit"
    base.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    base.with_suffix(".md").write_text(markdown(models, comparisons, repeated))


def markdown(
    models: dict[str, Any],
    comparisons: dict[str, dict[str, dict[str, Any]]],
    repeated: dict[str, str],
) -> str:
    lines = [
        "# Open split competence audit",
        "",
        "Each cell gives accuracy and mean negative log probability in nats per correct answer byte. "
        "Each continuation is one ASCII letter after the fixed prompt. We use full vocabulary probabilities. "
        "Argmax selects the first maximum in ABCD order. Uniform guessing gives 25% expected accuracy.",
        "",
    ]
    for split, n in zip(SPLITS, (30, 75), strict=True):
        lines.extend(
            [
                f"## {'Screen' if split == 'screen' else 'Validation'} ({n} items per domain)",
                "",
                "| Model | " + " | ".join(NAMES) + " |",
                "|---|" + "---:|" * 5,
            ]
        )
        for repo, record in models.items():
            row = [
                f"{cell['accuracy']:.1%} / {cell['byte_nll']:.3f}"
                for cell in record[split].values()
            ]
            lines.append("| " + repo.split("/")[-1] + " | " + " | ".join(row) + " |")
        high = [comparisons[split][d]["max_accuracy"] for d in DOMAINS]
        lines.extend(
            [
                "",
                "| Maximum | " + " | ".join(NAMES) + " |",
                "|---|" + "---:|" * 5,
                "| Accuracy | " + " | ".join(f"{x:.1%}" for x in high) + " |",
                "",
            ]
        )
    sql = [comparisons[s]["relational_sql"]["max_accuracy"] for s in SPLITS]
    lines.extend(
        [
            "## Ceiling and specialist comparisons",
            "",
            f"SQL peaked at {sql[0]:.1%} on screen and {sql[1]:.1%} on validation. "
            + (
                "Both are below the 95% ceiling criterion."
                if max(sql) < 0.95
                else "The 95% ceiling criterion failed."
            )
            + " The earlier SQL panel reached 100%. The panels differ, so this comparison describes task difficulty.",
            "",
            "The table compares Coder, Math and SmolLM2 on validation. Unique counts credit a model only when both others miss. "
            "The union counts questions at least one model answered correctly. Selecting the right model per item would require an oracle.",
            "",
            "| Domain | Leader among three | Best correct | Union correct | Coder unique | Math unique | SmolLM2 unique |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    names = dict(zip(SPECIALISTS, ("Coder", "Math", "SmolLM2"), strict=True))
    for d, name in zip(DOMAINS, NAMES, strict=True):
        c = comparisons["val"][d]
        row = [
            name,
            ", ".join(names[r] for r in c["specialist_leaders"]),
            str(c["specialist_best_correct"]),
            str(c["specialist_union_correct"]),
            *(str(v) for v in c["specialist_unique_correct"].values()),
        ]
        lines.append("| " + " | ".join(row) + " |")
    wins = [
        f"{name} ({repeated[d]})"
        for name, d in zip(NAMES, DOMAINS, strict=True)
        if d in repeated
    ]
    expected = {
        DOMAINS[0]: CODER,
        DOMAINS[1]: CODER,
        DOMAINS[2]: MATH,
        DOMAINS[3]: SMOL,
    }
    matched = sum(repeated.get(d) == r.split("/")[-1] for d, r in expected.items())
    lines.extend(
        [
            "",
            ("The outright leader repeated across splits in " + ", ".join(wins) + ".")
            if wins
            else "No specialist led outright in the same domain on both splits.",
            f"The proposed assignments (Coder for Python and SQL, Math for math, SmolLM2 for clinical) matched the sole leader on both splits in {matched} of four domains.",
            "Each split samples only two families per domain. Shared errors, letter preferences and sampling variation limit what these rankings can establish about specialization.",
            "",
            "## Letter preferences",
            "",
            "The table gives validation accuracy minus the expected accuracy after randomly permuting answer keys within each question family, in percentage points. "
            "This preserves each model's letter preferences and each family's answer frequencies. A model that always chooses one letter within a family scores zero after this adjustment.",
            "",
            "| Model | " + " | ".join(NAMES) + " |",
            "|---|" + "---:|" * 5,
        ]
    )
    for repo in models:
        short = repo.split("/")[-1]
        cells = [
            f"{100 * (v['accuracy'] - v['family_permutation_accuracy']):+.1f}"
            for v in models[repo]["val"].values()
        ]
        lines.append("| " + short + " | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Scores near zero can arise from a fixed letter preference even when raw accuracy exceeds 25%. Clearing the ceiling test alone cannot establish competence.",
            "",
            "## Capture conventions",
            "",
            "All eight checkpoints saw the same 1,125 open prompts without chat templates or added special tokens. "
            "Each fingerprint centers 4,096 logits over the shared UTF-8 continuations. "
            "Choice entropy conditions on ABCD. Prediction counts follow that order. "
            "Anchor losses predict every token after the first in each of 64 calibration, 32 general and 32 technical passages.",
            "",
            "Transformers used bfloat16 and Mamba used float32. Probability calculations used float32. "
            "The JSON report records checkpoint revisions, input and capture hashes, letter counts and per-domain metrics.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    CAPTURES.mkdir(parents=True, exist_ok=True)
    pins = revisions()
    items, prose = inputs()
    tokenizers = {}
    for repo, revision in pins.items():
        name = try_to_load_from_cache(
            repo, "tokenizer.json", revision=revision, cache_dir=CACHE
        )
        if not isinstance(name, str):
            with exclusive():
                name = hf_hub_download(
                    repo, "tokenizer.json", revision=revision, cache_dir=CACHE
                )
        tokenizers[repo] = Tokenizer.from_file(name)
    vocabs = {r: obs.vocabulary(t) for r, t in tokenizers.items()}
    words = obs.shared_words(vocabs)
    print("shared", len(words), "threads", torch.get_num_threads(), flush=True)
    for repo, revision in pins.items():
        meta = metadata(repo, revision, words, items, prose)
        capture(repo, meta, tokenizers[repo], vocabs[repo], words, items, prose)
    audit(items, prose, tokenizers, vocabs, words)
    reserve(25)


if __name__ == "__main__":
    main()
