"""Prepare once, train independent arms, then seal the unseen-family decision."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import load_lots_of_loras_split
from .eval import BENCHMARK_ORDER
from .probes import SFT_V03_TRAINED_MEDIA
from .recon_report import LABEL_EXACT_UPSTREAM, load_official_repro_receipt
from .recon_training import resolve_split
from .released_checkpoint import RELEASED_HYPERMOD_SHA256
from .runtime import (
    chdir_for,
    free_cuda,
    install_optional_import_stubs,
    prefer_sdpa_attention,
    prepare_work_dir,
    set_deterministic,
    setup_import_paths,
    sha256_file,
    write_json_atomic,
)
from .sft_bank import (
    INPUTS,
    ORIGIN,
    backbone,
    build_bank,
    digest,
    load_artifact,
    read_manifest,
    settings,
    unpack,
)
from .sft_gate import sft_gate
from .sft_steps import StepCheckpoint
from .sft_training import dev_scores, train_medium

PARAMETERS = 55_424_000
GATE = "sft_dev_gate_receipts.json"
SUMMARY = "sft_summary.json"


def select_arms(spec: str, *, evaluation: bool = False) -> tuple[str, ...]:
    roster = SFT_V03_TRAINED_MEDIA
    if evaluation:
        roster = (*roster, "origin")
    elif spec in ("none", "finalize"):
        return ()
    if spec == "all":
        return roster
    names = tuple(x.strip() for x in spec.split(","))
    if len(set(names)) != len(names) or not set(names) <= set(roster):
        raise ValueError(f"Invalid arm list {spec!r}.")
    return names


def _arm_record(folder: Path, identity: str) -> dict:
    record = json.loads((folder / "dev_eval.json").read_text())
    if (
        record["identity"] != identity
        or record["hypermod_sha256"] != sha256_file(folder / "hypermod.pt")
        or record["training_stats"]["trainable_params"] != PARAMETERS
    ):
        raise ValueError(f"Incompatible or changed arm {folder.name}.")
    return record


def train_arms(
    root: Path,
    manifest: Mapping,
    split: Mapping,
    names: tuple,
    on_commit: Callable,
) -> None:
    config = manifest["config"]
    bank_id = digest(manifest)
    model = None
    for name in names:
        folder = root / "arms" / name
        identity = digest([bank_id, name])
        if (folder / "dev_eval.json").exists():
            _arm_record(folder, identity)
            continue
        if model is None:
            data = load_artifact(root / "bank", manifest, INPUTS)
            examples = unpack(data["examples"])
            model = backbone(
                config["seed"], manifest["pad_token_id"], manifest["backbone_revision"]
            )
        embeddings = data["conditioning"][name]
        path = folder / "hypermod.pt"
        checkpoint = StepCheckpoint(
            folder, identity, config["checkpoint_every"], on_commit
        )
        hypermod, stats = train_medium(
            model,
            split["train"],
            examples,
            embeddings,
            split=split,
            steps=config["sft_steps"],
            seed=config["seed"],
            path=path,
            checkpoint=checkpoint,
            lr=config["lr"],
            warmup_frac=config["warmup_frac"],
        )
        if stats["trainable_params"] != PARAMETERS:
            raise ValueError("Unexpected trainable parameter count.")
        losses, diversity = dev_scores(
            model, split["dev"], examples, hypermod, embeddings
        )
        write_json_atomic(
            folder / "dev_eval.json",
            {
                "identity": identity,
                "task_nll": losses,
                "diversity": diversity,
                "training_stats": stats,
                "hypermod_sha256": sha256_file(path),
            },
        )
        on_commit()
        del hypermod
        free_cuda()


def aggregate(root: Path, manifest: Mapping, split: Mapping) -> tuple[dict, dict]:
    config = manifest["config"]
    bank_id = digest(manifest)
    origin = root / "bank" / ORIGIN
    if sha256_file(origin) != manifest["sha256"][ORIGIN]:
        raise ValueError("Changed adapter-disabled development scores.")
    losses = {"origin": json.loads(origin.read_text())["task_nll"]}
    diversity, training, hashes = {}, {}, {}
    for name in SFT_V03_TRAINED_MEDIA:
        record = _arm_record(root / "arms" / name, digest([bank_id, name]))
        losses[name] = record["task_nll"]
        diversity[name] = record["diversity"]
        training[name] = record["training_stats"]
        hashes[name] = record["hypermod_sha256"]
    counts = {m: row["trainable_params"] for m, row in training.items()}
    groups = [split["groups"][t] for t in split["dev"]]
    gate = sft_gate(losses, groups, diversity, counts, config["seed"])
    passed = gate.pop("gate_passed")
    summary = {
        **config,
        "mode": "train-sft",
        "bank_sha256": bank_id,
        "gate_passed": passed[config["gate_medium"]],
        "arm_gate_passed": passed,
        "training": training,
        "trainable_params": counts,
        "hypermod_sha256": hashes,
        "benchmarks_opened": False,
    }
    receipt = {
        **summary,
        **gate,
        "dev_tasks": split["dev"],
        "groups": groups,
        "task_nll": losses,
        "diversity": diversity,
    }
    return summary, receipt


def verify_official(path: Path | None) -> str:
    """Validate release provenance independently of the requested scoring subset."""
    scores, label = load_official_repro_receipt(path)
    if not path or not scores or label != LABEL_EXACT_UPSTREAM:
        raise ValueError("Expected an official vLLM reproduction receipt.")
    doc = json.loads(path.read_text())
    if (
        doc.get("mode") != "eval-published"
        or doc.get("backend") != "vllm"
        or doc.get("eval_limit") != 0
        or doc.get("checkpoint_sha256") != RELEASED_HYPERMOD_SHA256
        or not set(scores) <= set(BENCHMARK_ORDER)
        or set(doc.get("benchmarks", scores)) != set(scores)
        or any(not 0 <= score <= 100 for score in scores.values())
        or (len(scores) == 1 and not math.isclose(scores.get("openbookqa", 0), 74.4))
    ):
        raise ValueError("Invalid release identity, evaluation or primary score.")
    return sha256_file(path)


def finalize(
    root: Path,
    manifest: Mapping,
    split: Mapping,
    *,
    eval_benchmarks: bool,
    stop_before_benchmarks: bool,
    official_repro_receipt: Path | None,
    eval_arms: str,
    benchmarks: str,
    descs_per_benchmark: int,
    on_commit: Callable,
    score: Callable,
) -> dict:
    summary, receipt = aggregate(root, manifest, split)
    path, output = root / GATE, root / SUMMARY
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("Development decision differs from the sealed receipt.")
        checksum = sha256_file(path)
    else:
        if eval_arms != "all":
            raise ValueError("Finalize the full gate before scoring arm subsets.")
        checksum = write_json_atomic(path, receipt)
    summary["receipts_sha256"] = checksum
    if output.exists():
        prior = json.loads(output.read_text())
        if any(prior[k] != v for k, v in summary.items() if k != "benchmarks_opened"):
            raise ValueError("Summary differs from committed development evidence.")
        summary = prior
    else:
        write_json_atomic(output, summary)
        on_commit()
    if not eval_benchmarks or stop_before_benchmarks or not summary["gate_passed"]:
        return summary
    if (
        sha256_file(path) != checksum
        or json.loads(path.read_text())["gate_passed"] is not True
    ):
        raise ValueError("No committed passing decision.")
    official = verify_official(official_repro_receipt)
    if summary["benchmarks_opened"]:
        if summary["official_sha256"] != official:
            raise ValueError("Changed official reproduction receipt.")
    else:
        summary.update(
            benchmarks_opened=True,
            official_sha256=official,
            official_repro_receipt=str(official_repro_receipt),
        )
        write_json_atomic(output, summary)
        on_commit()
    scores = score(
        root,
        manifest,
        split,
        select_arms(eval_arms, evaluation=True),
        benchmarks,
        descs_per_benchmark,
        checksum,
        on_commit,
    )
    if eval_arms == "all":
        summary["benchmark_scores"] = scores
        write_json_atomic(output, summary)
        on_commit()
    return {**summary, "benchmark_scores": scores}


def run_shards(
    run_dir: Path,
    cache_root: Path,
    *,
    seed: int,
    regime: str,
    sft_steps: int,
    gate_medium: str,
    stop_before_benchmarks: bool,
    eval_benchmarks: bool,
    benchmarks: str,
    descs_per_benchmark: int,
    official_repro_receipt: Path | None,
    on_commit: Callable,
    n_descs: int,
    arms: str,
    eval_arms: str,
    lr: float,
    warmup_frac: float,
    checkpoint_every: int,
) -> dict:
    names = select_arms(arms)
    select_arms(eval_arms, evaluation=True)
    if (
        min(sft_steps, n_descs, checkpoint_every, descs_per_benchmark) < 1
        or not 0 < lr < math.inf
        or not 0 <= warmup_frac < 1
        or gate_medium not in SFT_V03_TRAINED_MEDIA
        or (eval_benchmarks and arms not in ("all", "finalize"))
    ):
        raise ValueError("Invalid SFT schedule, gate medium or scoring stage.")
    config = settings(
        regime,
        seed=seed,
        gate_medium=gate_medium,
        sft_steps=sft_steps,
        n_descs=n_descs,
        lr=lr,
        warmup_frac=warmup_frac,
        checkpoint_every=checkpoint_every,
    )
    doc = load_lots_of_loras_split()
    split = resolve_split(doc, "clean_family_disjoint")
    train, dev = split["train"], split["dev"]
    groups = split["groups"]
    a, b = {groups[t] for t in train}, {groups[t] for t in dev}
    if (len(train), len(a), len(dev), len(b)) != (402, 145, 28, 18) or a & b:
        raise ValueError("Invalid unseen-family split.")
    bank = run_dir / "bank"
    manifest = read_manifest(bank, split, config)
    if manifest is None and arms == "finalize":
        raise ValueError("Missing committed bank.")
    if manifest is not None and arms == "none":
        return {"bank_sha256": digest(manifest), "completed_arms": []}
    setup_import_paths()
    install_optional_import_stubs()
    set_deterministic(seed)
    prefer_sdpa_attention()
    with TemporaryDirectory() as work:
        restore = chdir_for(prepare_work_dir(Path(work)))
        try:
            if manifest is None:
                manifest = build_bank(
                    bank, cache_root, split, doc["adapters"], config, on_commit
                )
            if names:
                train_arms(run_dir, manifest, split, names, on_commit)
                free_cuda()
            if arms in ("all", "finalize"):
                from .sft_benchmarks import _benchmarks

                return finalize(
                    run_dir,
                    manifest,
                    split,
                    eval_benchmarks=eval_benchmarks,
                    stop_before_benchmarks=stop_before_benchmarks,
                    official_repro_receipt=official_repro_receipt,
                    eval_arms=eval_arms,
                    benchmarks=benchmarks,
                    descs_per_benchmark=descs_per_benchmark,
                    on_commit=on_commit,
                    score=_benchmarks,
                )
            return {"bank_sha256": digest(manifest), "completed_arms": list(names)}
        finally:
            restore()
