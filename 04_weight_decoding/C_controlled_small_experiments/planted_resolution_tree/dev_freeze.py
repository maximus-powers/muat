"""Fit on development teachers and freeze all validation choices before scoring."""

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "planted_resolution_tree"

from behavioral_refinement import DualStateWeightRefiner

from .dataset import CONFIG, Bank, Development, bank, identities, panels, receiver
from .experiments import ARMS, SHORT, counts, evaluate, model_for, mse, summarize, train
from .exploratory import compression, fit_deep, search_selection
from .protocol import (
    DIGEST,
    MANIFEST,
    digest,
    restore,
    save,
    sealed,
    sources,
    write_json,
)
from .witness import check_symmetry, fit_witness, witness_report


def select_arm(
    arm: str, data: Development, training: Bank, validation: Bank
) -> tuple[str, dict[str, Any]]:
    stream = receiver()
    grid = []
    best = float("inf")
    result: dict[str, Any] = {}
    for rate in sorted(CONFIG["training"]["learning_rates"]):
        net = train(stream, data, training, arm, rate)
        values = mse(
            stream, net, data.probes, validation.z, data.val, validation.y, SHORT
        )
        score = float(values.mean())
        grid.append({"learning_rate": rate, "score": score, "mse": summarize(values)})
        if score < best:
            best = score
            result = {
                "learning_rate": rate,
                "score": score,
                "checkpoint": save(arm, net),
                **counts(net),
            }
    print(arm, best, flush=True)
    return arm, {**result, "grid": grid}


def main() -> None:
    start = perf_counter()
    sealed()
    if MANIFEST.exists() or DIGEST.exists():
        raise FileExistsError("Preserve the existing freeze")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    binding = sources()
    data, _ = panels()
    keys = identities()
    stream = receiver()
    training = bank(stream, data, keys["train"], data.fit)
    validation = bank(stream, data, keys["val"], data.val)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [
            pool.submit(select_arm, arm, data, training, validation) for arm in ARMS
        ]
        witness = fit_witness(data.probes, data.fit)
        deep, fit_stats = fit_deep(stream, data.fit, keys["mlp_val"])
        selected = dict(job.result() for job in jobs)
    models = {arm: model_for(arm) for arm in ARMS}
    checkpoints = {arm: row["checkpoint"] for arm, row in selected.items()}
    for name, net in models.items():
        restore(name, net, checkpoints)
    checkpoints.update(
        {"witness_" + k: save("witness_" + k, v) for k, v in witness.items()}
    )
    checkpoints["mlp_val"] = save("mlp_val", deep)
    dual = models["dual_state"]
    assert isinstance(dual, DualStateWeightRefiner)
    report = {
        "config": CONFIG,
        "stage": "development",
        "test_teachers_evaluated": 0,
        "test_queries_evaluated": 0,
        "source_sha256": binding,
        "checkpoint_sha256": checkpoints,
        "torch": torch.__version__,
        "query_sha256": data.hashes,
        "teacher_ids": keys,
        "competence": {
            "train": training.skill.tolist(),
            "val": validation.skill.tolist(),
            "exclusions": 0,
        },
        "planted_prefix_mse": {
            "train": training.planted_mse.mean(0).tolist(),
            "val": validation.planted_mse.mean(0).tolist(),
        },
        "selection": selected,
        "validation": evaluate(stream, models, data.probes, data.val, validation),
        "witness_fit": check_symmetry(data.probes, data.fit),
        "witness": witness_report(witness, data.probes, data.val),
        "prefix_depth_compression": {
            **compression(stream, dual, deep, data.probes, data.val),
            **fit_stats,
        },
        "candidate_block_beam_search": search_selection(stream, dual, data, validation),
    }
    sealed()
    if sources() != binding:
        raise ValueError("Sources changed during training")
    write_json(MANIFEST, report)
    DIGEST.write_text(f"{digest(MANIFEST)}  {MANIFEST.name}\n")
    print(DIGEST.read_text(), f"{perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
