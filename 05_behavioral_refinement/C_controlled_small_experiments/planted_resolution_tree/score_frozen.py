"""One-time held-out evaluation requiring an independently supplied freeze digest."""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "planted_resolution_tree"

from behavioral_refinement import DualStateWeightRefiner

from .dataset import CONFIG, bank, identities, panels, receiver
from .experiments import ARMS, CELLS, evaluate, model_for, refiner
from .exploratory import compression, fit_deep, search_report
from .protocol import RECEIPT, SUMMARY, restore, save, verify, write_json
from .witness import witness_report


def score(expected: str) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = verify(expected)
    keys = identities()
    data, x = panels(scoring=True)
    if (
        x is None
        or data.hashes != manifest["query_sha256"]
        or keys != manifest["teacher_ids"]
    ):
        raise ValueError("Changed splits")
    models = {arm: model_for(arm) for arm in ARMS}
    witness = {arm: refiner(arm, CONFIG["witness"]["seed"]) for arm in CELLS}
    for name, net in models.items():
        restore(name, net, manifest["checkpoint_sha256"])
    for arm, completion in witness.items():
        restore("witness_" + arm, completion, manifest["checkpoint_sha256"])
    dual = models["dual_state"]
    assert isinstance(dual, DualStateWeightRefiner)
    write_json(
        RECEIPT,
        {"manifest_sha256": expected, "started_utc": datetime.now(UTC).isoformat()},
    )
    stream = receiver()
    held = bank(stream, data, keys["test"], x)
    deep, stats = fit_deep(stream, data.fit, keys["mlp_test"])
    report = {
        "manifest_sha256": expected,
        "teacher_ids": keys["test"],
        "competence": held.skill.tolist(),
        "conditioning": evaluate(stream, models, data.probes, x, held),
        "witness": witness_report(witness, data.probes, x),
        "prefix_depth_compression": {
            **compression(
                stream,
                dual,
                deep,
                data.probes,
                x,
                manifest["prefix_depth_compression"]["selected_depth"],
            ),
            **stats,
            "checkpoint_sha256": save("mlp_test", deep),
        },
        "candidate_block_beam_search": search_report(
            stream,
            dual,
            data,
            held,
            x,
            manifest["candidate_block_beam_search"]["selected"],
        ),
    }
    write_json(SUMMARY, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unseal-sha256", required=True)
    score(parser.parse_args().unseal_sha256)
