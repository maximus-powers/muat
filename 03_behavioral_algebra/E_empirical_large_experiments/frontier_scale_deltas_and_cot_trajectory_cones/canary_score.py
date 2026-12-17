"""Teacher-force open canaries on CPU, without generating answers."""

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.frontier_scale_cones import SingleLayerSafetensorsShardStreamer
from behavioral_fingerprinting.decontamination import (
    per_benchmark_mink_eligibility_matrix,
)

from capture import HERE, STATE, fetch_shard, metadata
from cone_eval.banks import prompt, records
from cone_eval.canaries import CANARIES, canaries, paired
from cone_eval.custody import digest, read


def score(i: int, arm: str = "base") -> dict[str, Any]:
    tok, cfg, info, model, folder = metadata(i)

    if i < 10:
        from transformers import AutoConfig

        label = f"{i}/{arm}"
        folder = STATE / "exports" / label
        expected = read(HERE / "upstream_v1/dev_freeze_manifest.json")["files"][label]
        for filename, sha in expected.items():
            if (
                not filename.endswith(".safetensors")
                and digest(folder / filename) != sha
            ):
                raise ValueError("Changed receiver metadata")
        cfg = AutoConfig.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        info["weights"] = {
            k: v for k, v in expected.items() if k.endswith(".safetensors")
        }

    def fetch(name: str, path: Path) -> None:
        if i < 10:
            import shutil

            shutil.copyfile(folder / name, path)
        else:
            fetch_shard(model, name, path)

    seq = [torch.tensor(tok.encode(t, add_special_tokens=False)) for t in canaries()]
    ids = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
    pos = torch.tensor(
        [(j, k) for j, row in enumerate(seq) for k in range(len(row) - 1)]
    )
    truth = torch.cat([row[1:] for row in seq])
    stream = SingleLayerSafetensorsShardStreamer(
        cfg, folder, info["weights"], fetch, device="cpu"
    )
    out = stream.run(ids, pos, torch.tensor([0, 1]), truth)
    return paired(
        [x.tolist() for x in torch.split(out.truth_logp, [len(row) - 1 for row in seq])]
    )


def validate_prompts() -> None:
    for task, suite in [("gsm8k_cot", "gsm8k"), ("math_500", "math_500")]:
        assert (
            prompt(
                records(task)[
                    read(HERE / "upstream_v1" / "splits.json")["open"]["indices"][task][
                        0
                    ]
                ]
            )
            == CANARIES[suite]
        )


def certificate(rows: dict[str, Any], claims: int) -> dict[str, Any]:
    if claims != 0:
        raise ValueError("Spent evaluation")
    # The package uses <=. This study requires a gap strictly below 2.
    matrix = per_benchmark_mink_eligibility_matrix(
        rows, gap_threshold=math.nextafter(2.0, 0.0)
    )
    report = {
        "pairs": rows,
        "matrix": {
            i: {t: asdict(r[t]) for t in ("gsm8k", "math_500")}
            for i, r in matrix.items()
        },
        "claims": claims,
        "k": 20,
        "gap_threshold": 2,
        "models_sha256": digest(HERE / "models.json"),
    }
    return report


def measure() -> dict[str, Any]:
    import modal

    from cone_eval.custody import SEALED, counts, layout

    registry = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    sealed = counts(HERE, registry)
    if sealed != SEALED:
        raise ValueError("Spent evaluation")
    validate_prompts()
    rows = {str(i): score(i) for i in (11, 10)}
    for label in layout(HERE):
        i, arm = label.split("/")
        rows[label] = score(int(i), arm)
    report = certificate(rows, counts(HERE, registry)["claims"])
    report.update(
        call=modal.current_function_call_id(),
        device="cpu",
        canaries_sha256=digest(HERE / "cone_eval/canaries.py"),
    )
    return report
