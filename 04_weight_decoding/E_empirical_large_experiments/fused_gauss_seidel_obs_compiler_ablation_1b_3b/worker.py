"""Worker-local mounts and checks shared by CPU preflight and sealed scoring."""

from __future__ import annotations

import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from panel import audit, opened
from reservation import owns, reserve
from runtime import HERE, KEY, ROOT, STATE, Record, canonical, digest, inventory, read
from score_frozen import BIND, EXPORT, RESULTS, exported, identity, require, verify

LOCK = STATE / "reservation.lock"
OUT = STATE / "heldout"


def claims() -> Any:
    import modal

    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


def live() -> Record:
    import modal

    info = {
        "input": modal.current_input_id(),
        "task": os.environ["MODAL_TASK_ID"],
        "call": modal.current_function_call_id(),
    }
    identity(info)
    return info


def sealed() -> Record:
    counts = {
        "claims": int(claims().contains(KEY)),
        "locks": int(LOCK.exists()),
        "outputs": int(OUT.exists()) + len(list(RESULTS.glob("heldout*"))),
    }
    require(not any(counts.values()), "Spent evaluation")
    return counts


def package_files() -> dict[str, str]:
    from importlib import import_module

    for name in (
        "weight_editing",
        "experiment",
        "behavioral_fingerprinting.decontamination",
    ):
        import_module(name)
    names = {
        "weight_editing",
        "weight_decoding",
        "behavioral_fingerprinting",
        "behavioral_algebra",
    }
    paths = [
        Path(m.__file__).resolve()
        for k, m in list(sys.modules.items())
        if k.partition(".")[0] in names and m is not None and m.__file__
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def mounted(expected: str) -> None:
    import modal

    require(
        ROOT == Path("/opt/muat") and digest(BIND) == expected, "Wrong mount or binding"
    )
    require(
        sys.version_info[:2] == (3, 12)
        and modal.__version__ == "1.7.0"
        and version("transformers") == "4.57.3"
        and os.environ["HF_HUB_OFFLINE"] == "1",
        "Environment mismatch",
    )
    manifest = verify()
    require(package_files() == read(BIND)["packages"], "Package closure")
    require(audit(opened()) == read(HERE / "teachers.json")["split"], "Open split")
    require(
        inventory("receiver") == read(RESULTS / "validation.json")["files"],
        "Receiver snapshot",
    )
    require(
        {p.name: digest(p) for p in sorted((STATE / "open").iterdir()) if p.is_file()}
        == manifest["updates"],
        "Changed updates",
    )


def preflight(expected: str) -> Record:
    import torch
    from runtime import load

    sealed()
    mounted(expected)
    require(not torch.cuda.is_available(), "CPU only")
    model, tok = load("receiver")
    with torch.inference_mode():
        batch = tok(opened()["P_fit"][0], return_tensors="pt")
        require(bool(model(**batch).logits.isfinite().all()), "Receiver forward")
    return sealed() | live() | {"binding": expected, "gpu": 0}


def evaluate(vol: Any, expected: str, human: str) -> str:
    import torch
    from experiment import restore
    from panel import questions
    from receiver import Receiver
    from runtime import CONFIG

    sealed()
    mounted(expected)
    store = claims()
    with torch.inference_mode():
        net = Receiver()
        claim = reserve(vol, store, LOCK, live(), expected, human)
        owns(store, LOCK, claim, live(), expected, human)
        # Disjoint integer interval and prose lexicon. Only constructed after readback.
        texts, labels = questions(100, 128)
        prose = [
            f"{subject} {action}."
            for subject in (
                "Local historians",
                "Volunteer guides",
                "Village teachers",
                "Visiting artists",
            )
            for action in (
                "describe the harbor at dawn",
                "collect photographs of old houses",
                "study the colors of autumn leaves",
                "arrange exhibits during the annual festival",
            )
        ]
        split = audit(opened() | {"X_heldout": texts, "G_heldout": prose})
        rows = {}
        for arm in read(CONFIG)["arms"]:
            restore(net, arm)
            rows[arm] = net.measure(texts, labels, prose)
        owns(store, LOCK, claim, live(), expected, human)
        output = exported(rows, claim, split)
        OUT.mkdir(exist_ok=False)
        with (OUT / EXPORT).open("x") as f:
            f.write(canonical(output))
        vol.commit()
        vol.reload()
        owns(store, LOCK, claim, live(), expected, human)
        require(
            (OUT / EXPORT).read_text() == canonical(output), "Persisted export mismatch"
        )
        return canonical(output)
