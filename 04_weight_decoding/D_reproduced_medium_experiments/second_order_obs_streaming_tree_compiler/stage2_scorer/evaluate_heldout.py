"""Run the CPU preflight by default. Scoring requires a reviewed binding."""

from __future__ import annotations

import argparse
import os
import sys
import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import modal

from cloud import IMAGE, REMOTE, RO, VOL
from common import (
    BIND,
    KEY,
    LOCK,
    OUT,
    PACKAGES,
    RESULTS,
    Record,
    canonical,
    check,
    digest,
    inventory,
    load,
    read,
)
from score_frozen import eligible, authorization, exported, identity, replay, verify

cpu = modal.App("muat-second-order-preflight")
score = modal.App("muat-second-order-scoring")


def claims() -> modal.Dict:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


def sealed() -> dict[str, int]:
    import common as runtime

    counts = {
        "claims": int(claims().contains(KEY)),
        "locks": int(LOCK.exists()),
        "outputs": int(OUT.exists()) + len(list(runtime.RESULTS.glob("heldout*"))),
    }
    check(not any(counts.values()), "Already reserved or scored")
    return counts


def live() -> Record:
    info = {
        "task": os.environ["MODAL_TASK_ID"],
        "input": modal.current_input_id(),
        "call": modal.current_function_call_id(),
    }
    identity(info)
    return info


def mounted(expected: str) -> None:
    import common as runtime

    check(str(runtime.HERE) == REMOTE, f"Wrong mount {runtime.HERE} expected {REMOTE}")
    check(digest(runtime.BIND) == expected, "Wrong binding hash")
    check(
        sys.version_info[:2] == (3, 12)
        and version("transformers") == "4.57.3"
        and modal.__version__ == "1.7.0"
        and os.environ["HF_HUB_OFFLINE"] == "1",
        "Runtime",
    )
    for name, sub in PACKAGES.items():
        check(
            Path(str(import_module(name).__file__)).is_relative_to(
                runtime.REPO / sub / "src" / name
            ),
            "Wrong import",
        )
    manifest = verify()
    check(inventory() == manifest["volume"], "Volume changed")
    import_module("experiment")
    import_module("analysis")


def owns(record: Record) -> None:
    check(
        all(record[k] == v for k, v in live().items())
        and claims().get(KEY) == record
        and LOCK.read_text() == canonical(record),
        "Lost lock",
    )


@cpu.function(
    image=IMAGE,
    volumes={"/vol": RO},
    serialized=True,
    cpu=2,
    memory=8192,
    retries=0,
    timeout=900,
    single_use_containers=True,
)
def preflight(expected: str) -> Record:
    start = time.monotonic()
    import torch

    RO.reload()
    sealed()
    mounted(expected)
    check(not torch.cuda.is_available(), "CPU only")
    model, tok = load()
    import common as runtime

    logical = read(runtime.CONFIG)["model"]
    check(
        model.name_or_path == tok.name_or_path == model.config.name_or_path == logical,
        "Logical model name",
    )
    from panel import banks_open

    with torch.no_grad():
        batch = tok(banks_open()["P_core"][0], return_tensors="pt")
        check(bool(torch.isfinite(model(**batch).logits).all()), "Invalid CPU forward")
    return (
        sealed()
        | live()
        | {
            "gpu": 0,
            "seconds": time.monotonic() - start,
            "model": logical,
            "binding": expected,
        }
    )


def reserved(record: Record) -> dict[str, tuple[str, ...]]:
    owns(record)
    import random

    from panel import banks_open

    rng = random.Random(428231)
    banks = banks_open()
    # Each family contributes four consecutive items, balanced over residues.
    items: list[str] = []
    for noun in ("kilns", "rafts", "vases", "carts", "maps", "looms", "jars", "tubs"):
        digits = list(range(4))
        rng.shuffle(digits)
        items.extend(f"{noun} #{4 * rng.randrange(100, 999) + j}" for j in digits)
    banks["X_heldout"] = tuple(items)
    banks["G_heldout"] = tuple(
        f"{a} {b}."
        for a in ("Ravens", "Wrens", "Swans", "Herons")
        for b in ("dive near reeds", "nest by ponds", "hunt at dusk", "soar past pines")
    )
    return banks


@score.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    gpu="L4",
    cpu=2,
    memory=12288,
    retries=0,
    timeout=2400,
    single_use_containers=True,
)
def evaluate_heldout(expected: str, human: str) -> str:
    authorization(human)
    VOL.reload()
    mounted(expected)
    sealed()
    record = live() | {"key": KEY, "human": human, "binding": expected}
    check(claims().put(KEY, record, skip_if_exists=True), "Claim spent")
    with LOCK.open("x") as fp:
        fp.write(canonical(record))
    VOL.commit()
    VOL.reload()
    owns(record)
    banks = reserved(record)
    from panel import manifest

    splits = manifest(banks)
    import copy

    import torch
    from weight_decoding.decoder_bakeoff_contract import verify_vram_budget

    from analysis import report
    from experiment import ARMS, MODES, restore
    from measure import Panel

    with torch.inference_mode():
        model, tok = load()
        model.cuda()
        original = list(model.model.layers)
        fit = Panel(tok, banks["P_fit"], banks["G_cov"])
        held = Panel(tok, banks["X_heldout"], banks["G_heldout"])
        data: Record = {"base": held.result(model, tok), "modes": {}}
        for mode in MODES:
            rows: Record = {}
            for arm in ARMS:
                if arm not in eligible(mode):
                    continue
                model.model.layers = torch.nn.ModuleList(
                    original[:-2] + copy.deepcopy(original[-2:])
                )
                model.config.num_hidden_layers = len(original)
                restore(model, fit, mode, arm)
                rows[arm] = held.result(model, tok)
                verify_vram_budget(torch.cuda.max_memory_allocated())
            data["modes"][mode] = rows
    owns(record)
    output = exported(data, report(data, splits), record)
    OUT.mkdir(exist_ok=False)
    dest = OUT / "heldout.json"
    with dest.open("x") as fp:
        fp.write(canonical(output))
    VOL.commit()
    return digest(dest)


@cpu.function(
    image=IMAGE,
    volumes={"/vol": RO},
    serialized=True,
    retries=0,
    timeout=600,
    single_use_containers=True,
)
def export_reader(expected: str, human: str, receipt: str) -> str:
    authorization(human)
    RO.reload()
    mounted(expected)
    path = OUT / "heldout.json"
    check(digest(path) == receipt, "Receipt mismatch")
    record = replay(path, human)
    check(
        claims().get(KEY) == record and LOCK.read_text() == canonical(record),
        "Reservation mismatch",
    )
    return path.read_text()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "score"])
    parser.add_argument("--human-authorization")
    parser.add_argument("--binding")
    args = parser.parse_args()
    verify()
    expected = digest(BIND)
    if args.action == "preflight":
        with modal.enable_output(), cpu.run():
            info = preflight.remote(expected)
            print(canonical(info))
            (RESULTS / "preflight.json").write_text(canonical(info))
    else:
        check(
            args.binding == expected and bool(args.human_authorization),
            "Reviewed binding and approval required",
        )
        authorization(args.human_authorization)
        with score.run():
            receipt = evaluate_heldout.remote(expected, args.human_authorization)
        with cpu.run():
            raw = export_reader.remote(expected, args.human_authorization, receipt)
        with (RESULTS / "heldout.json").open("x") as out:
            out.write(raw)
