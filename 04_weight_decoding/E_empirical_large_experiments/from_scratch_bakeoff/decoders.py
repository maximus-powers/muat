"""Run both training stages and sealed evaluations under a single process lock."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from decoder_fit import arm_spec, cell_spec, emit, tensor_hash, train
from evaluate import evaluate
from frozen import CONTROLS, SEALED, Frozen, code_hash, reserve
from subjects import Subjects, read, verify_teachers
from weight_decoding.from_scratch_heads import ARMS, FromScratchDecoder

from tooling.harness.local_study import file_hash, state_dir


def key_order(record):
    return (
        record["stats"]["validation_kl"],
        record["spec"]["lr"],
        record["stats"]["selected_step"],
        ARMS.index(record["spec"]["arm"]),
    )


def collect():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def bakeoff(store, data):
    selected = {}
    winner = None
    best = None
    saved = None
    for i, arm in enumerate(ARMS, 1):
        choices = []
        for j, lr in enumerate((3e-4, 1e-3), 1):
            reserve(128)
            key = f"arm{i}-rate{j}"
            spec = arm_spec(arm, lr)
            print("starting", key, spec)
            model, stats = train(spec, data)
            item = store.put(key, spec, stats, emit(model, data, False))
            choices.append(item)
            if best is None or key_order(item) < key_order(best):
                best = item
                winner = key
                saved = {
                    name: t.detach().cpu().contiguous().clone()
                    for name, t in model.state_dict().items()
                }
            del model
            collect()
        selected[arm] = min(choices, key=key_order)["condition"]
    model = FromScratchDecoder(best["spec"]["arm"], host=True)
    model.load_state_dict(saved)
    if tensor_hash(dict(model.named_parameters())) != best["phi_sha256"]:
        raise RuntimeError("Selected decoder changed")
    model.place(data.device, torch.float32).eval()
    for key in CONTROLS:
        reserve(128)
        stats = {"phi_sha256": best["phi_sha256"], "validation_winner": winner}
        store.put(key, {"control": key}, stats, emit(model, data, False, key))
    lr = read(store.folder / f"{selected[ARMS[4]]}.json")["spec"]["lr"]
    return selected, winner, lr


def scaling(store, data, lr, cells):
    if len(cells) != 29:
        raise ValueError("Missing cell specifications")
    for i, cell in enumerate(cells):
        reserve(128)
        key = f"cell{i:02d}"
        spec = cell_spec(cell, lr)
        print("starting", key, spec)
        model, stats = train(spec, data)
        store.put(key, spec, stats, emit(model, data, True))
        del model
        collect()


def main(release_sha, code_sha):
    state = state_dir()
    if any((state / name).exists() for name in [SEALED, "decoders", "test.parquet"]):
        raise RuntimeError("Prior study artifacts exist")
    if file_hash(state / "release.json") != release_sha or code_hash() != code_sha:
        raise RuntimeError("Source mismatch")
    release = read(state / "release.json")
    if any(file_hash(Path(p)) != h for p, h in release["inputs"].items()):
        raise RuntimeError("Prior gate input changed")
    reserve(192)
    base = {
        "release_sha256": release_sha,
        "code_sha256": code_sha,
        "teachers_sha256": verify_teachers(state),
    }
    data = Subjects(state, "mps")
    store = Frozen(state, base)
    selected, winner, lr = bakeoff(store, data)
    collect()
    scaling(store, data, lr, read(state / "split_manifest.json")["cells"])
    del data
    collect()
    if code_hash() != code_sha or verify_teachers(state) != base["teachers_sha256"]:
        raise RuntimeError("Source or teacher change during training")
    seal = store.seal(selected, winner, lr)
    evaluate(store, seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_sha")
    parser.add_argument("code_sha")
    args = parser.parse_args()
    main(args.release_sha, args.code_sha)
