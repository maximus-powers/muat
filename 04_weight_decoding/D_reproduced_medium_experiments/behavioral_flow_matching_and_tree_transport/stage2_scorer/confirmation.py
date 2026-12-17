"""Construct the confirmation panel only inside the claimed worker."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from evaluation import compare
from fitting import Diffusion
from panels import fingerprints, opened, tokens
from reporting import Record
from safetensors.torch import load_file
from weight_decoding.behavioral_flow_transport import Velocity
from weight_decoding.decoder_bakeoff_contract import BakeoffSplitManifest, SplitRecord


def score(state: Path, manifest: Record, record: Record) -> Record:
    import modal
    from score_frozen import CLAIM, authorize, read

    authorize(record["binding"], record["authorization"])
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    if (
        record["input"] != modal.current_input_id()
        or record["claim"] != CLAIM
        or read(state / "stage2.lock") != record
        or claims.get(CLAIM) != record
    ):
        raise PermissionError("Missing confirmation lease")
    if (
        str(torch.__version__) != manifest["torch"]
        or torch.cuda.get_device_name() != "NVIDIA L4"
    ):
        raise ValueError("Unexpected runtime")
    banks = opened()
    # Independent synthetic record and inventory prompts. Reject overlap before
    # scoring, including collisions after coarse tokenization.
    rng = random.Random(91831)
    for key in ("X_heldout", "G_heldout"):
        group: list[str] = []
        banned = {
            gram
            for bank in fingerprints(banks).values()
            for item in bank
            for gram in item.ngrams
        }
        for _ in range(4096):
            code = rng.randrange(10**8)
            count = rng.randrange(1, 4096)
            text = (
                f"Record {code} has {count} units. Add {code % 23} units."
                if key == "X_heldout"
                else f"Parcel {code} weighs {count} grams."
            )
            if text in group or banned & SplitRecord.from_text(key, text).ngrams:
                continue
            try:
                tokens({**banks, key: (*group, text)}, "cpu")
            except ValueError:
                continue
            group.append(text)
            if len(group) == 32:
                break
        if len(group) != 32:
            raise ValueError("Insufficient disjoint prompts")
        banks[key] = tuple(group)
    splits = BakeoffSplitManifest(**fingerprints(banks))
    path = state / "development" / (manifest["checkpoint"] + ".safetensors")
    weights = load_file(str(path), device="cuda")
    field = Velocity().cuda()
    diffusion = Diffusion().cuda()
    for prefix, model in (("flow.", field), ("diff.", diffusion)):
        model.load_state_dict(
            {
                k.removeprefix(prefix): v
                for k, v in weights.items()
                if k.startswith(prefix)
            },
            strict=True,
        )
    return compare(
        field.eval(),
        diffusion.eval(),
        weights["prior"],
        tokens(banks, "cuda"),
        91832,
        ("G_heldout_unseen", (1, 0)),
        splits,
    )
