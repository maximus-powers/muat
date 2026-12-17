"""Build nested dictionaries from paired, real FFN responses at depth 18."""

from __future__ import annotations

import json
import sys

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from weight_decoding.atomic_micro_expert_factorizer import (
    AtomicMicroExpertFactorizer,
    LayerInputs,
    SpecialistDelta,
    SwiGLU,
)
from weight_decoding.zero_sgd_routers import ridge_readout

from controls import ROOT, SUBSET, locate, verify
from loader import load_tokenizer

FILES = ROOT / "dictionary"
N = 128


def feature(i: int) -> dict[str, Tensor]:
    locate(i)
    return load_file(str(ROOT / "features" / f"{i}.safetensors"))


def ffn(state: dict[str, Tensor]) -> SwiGLU:
    return SwiGLU(state["gate"], state["up"], state["down"])


def anchor(state: dict[str, Tensor]) -> Tensor:
    # Repeated prompt prefixes make the raw square chart singular.
    x = state["x"][:N].flatten(0, 1).double()
    return x.T @ x / len(x) + 0.001 * torch.eye(x.size(1), dtype=x.dtype)


def paired() -> None:
    FILES.mkdir(exist_ok=True)
    receiver = feature(0)
    rows = json.loads((ROOT / "data/banks.json").read_text())
    ids = [
        i
        for i in range(2, 23)
        if not any(
            d["quarantine"]
            for d in json.loads((ROOT / "eligibility" / f"{i}.json").read_text())[
                "screen"
            ].values()
        )
    ]
    if len(ids) < 16:
        raise ValueError("Too few clean donors")
    base = receiver["y"]
    x = receiver["x"][:, 6:].flatten(0, 1)
    scores = []
    deltas = []
    for i in ids:
        model = feature(i)
        y = model["y"]
        projection = ridge_readout(
            y[:N, :6].flatten(0, 1), base[:N, :6].flatten(0, 1), ridge=0.1
        ).float()
        diff = y[:, 6:] @ projection.T - base[:, 6:]
        scores.append(model["score"].flatten())
        deltas.append(diff.flatten(0, 1))
    all_scores = torch.stack(scores, 1)
    normalized = (all_scores - all_scores[:N].mean(0)) / all_scores[:N].std(
        0
    ).clamp_min(1e-6)
    winner = normalized.argmax(1).repeat_interleave(10)
    delta = torch.stack(deltas)
    target = delta[winner, torch.arange(len(x))]
    pillar = torch.tensor([r["pillar"] for r in rows["fit"]]).repeat_interleave(10)
    save_file(
        dict(
            x=x,
            target=target,
            delta=delta[:, : len(pillar)].contiguous(),
            pillar=pillar,
            donor_ids=torch.tensor(ids),
            winner=winner,
            scores=all_scores,
        ),
        str(FILES / "paired.safetensors"),
    )
    print("donors", ids, "counts", winner.bincount().tolist())


def prepare(mode: str, r: int) -> None:
    receiver = feature(0)
    ref = ffn(receiver)
    inputs = (
        load_file(str(FILES / "paired.safetensors"))
        if mode != "static"
        else {"x": receiver["x"][:N, 6:].flatten(0, 1)}
    )
    x = inputs["x"][: N * 10]
    changes = []
    for i in SUBSET:
        donor = feature(i)
        change = SwiGLU(*(u - v for u, v in zip(ffn(donor), ref, strict=True)))
        changes.append(
            SpecialistDelta(
                delta=change, anchor=anchor(donor), source="wild", mink_clean=True
            )
        )
    if mode != "static":
        for delta in inputs["delta"]:
            for p in range(4):
                masked = delta * (inputs["pillar"] == p)[:, None]
                changes.append(
                    SpecialistDelta(
                        response_delta=masked, source="wild", mink_clean=True
                    )
                )
    data = LayerInputs(ref, anchor(receiver), tuple(changes), x)
    factor = AtomicMicroExpertFactorizer(
        num_experts=1024,
        r_atom=r,
        skip_iwasawa_alignment=mode == "raw",
        static_merged_sum=mode == "static",
    )
    bank = factor.factorize(data)
    if mode == "static":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            locate(0), trust_remote_code=False, dtype=torch.bfloat16
        )
        for key, w in zip(("gate", "up", "down"), bank.shared_expert, strict=True):
            getattr(model.model.layers[18].mlp, key + "_proj").weight.copy_(w)
        dest = ROOT / "models/static"
        model.save_pretrained(dest)
        load_tokenizer(locate(0), trust_remote_code=False).save_pretrained(dest)
        del model
        verify("static", dest)
        return
    tensors = {
        f"{j}.{k}": v.contiguous().clone()
        for j, a in enumerate(bank.atoms)
        for k, v in enumerate(a)
    }
    tensors["coefficients"] = bank.coefficients.contiguous()
    save_file(tensors, str(FILES / f"{mode}_{r}.safetensors"))
    print(mode, r, len(bank.atoms), bank.coefficients.shape)


if __name__ == "__main__":
    torch.set_num_threads(8)
    with torch.inference_mode():
        if sys.argv[1] == "paired":
            paired()
        else:
            prepare(sys.argv[1], int(sys.argv[2]))
