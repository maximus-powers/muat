"""The training family bank behind the single generalist checkpoint.

`fit_bank` fits every roster member of every pack (four single-pillar
specialists, two pairs, one skewed four-pillar mixture) on pillar-stratified
fit mixtures. `fit_mt_lora` trains one `MT-LoRA` on the round-robin union of
every roster member's batch schedule, so its supervised exposure matches the
whole bank the decoder consumes. `protect_bank` builds the Gate 0 protected
operators, `bank_behaviors` measures each member's probe response vector
`b_i`, and `route_specialists` picks, per pillar, the single-pillar
specialist with the best pooled `dev` score.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .behavioral_decoder import probe_response_vectors
from .data import PILLARS
from .generalist import verify_independent_mt_lora_exposure
from .generalist_candidates import GeneralistConfig, gate0_member, ops_deltas
from .generalist_data import BANK_SPECS, BLIND_NAME, FamilyPools, bank_training_mixture
from .generalist_model import (
    encode_examples,
    fit_lora,
    interleave_batches,
    lowrank_deltas,
    make_batches,
    nll_scores,
    per_example_nll,
)

ROSTER_SPECS: tuple[tuple[str, tuple[float, ...]], ...] = tuple(
    spec for spec in BANK_SPECS if spec[0] != BLIND_NAME
)


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def member_name(pack: int, member: str) -> str:
    return f"pack{pack}:{member}"


def encode_pools(
    tokenizer: Any, packs: Sequence[Mapping[str, FamilyPools]], split: str, msl: int
) -> dict[str, list[dict[str, Any]]]:
    """Encoded `fit` or `dev` examples per pillar, pooled over packs."""
    out: dict[str, list[dict[str, Any]]] = {p: [] for p in PILLARS}
    for pack in packs:
        for p in PILLARS:
            rows = getattr(pack[p], split)
            out[p].extend(encode_examples(tokenizer, rows, max_seq_len=msl))
    return out


def fit_bank(
    model: Any,
    tokenizer: Any,
    packs: Sequence[Mapping[str, FamilyPools]],
    cfg: GeneralistConfig,
) -> list[dict[str, Any]]:
    """Fit every roster member of every pack; one entry per bank member."""
    pad_id = int(tokenizer.pad_token_id)
    bank: list[dict[str, Any]] = []
    for k, pack in enumerate(packs):
        for j, (name, weights) in enumerate(ROSTER_SPECS):
            seed = cfg.seed + 1009 * k + j
            mix = bank_training_mixture(
                pack, weights, n_examples=cfg.member_examples, seed=seed
            )
            enc = encode_examples(tokenizer, mix, max_seq_len=cfg.max_seq_len)
            schedule = make_batches(
                enc, steps=cfg.member_steps, batch_size=cfg.batch_size, seed=seed
            )
            factors, ledger = fit_lora(
                model,
                schedule,
                pad_id=pad_id,
                rank=cfg.rank,
                alpha=cfg.alpha,
                lr=cfg.lr,
                seed=seed,
                run_id=member_name(k, name),
            )
            bank.append(
                {
                    "name": member_name(k, name),
                    "pack": k,
                    "member": name,
                    "weights": tuple(weights),
                    "single_pillar": (
                        PILLARS[weights.index(1.0)] if max(weights) == 1.0 else None
                    ),
                    "factors": factors,
                    "ledger": ledger,
                    "schedule": schedule,
                }
            )
    return bank


def fit_mt_lora(
    model: Any, bank: Sequence[Mapping[str, Any]], cfg: GeneralistConfig, pad_id: int
) -> dict[str, Any]:
    """One MT-LoRA over every roster schedule, with bank exposure parity."""
    batches = interleave_batches([m["schedule"] for m in bank])
    factors, ledger = fit_lora(
        model,
        batches,
        pad_id=pad_id,
        rank=cfg.rank,
        alpha=cfg.alpha,
        lr=cfg.lr,
        seed=cfg.seed + 97,
        run_id="mt_lora:full_bank",
    )
    bank_ledger = {
        "run_id": "specialist_bank:full_roster",
        "n_members": len(bank),
        "supervised_tokens": sum(m["ledger"]["supervised_tokens"] for m in bank),
        "optimizer_steps": sum(m["ledger"]["optimizer_steps"] for m in bank),
    }
    parity = verify_independent_mt_lora_exposure(
        ledger,
        bank_ledger,
        rel_tol=cfg.mt_rel_tol,
        extra_search_steps=max(cfg.decoder_refine_steps, default=0),
    )
    return {
        "factors": factors,
        "ledger": ledger,
        "bank_ledger": bank_ledger,
        "parity": {**parity, "n_bank_members": len(bank)},
    }


def protect_bank(
    model: Any,
    tokenizer: Any,
    packs: Sequence[Mapping[str, FamilyPools]],
    bank: Sequence[dict[str, Any]],
    sigmas: Mapping[tuple[float, ...], Any],
    cfg: GeneralistConfig,
) -> dict[str, Any]:
    """Gate 0 protected operators for every member (reported, never dropped)."""
    pad_id = int(tokenizer.pad_token_id)
    msl = cfg.max_seq_len
    dev = [
        {p: encode_examples(tokenizer, pack[p].dev, max_seq_len=msl) for p in PILLARS}
        for pack in packs
    ]
    reports: dict[str, Any] = {}
    for m in bank:
        own = [
            ex
            for p, w in zip(PILLARS, m["weights"], strict=True)
            if w > 0
            for ex in dev[m["pack"]][p]
        ]
        m["ops"], reports[m["name"]] = gate0_member(
            model, own, m["factors"], sigmas[m["weights"]], cfg, pad_id
        )
    return {
        "per_member": reports,
        "passed": all(r["passed"] for r in reports.values()),
    }


def bank_behaviors(
    model: Any,
    tokenizer: Any,
    bank: Sequence[Mapping[str, Any]],
    probe_prompts: Mapping[str, Sequence[str]],
    cfg: GeneralistConfig,
) -> tuple[list[list[float]], dict[str, list[int]]]:
    """Probe response vector `b_i` of every member's protected operator."""
    probes = {p: list(probe_prompts[p])[: cfg.n_probe] for p in PILLARS}
    return probe_response_vectors(
        model,
        tokenizer,
        probes,
        [ops_deltas(m["ops"]) for m in bank],
        max_seq_len=cfg.max_seq_len,
    )


def route_specialists(
    model: Any,
    bank: Sequence[Mapping[str, Any]],
    enc_dev: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: GeneralistConfig,
    pad_id: int,
) -> dict[str, Any]:
    """Per pillar, the single-pillar specialist with the best pooled dev score."""
    routing: dict[str, int] = {}
    scores: dict[str, dict[str, float]] = {}
    for pillar in PILLARS:
        scores[pillar] = {}
        for i, m in enumerate(bank):
            if m["single_pillar"] != pillar:
                continue
            nlls = per_example_nll(
                model,
                enc_dev[pillar],
                lowrank_deltas(m["factors"], cfg.scale),
                pad_id=pad_id,
            )
            scores[pillar][m["name"]] = _mean(nll_scores(nlls))
        if not scores[pillar]:
            raise ValueError(f"No single-pillar specialist for {pillar!r}.")
        best = max(sorted(scores[pillar]), key=lambda n: scores[pillar][n])
        routing[pillar] = next(i for i, m in enumerate(bank) if m["name"] == best)
    return {
        "routing": routing,
        "routed_names": {p: bank[i]["name"] for p, i in routing.items()},
        "dev_scores": scores,
    }
