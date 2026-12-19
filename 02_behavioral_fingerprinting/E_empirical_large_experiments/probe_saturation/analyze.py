"""Estimate finite-grid diagnostics separately for full and single-parent panels."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from behavioral_fingerprinting.probe_saturation import (
    centered,
    contrasts,
    grouped_r2,
    lineage_draws,
    slopes,
    spectra,
    verdict,
)
from prompts import SEED, bank

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    admit,
    atomic_json,
    digest,
    file_hash,
    state_dir,
)

KS = (16, 32, 64, 128, 256, 512)
WIDTHS = (0, 8, 16, 32, 64, 128)
ATLAS = Path("spaces/atlas_xray/yoneda_atlas_summary.json")


def read(path):
    return json.loads(path.read_text())


def stratify(indices, groups, seed):
    rng = random.Random(seed)
    queues = defaultdict(list)
    for i in indices:
        queues[groups[i]].append(i)
    for group in sorted(queues):
        rng.shuffle(queues[group])
    order = []
    while queues:
        for group in rng.sample(sorted(queues), len(queues)):
            order.append(queues[group].pop())
            if not queues[group]:
                del queues[group]
    return order


def first_per_parent(indices, parents):
    chosen = {}
    for i in sorted(indices):
        chosen.setdefault(parents[i], i)
    return list(chosen.values())


def load(state):
    folder = state / "responses"
    proof = read(folder / "complete.json")
    locked = read(state / "roster_prelock.json")
    if (
        proof["protocol_v2_sha256"] != PROTOCOL
        or proof["release_sha256"] != file_hash(state / "release.json")
        or proof["ledger_sha256"] != file_hash(folder / "transfers.json")
        or proof["transfer_bytes"] > 85 * 2**30
        or file_hash(state / "prompt_bank.json") != locked["prompt_sha256"]
    ):
        raise RuntimeError("Unverified response panel")
    seen = set()
    rows = []
    scores = []
    for name in sorted(proof["receipts"]):
        path = folder / name
        record = read(path)
        i = record["identity"]["index"]
        entry = locked["entries"][i]
        if file_hash(path) != proof["receipts"][name] or record["identity"][
            "entry_sha256"
        ] != digest(entry):
            raise ValueError("Invalid condition receipt")
        if record["status"] != "accepted":
            continue
        npz = path.with_suffix(".npz")
        if (
            file_hash(npz) != record["response_sha256"]
            or record["weights_sha256"] in seen
        ):
            raise ValueError("Duplicate or altered result")
        seen.add(record["weights_sha256"])
        rows.append(entry)
        with np.load(npz, allow_pickle=False) as z:
            scores.append(z["byte_nll"])
    if len(rows) != proof["valid"]:
        raise RuntimeError("Wrong panel size")
    return rows, np.asarray(scores, dtype=np.float64), read(state / "prompt_bank.json")


def capability(nll, target):
    expected = np.array([item.target for item in bank()])
    return np.stack(
        [
            (nll[:, ids].argmin(-1) == expected[ids]).mean(1)
            for ids in [[i for i in target if i // 96 == d] for d in range(8)]
        ],
        axis=1,
    )


def cv(order, obs, cap, groups, parents, counts, panel_orders):
    representatives = first_per_parent(order, parents)
    draws = lineage_draws([counts[i] for i in representatives], SEED)
    y = cap[representatives][draws]
    scores = []
    sampled = []

    def predict(indices, k, targets):
        x = obs[indices][:, panel[:k]].reshape(len(indices), -1)
        return grouped_r2(
            x, targets, [groups[i] for i in indices], [parents[i] for i in indices]
        )

    for panel in panel_orders:
        scores.append([float(predict(order, k, cap[order])[0]) for k in KS])
        sampled.append(predict(representatives, 512, y))
    means = np.mean(scores, axis=0)
    stats = np.mean(sampled, axis=0)
    return {
        "by_order": scores,
        "grouped_r2": means.tolist(),
        "delta": float(means[-1] - means[-2]),
        "permutation_count": len(stats) - 1,
        "representatives": representatives,
        "representative_r2": float(stats[0]),
        "p": float((1 + (stats[1:] >= stats[0]).sum()) / len(stats)),
    }


def cohort(indices, ns, obs, cap, groups, parents, counts, prompts):
    orders = [stratify(indices, groups, SEED + i) for i in range(5)]
    panels = prompts["observation_orders"]
    design = np.empty((5, 5, len(ns), len(KS)))
    results = []
    for i, order in enumerate(orders):
        for j, panel in enumerate(panels):
            for ni, n in enumerate(ns):
                sub = obs[order[:n]]
                b = sub[:, prompts["target"]].reshape(n, -1)
                for ki, k in enumerate(KS):
                    a = sub[:, panel[:k]].reshape(n, -1)
                    s = spectra(a, b, WIDTHS)
                    results.append(dict(model_order=i, panel_order=j, n=n, k=k, **s))
                    design[i, j, ni, ki] = np.log(s["d_ent"])
        print("computed order", i, "cohort", ns[-1])
    gamma, eta, doubling = slopes(design, ns, KS)
    measures = cv(orders[0], obs, cap, groups, parents, counts, panels)
    decision = verdict(
        True,
        gamma,
        eta,
        doubling,
        measures["grouped_r2"][-1],
        measures["delta"],
        measures["p"],
    )
    return {
        "orders": orders,
        "ns": ns,
        "ks": KS,
        "gamma": gamma,
        "eta": eta,
        "doubling": doubling,
        "cv": measures,
        "verdict": decision,
        "spectra": results,
    }


def atlas():
    models = read(ATLAS)["models"]
    llms = [
        m
        for m in models
        if m["modality"] == "llm"
        and m.get("byte_nll") is not None
        and m.get("y_acc") is not None
    ]
    nll = np.asarray([m["byte_nll"] for m in llms], dtype=float)
    if nll.shape != (63, 128, 4) or len(models) != 131:
        raise ValueError("Bundled reference changed")
    embedding = centered(np.asarray([m["embedding"] for m in models], dtype=float))
    order = random.Random(SEED).sample(range(128), 128)
    obs = contrasts(nll)
    ref = obs[:, order[64:]].reshape(63, -1)
    target = np.asarray([m["y_acc"] for m in llms], dtype=float)[:, None]
    records = {}
    for k in (8, 16, 32, 64):
        x = obs[:, order[:k]].reshape(63, -1)
        records[k] = {
            "behavior": spectra(x, ref, WIDTHS),
            "scalar_accuracy": spectra(x, target, WIDTHS),
        }
    return {
        "source_sha256": file_hash(ATLAS),
        "outside_decision": True,
        "language_models": 63,
        "supervised_conditions": 131,
        "observation": order[:64],
        "reference": order[64:],
        "diagnostics": records,
        "supervised_embedding_singular_values": np.linalg.svd(
            embedding, compute_uv=False
        ).tolist(),
    }


def analyze(rows, nll, prompts):
    groups = [r["model_type"] for r in rows]
    parents = [r["parent_lineage_id"] for r in rows]
    counts = [r["parameters"] for r in rows]
    full = list(range(len(rows)))
    representatives = first_per_parent(full, parents)
    dedup = stratify(representatives, groups, SEED)[:120]
    coverage = {
        "n": len(full),
        "parents": len(representatives),
        "families": len(set(groups)),
        "dedup_families": len({groups[i] for i in dedup}),
    }
    if (
        len(full) != 200
        or len(dedup) != 120
        or min(coverage["families"], coverage["dedup_families"]) < 8
        or any(
            parents.count(p) > 8
            or len({groups[i] for i in full if parents[i] == p}) > 1
            for p in set(parents)
        )
    ):
        return {"coverage": coverage, "headline": "inconclusive_coverage"}
    obs = contrasts(nll)
    cap = capability(nll, prompts["target"])
    if np.all(cap == cap[0]) or np.all(cap[dedup] == cap[dedup[0]]):
        return {
            "coverage": coverage,
            "headline": "inconclusive_coverage",
            "reason": "constant capability target",
        }
    inputs = (obs, cap, groups, parents, counts, prompts)
    a = cohort(full, (25, 50, 100, 150, 200), *inputs)
    b = cohort(dedup, (25, 50, 75, 100, 120), *inputs)
    headline = (
        a["verdict"]
        if a["verdict"] == b["verdict"]
        else "mixed_across_full_and_parent_deduplicated_cohorts"
    )
    return {
        "coverage": coverage,
        "headline": headline,
        "full": a,
        "parent_deduplicated": b,
    }


def main():
    state = state_dir()
    admit(128 * MIB)
    dest = state / "study_b_results.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows, nll, prompts = load(state)
    panel = analyze(rows, nll, prompts)
    data = {
        "protocol_v2_sha256": PROTOCOL,
        "responses_sha256": file_hash(state / "responses/complete.json"),
        "reference": atlas(),
        "panel": panel,
    }
    if len(json.dumps(data, indent=2, allow_nan=False).encode()) > 96 * MIB:
        raise ValueError("Report exceeds reservation")
    print("analysis", atomic_json(dest, data))


if __name__ == "__main__":
    main()
