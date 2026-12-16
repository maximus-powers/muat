"""Freeze each validation search before fitting its first test teacher."""

import base64
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
import transformers
from bridge import digest, hashes
from diagnostics import diagnostic
from evaluation import aggregate, references
from observations import MULTI, ROWS, freeze_grid
from safetensors.torch import load
from secants import CAPS, PENALTIES, TOL, OperatorSecantBank, mix
from study import PLAN, artifacts, experiment, sha, sources, write
from transformer import operators

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
V2 = "b716cdce8a579940b36ccbb9150a72dd2efc1f09"
PANELS = ("part1", "compositional")
RECEIPT = HERE / "emissions_v3_manifest.json"
CELLS = {(r, c): f"{r}/{c}" for r in ROWS for c in CAPS}
PROTOCOL = {
    "study": "0.5.2",
    "penalties": PENALTIES,
    "caps": CAPS,
    "tolerance": TOL,
    "features": "33 grouped natural log probabilities per position, no standardization",
    "grid": "Six greedy base tokens. Rank by highest probability across base and 16 train adapters.",
    "objective": "Mean squared shift residual plus penalty times squared coefficient norm",
    "selection": "Minimum mean post-check own probe KL on four validation teachers, then smaller cap and penalty",
    "gate": "Accept the full candidate only for own KL below base KL minus 1e-12",
    "controls": "Training mean probabilities or next unit at same seed, using the selected multi-token relaxed cap",
    "summary": "Seed mean per unit, then equal mean of four independent units per panel",
    "contrasts": "Each arm minus Base, relaxed minus unit cap, multi minus single, and difference of cap effects",
    "references": V2,
}


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(["git", *args])


def pinned(path):
    if git("show", f"{V2}:{path.relative_to(ROOT)}") != path.read_bytes():
        raise RuntimeError(f"v2 artifact mismatch at {path.name}")


def source_hashes():
    gate = ROOT / "tooling/prescale_readiness"
    paths = [*HERE.glob("*.py"), gate / "probe_separation.py", gate / "_arrays.py"]
    return sources() | {str(p.relative_to(ROOT)): sha(p) for p in paths}


def validation(name):
    return HERE / f"{name}_v3_val_manifest.json"


def stack(deltas):
    return {k: torch.stack([d[k] for d in deltas]).double() for k in sorted(deltas[0])}


def select(bank, observations, caps):
    assert len(observations) == 4
    history = []
    for cap in caps:
        for penalty in PENALTIES:
            rows = [bank.predict(p, cap, penalty) for p in observations]
            scores = [r["probe_kl"] for r in rows]
            history.append(
                {
                    "cap": cap,
                    "penalty": penalty,
                    "by_variant": scores,
                    "mean_kl": mean(scores),
                    "worst_kkt": max(r["kkt_residual"] for r in rows),
                }
            )
    return {"history": history, "selected": min(history, key=lambda x: x["mean_kl"])}


def weights(item):
    return [0.0] * 16 if item["abstained"] else item["raw_weights"]


def archive_bank(name):
    """Recover only the verified training factors from the v2 archive."""
    _, archive, receipt, _ = artifacts(name)
    assert sha(archive) == read(receipt)["archive_sha256"]
    data = load(base64.decodebytes(archive.read_bytes()))
    return stack(
        [
            operators(
                {k: (data[f"a_{k}"][i], data[f"b_{k}"][i]) for k in ("mlp", "q", "v")}
            )
            for i in range(16)
        ]
    )


def panel(name, model, files, source):
    data = experiment(name)
    roster = data.roster()
    prompts = data.probes()
    seal, archive, receipt, _ = artifacts(name)
    pinned(seal)
    old = read(seal)
    assert files == old["files"] and PLAN == old["config"]
    assert old["sources"] == sources() and digest(prompts) == old["probe_sha256"]
    assert digest([asdict(s) for s in roster]) == digest(old["roster"])
    assert [s.group for s in roster] == ["train"] * 16 + ["val"] * 4 + ["test"] * 8
    records = {}

    def fit(i):
        s = roster[i]
        fit_rows = data.examples(s, "fit")
        seed = PLAN["seed"] + i
        delta = operators(model.fit(fit_rows, seed))
        records[s.key] = {"fit_sha256": digest(fit_rows), "init_seed": seed}
        print(name, "fit", s.key, flush=True)
        return delta

    train = [fit(i) for i in range(16)]
    original, probes, grid = freeze_grid(model, prompts, train)
    grid_path = HERE / f"{name}_grid.json"
    with grid_path.open("x") as f:
        json.dump(grid, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    grid_sha = sha(grid_path)
    print(name, "frozen train-only grid", grid_sha, flush=True)

    @torch.no_grad()
    def observe(i, delta, expected):
        record = records[roster[i].key]
        record["signature_sha256"] = hashes({"z": original.signature(delta=delta)})
        assert all(record[k] == expected[k] for k in record), roster[i].key
        signals = {r: probes[r].observe(delta) for r in ROWS}
        record["grouped_sha256"] = hashes(signals)
        return signals

    development = [
        observe(i, d, old["development"][roster[i].key]) for i, d in enumerate(train)
    ]
    val = [fit(i) for i in range(16, 20)]
    development.extend(
        observe(i, d, old["development"][roster[i].key]) for i, d in enumerate(val, 16)
    )
    examples = {s.key: data.examples(s, "val") for s in roster[16:20]}
    assert {k: digest(v) for k, v in examples.items()} == old["validation_sha256"]
    batches = [model.batches(rows) for rows in examples.values()]
    profiles = [
        [model.evaluate(b, {"delta": d})["byte_nll"] for b in batches]
        for d in train + val
    ]
    signals = {r: [z[r] for z in development] for r in ROWS}
    geometry = diagnostic(stack(train + val), profiles, signals)
    ops = stack(train)
    banks = {r: OperatorSecantBank(probes[r], signals[r][:16], ops) for r in ROWS}
    selection = {}
    for (r, c), cell in CELLS.items():
        selection[cell] = select(banks[r], signals[r][16:], CAPS[c])
        print(name, cell, selection[cell]["selected"], flush=True)
    assert sha(grid_path) == grid_sha and source_hashes() == source
    frozen = write(
        validation(name),
        {
            "panel": name,
            "protocol": PROTOCOL,
            "sources": source,
            "files": files,
            "teacher_config": PLAN,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "v2_manifest_sha256": sha(seal),
            "probe_sha256": digest(prompts),
            "development": records,
            "order": [s.key for s in roster[:20]],
            "training_bank_sha256": hashes(ops),
            "validation_sha256": old["validation_sha256"],
            "grid_sha256": grid_sha,
            "selection": selection,
            "separation": geometry,
        },
    )
    print(name, "sealed before held-out fits", frozen, flush=True)
    pinned(receipt)
    prior = read(receipt)
    assert prior["seal_sha256"] == sha(seal) and hashes(archive_bank(name)) == hashes(
        ops
    )
    test = roster[20:]
    held = [observe(i, fit(i), prior["outputs"][s.key]) for i, s in enumerate(test, 20)]
    outputs = {}
    for i, s in enumerate(test):
        j = (i + 2) % 8
        assert test[j].seed == s.seed and test[j].domain != s.domain
        arms = {"Base": {"operator_sha256": hashes(mix(ops, [0.0] * 16))}}
        assignments = [(cell, r, cell, held[i][r]) for (r, c), cell in CELLS.items()]
        ref = CELLS[MULTI, "MassCapGt1"]
        assignments.extend(
            [
                ("MeanProbe", MULTI, ref, banks[MULTI].mean),
                ("ShuffledProbe", MULTI, ref, held[j][MULTI]),
            ]
        )
        for arm, r, cell, target in assignments:
            params = selection[cell]["selected"]
            item = banks[r].predict(target, params["cap"], params["penalty"])
            item["operator_sha256"] = hashes(mix(ops, weights(item)))
            arms[arm] = item
        outputs[s.key] = {**records[s.key], "donor": test[j].key, "arms": arms}
    assert sha(validation(name)) == frozen and source_hashes() == source
    return {
        "validation_sha256": frozen,
        "v2_commitment_sha256": sha(receipt),
        "v2_archive_sha256": sha(archive),
        "outputs": outputs,
    }


def emit(model, files):
    source = source_hashes()
    panels = {name: panel(name, model, files, source) for name in PANELS}
    print(
        "Emission receipt",
        write(RECEIPT, {"sources": source, "panels": panels}),
        flush=True,
    )


def restore():
    commit = git("log", "-1", "--format=%H", "--", str(RECEIPT)).decode().strip()
    if not commit:
        raise RuntimeError("Commit both panels before scoring")
    record = read(RECEIPT)
    assert set(record["panels"]) == set(PANELS) and record["sources"] == source_hashes()
    paths = [RECEIPT, *(ROOT / p for p in record["sources"])]
    restored = {}
    for name, item in record["panels"].items():
        seal, archive, receipt, _ = artifacts(name)
        manifest = read(validation(name))
        grid = HERE / f"{name}_grid.json"
        paths.extend([validation(name), grid, seal, archive, receipt])
        assert (
            sha(grid) == manifest["grid_sha256"]
            and sha(validation(name)) == item["validation_sha256"]
        )
        assert (
            sha(archive) == item["v2_archive_sha256"]
            and sha(receipt) == item["v2_commitment_sha256"]
        )
        ops = archive_bank(name)
        assert hashes(ops) == manifest["training_bank_sha256"]
        restored[name] = {}
        for key, row in item["outputs"].items():
            updates = {}
            for arm, log in row["arms"].items():
                delta = mix(ops, [0.0] * 16 if arm == "Base" else weights(log))
                assert hashes(delta) == log["operator_sha256"]
                updates[arm] = (
                    {} if arm == "Base" or log["abstained"] else {"delta": delta}
                )
            restored[name][key] = updates
    for p in paths:
        if git("show", f"{commit}:{p.relative_to(ROOT)}") != p.read_bytes():
            raise RuntimeError(f"Uncommitted input {p}")
    return commit, restored


def score(model):
    commit, restored = restore()
    diagnostics = {}
    for name in PANELS:
        data = experiment(name)
        manifest = read(validation(name))
        diagnostics[name] = {"order": manifest["order"], **manifest["separation"]}
        _, _, receipt, result = artifacts(name)
        pinned(result)
        prior = read(result)
        assert prior["commitment_sha256"] == sha(receipt)
        outputs = read(RECEIPT)["panels"][name]["outputs"]
        rows = {}
        for s in data.roster()[20:]:
            answers = data.examples(s, "test")
            batches = model.batches(answers)
            scores = {
                a: model.evaluate(batches, args)
                for a, args in restored[name][s.key].items()
            }
            scores.update(references(prior["rows"][s.key]["overall"], scores["Base"]))
            rows[s.key] = {
                "answer_sha256": digest(answers),
                "scores": scores,
                "arms": outputs[s.key]["arms"],
            }
            print("Scored", s.key, flush=True)
        summary = aggregate(
            data.roster()[20:], rows, [CELLS[r, c] for r in ROWS for c in CAPS]
        )
        print(
            name,
            write(
                HERE / f"{name}_v3_results.json",
                {
                    "emission_commit": commit,
                    "emissions_sha256": sha(RECEIPT),
                    "v2_results_sha256": sha(result),
                    "rows": rows,
                    **summary,
                },
            ),
            flush=True,
        )
    print(
        "Separation",
        write(HERE / "probe_separation_lmin.json", diagnostics),
        flush=True,
    )
