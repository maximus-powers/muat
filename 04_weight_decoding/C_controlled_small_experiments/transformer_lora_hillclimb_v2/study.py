"""Freeze selection, commit compact operator representations, then score."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import domains
import skills
import torch
import transformers
from bridge import digest, hashes
from decoders import ARMS, DecoderPanel, Probes, materialize
from safetensors.torch import load, save
from transformer import PLAN as ORIGINAL
from transformer import operators
from weight_decoding.lora_synthesis import AdapterBank

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("transformer_lora_synthesis")
PACKAGE = HERE.parents[1] / "weight-decoding"
CONFIG = PACKAGE / "configs/lora_hillclimb_v051.yaml"
PLAN = json.loads(CONFIG.read_text())
METRICS = ("byte_nll", "token_accuracy", "exact_accuracy")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record):
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return sha(path)


def check_files(files):
    assert ORIGINAL.items() <= PLAN.items()
    assert files == json.loads((OLD / "frozen_v2_manifest.json").read_text())["files"]
    assert torch.get_num_threads() == PLAN["threads"] == 4


def sources():
    package = PACKAGE / "src/weight_decoding"
    paths = [
        CONFIG,
        package / "lora_synthesis.py",
        package / "lora_shared_chart.py",
        PACKAGE / "configs/lora_synthesis.json",
        OLD / "study_summary.json",
        OLD / "frozen_v2_manifest.json",
        *(OLD / f"{name}.py" for name in ("domains", "bridge", "transformer")),
        *(
            HERE / f"{name}.py"
            for name in ("cpu_model", "skills", "decoders", "study", "run_study")
        ),
    ]
    return {str(p.relative_to(Path.cwd())): sha(p) for p in paths}


def artifacts(name):
    return (
        HERE / f"frozen_3bv2_{name}_manifest.json",
        HERE / f"{name}_emissions.b64",
        HERE / f"{name}_commitment.json",
        HERE / f"{name}_results.json",
    )


def provenance(args):
    return hashes(args.get("delta", args))


def experiment(name):
    return {"part1": domains, "compositional": skills}[name]


def emit(name, model, files, reserve):
    seal, archive, receipt, _result = artifacts(name)
    if any(p.exists() for p in artifacts(name)):
        raise FileExistsError("Use an empty output directory for a new study")
    source = sources()
    data = experiment(name)
    subjects = data.roster()
    assert [s.group for s in subjects] == ["train"] * 16 + ["val"] * 4 + ["test"] * 8
    probe = Probes(model, data.probes())
    observations = {}
    training = []

    def observe(index):
        s = subjects[index]
        fit = data.examples(s, "fit")
        seed = PLAN["seed"] + index
        factors = model.fit(fit, seed)
        z = probe.signature(delta=operators(factors)).detach()
        observations[s.key] = {
            "fit_sha256": digest(fit),
            "init_seed": seed,
            "signature_sha256": hashes({"z": z}),
        }
        if s.group == "train":
            training.append(factors)
        print(name, "fitted", s.key, flush=True)
        return z

    signals = torch.stack([observe(i) for i in range(16)])
    validation = [
        (observe(i), model.batches(data.examples(subjects[i], "val")))
        for i in range(16, 20)
    ]
    panel = DecoderPanel(probe, training, signals, PLAN)
    panel.fit(validation)
    assert sources() == source and len(observations) == 20 and len(training) == 16
    frozen = write(
        seal,
        {
            "config": PLAN,
            "files": files,
            "sources": source,
            "reserve": reserve,
            "arms": ARMS,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "roster": [asdict(s) for s in subjects],
            "development": observations,
            "validation_sha256": {
                s.key: digest(data.examples(s, "val")) for s in subjects[16:20]
            },
            "probe_sha256": digest(data.probes()),
            "selection": panel.selection,
            "selection_rule": "Lowest four-variant mean validation byte NLL, first tie. Fixed gate and damping grids minimize grouped probe KL with zero first.",
            "primary": "Checked ridge minus base byte NLL. Average two seeds first, then four domains or pairs. No exclusions.",
            "observation": "64 by base top 32 log probability changes. One residual mass bin for nonlinear KL. Mean and shuffled controls use checked ridge.",
            "chart": panel.chart.diagnostics,
            "chart_sha256": hashes(panel.chart.state_dict()),
            "jacobian_sha256": hashes({"J": panel.j}),
            "bank_sha256": hashes(panel.bank.state_dict()),
            "decoders": {
                arm: hashes(net.state_dict()) for arm, net in panel.nets.items()
            },
        },
    )
    print("frozen before test observation", frozen, flush=True)
    heldout = subjects[20:]
    signals = [observe(i) for i in range(20, 28)]
    tensors = {
        f"{letter}_{n}": getattr(panel.bank, f"{letter}_{n}")
        for n in panel.bank.names
        for letter in ("a", "b")
    }
    tensors.update(
        {
            k: v
            for k, v in panel.chart.state_dict().items()
            if k.startswith(("u_", "v_"))
        }
    )
    outputs = {}
    for i, s in enumerate(heldout):
        j = (i + 2) % 8
        assert s.seed == heldout[j].seed and s.domain != heldout[j].domain
        codes, logs = panel.emit(signals[i], signals[j])
        for arm in ARMS:
            logs[arm]["sha256"] = provenance(panel.args(codes[arm]))
            for k, t in codes[arm].items():
                tensors[f"{i}/{arm}/{k}"] = t.contiguous()
        outputs[s.key] = {"log": logs, "shifted": heldout[j].key, **observations[s.key]}
    assert sources() == source and sha(seal) == frozen
    with archive.open("xb") as f:
        f.write(base64.encodebytes(save(tensors)))
    print(
        "committed representations",
        write(
            receipt,
            {"seal_sha256": frozen, "archive_sha256": sha(archive), "outputs": outputs},
        ),
        flush=True,
    )
    for _ in restore(name):
        pass


class Basis:
    def __init__(self, tensors):
        self.tensors = tensors

    def decode(self, cores):
        return {
            n: self.tensors[f"u_{n}"] @ m @ self.tensors[f"v_{n}"].T
            for n, m in cores.items()
        }


def restore(name):
    seal, archive, receipt, _ = artifacts(name)
    plan = json.loads(seal.read_text())
    record = json.loads(receipt.read_text())
    assert record["seal_sha256"] == sha(seal) and record["archive_sha256"] == sha(
        archive
    )
    assert plan["sources"] == sources()
    tensors = load(base64.decodebytes(archive.read_bytes()))
    bank = AdapterBank(
        [
            {n: (tensors[f"a_{n}"][i], tensors[f"b_{n}"][i]) for n in ("mlp", "q", "v")}
            for i in range(16)
        ],
        PLAN["alpha"],
    )
    assert hashes(bank.state_dict()) == plan["bank_sha256"]
    for i, s in enumerate(experiment(name).roster()[20:]):
        args = {}
        for arm in ARMS:
            prefix = f"{i}/{arm}/"
            code = {
                k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)
            }
            args[arm] = materialize(code, bank, Basis(tensors))
            assert (
                provenance(args[arm]) == record["outputs"][s.key]["log"][arm]["sha256"]
            )
        yield s, args


def average(rows):
    return {a: {k: mean(r[a][k] for r in rows) for k in METRICS} for a in ARMS}


def aggregate(subjects, rows):
    groups = {}
    for s in subjects[::2]:
        pair = [t for t in subjects if t.domain == s.domain]
        assert len(pair) == 2 and {t.seed for t in pair} == {0, 1}
        seed_rows = [rows[t.key] for t in pair]
        groups[s.domain] = {
            "overall": average([r["overall"] for r in seed_rows]),
            "components": {
                k: average([r["components"][k] for r in seed_rows])
                for k in seed_rows[0]["components"]
            },
        }
    assert len(groups) == 4
    return groups, average([r["overall"] for r in groups.values()])


def score(name, model):
    seal, archive, receipt, result = artifacts(name)
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(receipt)], text=True
    ).strip()
    if not commit:
        raise RuntimeError("Commit emissions before scoring")
    for p in (seal, archive, receipt):
        actual = subprocess.check_output(
            ["git", "show", f"{commit}:{p.relative_to(Path.cwd())}"]
        )
        if actual != p.read_bytes():
            raise RuntimeError("Committed artifact mismatch")
    data = experiment(name)
    rows = {}
    for s, args in restore(name):

        def evaluate(examples, args=args):
            batches = model.batches(examples)
            return {a: model.evaluate(batches, args[a]) for a in ARMS}

        rows[s.key] = {"overall": evaluate(data.examples(s, "test")), "components": {}}
        if data is skills:
            for atom in s.atoms:
                component = [
                    row for i, row in skills.components(s, "test") if i == atom
                ]
                rows[s.key]["components"][f"S{atom}"] = evaluate(component)
        print("scored", s.key, flush=True)
    groups, methods = aggregate(data.roster()[20:], rows)
    summary = {
        "emission_commit": commit,
        "commitment_sha256": sha(receipt),
        "rows": rows,
        "groups": groups,
        "methods": methods,
    }
    if data is domains:
        summary["historical_0.5.0"] = json.loads(
            (OLD / "study_summary.json").read_text()
        )["methods"]
    print(write(result, summary), methods, flush=True)
