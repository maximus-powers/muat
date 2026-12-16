"""Development split, compact factor storage and numerical checks."""

import skills
import torch
from bridge import digest, hashes
from safetensors.torch import load, save
from transformer import operators

from design import DESIGN, FACTORS, PRIOR, read, sha, write


def development():
    old = read(PRIOR)
    subjects = skills.roster()[:20]
    assert [s.group for s in subjects] == ["train"] * 16 + ["val"] * 4
    assert [s.key for s in subjects] == old["order"]
    assert digest(skills.probes()) == old["probe_sha256"]
    for key in ("alpha", "rank", "batch", "adapter_steps", "adapter_lr", "seed"):
        assert DESIGN[key] == old["teacher_config"][key]
    fit, validation = {}, {}
    for i, s in enumerate(subjects):
        fit[s.key] = skills.examples(s, "fit")
        record = old["development"][s.key]
        assert record["init_seed"] == DESIGN["seed"] + i and record[
            "fit_sha256"
        ] == digest(fit[s.key])
        if s.group == "val":
            validation[s.key] = skills.examples(s, "val")
            assert digest(validation[s.key]) == old["validation_sha256"][s.key]
    return fit, validation


def equivalence(a, b, fit, val):
    strings = skills.probes() + [
        t
        for source in (fit, val)
        for rows in source.values()
        for x, y in rows
        for t in (x, y, x + y)
    ]

    def check(t):
        return {
            "vocab": digest(t.get_vocab()),
            "special": digest(
                [t.special_tokens_map, t.all_special_ids, t.all_special_tokens]
            ),
            "ids": digest([t.encode(s, add_special_tokens=False) for s in strings]),
        }

    report = check(a)
    assert report == check(b)
    return {
        "equal": True,
        "sha256": report,
        "vocabulary_size": len(a),
        "probes": 64,
        "fit_examples": sum(map(len, fit.values())),
        "validation_examples": sum(map(len, val.values())),
        "strings": len(strings),
    }


def move(pairs, device):
    return {k: tuple(t.to(device) for t in pair) for k, pair in pairs.items()}


def restore(key, record):
    path = FACTORS / (key + ".safetensors")
    if sha(path) != record["factor_sha256"]:
        raise ValueError("Changed factors")
    tensors = load(path.read_bytes())
    return {
        k: tuple(tensors[k + "." + suffix] for suffix in "AB")
        for k in ("q", "v", "mlp")
    }


def train(model, key, rows, i):
    path = FACTORS / (key + ".safetensors")
    meta = path.with_suffix(".json")
    seed = DESIGN["seed"] + i
    config = {
        "init_seed": seed,
        "fit_sha256": digest(rows),
        "design_sha256": digest(DESIGN),
    }
    if i < 20 and meta.exists():
        record = read(meta)
        assert config.items() <= record.items()
        return restore(key, record), record
    pairs = model.fit(rows, seed)
    tensors = {
        k + "." + suffix: t
        for k, pair in pairs.items()
        for suffix, t in zip("AB", pair, strict=True)
    }
    assert all(t.isfinite().all() for t in tensors.values())
    with path.open("xb") as f:
        f.write(save(tensors))
    record = dict(
        **config,
        factor_sha256=sha(path),
        factor_bytes=path.stat().st_size,
        parameters=sum(t.numel() for t in tensors.values()),
        operator_sha256=hashes(operators(pairs)),
    )
    write(meta, record)
    print("Fitted", key, flush=True)
    return restore(key, record), record


@torch.no_grad()
def parity(model, rows, pairs):
    report = {"examples_sha256": digest(rows), "dtype": "float32"}
    outputs = {}
    for device in ("mps:0", "cpu"):
        model.model.to(device)
        b = model.encode(rows)
        delta = operators(move(pairs, device))
        outputs[device] = {}
        for name, d in (("Base", None), ("adapted", delta)):
            cached = model.logits(b, delta=d)
            with model.applied(d):
                full = model.model(input_ids=b.ids, use_cache=False).logits[
                    b.row, b.pos
                ]
            diff = float((cached - full).abs().max())
            report.setdefault("cached_vs_full", {}).setdefault(device, {})[name] = diff
            assert diff < 1e-5, (device, name, diff)
            outputs[device][name] = (full.cpu(), full.log_softmax(-1).cpu())
        outputs[device]["ops"] = {k: t.cpu() for k, t in delta.items()}
    model.model.to("mps:0")
    a, b = outputs.values()
    report["mps_vs_cpu"] = {
        name: {
            "max_abs_logit": float((a[name][0] - b[name][0]).abs().max()),
            "max_abs_log_prob": float((a[name][1] - b[name][1]).abs().max()),
        }
        for name in ("Base", "adapted")
    }
    report["operator_max_abs"] = {
        k: float((t - b["ops"][k]).abs().max()) for k, t in a["ops"].items()
    }
    return report
