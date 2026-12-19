"""Recompute the width-1536 teacher prerequisite separately from print performance."""

from __future__ import annotations

import json
import math
from pathlib import Path

from artifacts import ORIGINAL, manifest
from full_blank import BLANK
from full_freeze import TRAINED
from full_scope import FUNCTIONAL, TARGETS
from metrics import Row, canonical, check, sha, SUITES
from teacher_inputs import (
    HEADS,
    INNER,
    PREVIOUS,
    PROSE,
    SEED,
    TEACHERS,
    TOKENIZER,
    VOCAB,
    WIDTH,
    verify_bank,
)
from validation import BANK, measured

PREVIOUS_DATA = "54e416b87e35648581b1e1dafdd83e8733e69591e4b9f970115320c56d6361e1"
PLANNED = (
    "naive-average",
    "static-rope-ot",
    "closed-loop-compiler",
    "code",
    "math",
    "mean",
    "blind-mamba-1.4b",
    "blind-mamba-2.8b",
)
POINTER = "muat-study51-from-scratch-truth-test-vol:/native1536/frozen/SHA256SUMS"


def commitment(data: Row) -> str:
    return f"{sha(manifest(data['files']))}  {POINTER}\n"


def healthy(rows: Row) -> bool:
    check(set(rows) == set(TEACHERS), "Incomplete teacher cohort")
    return all(1 <= r["projected_ppl"] < 25 for r in rows.values())


def likelihood(record: Row, ids: list[int], common: bool) -> float:
    logs = record["logprobs"]
    check(
        record["ids"] == ids and len(logs) == len(ids) == 128 and all(logs),
        "Teacher panel",
    )
    check(
        all(math.isfinite(x) and x <= 0 for seq in logs for x in seq),
        "Teacher likelihoods",
    )
    count = sum(map(len, logs))
    check(
        record["tokens"] == count and (not common or count == 13854),
        "Teacher token count",
    )
    value = math.exp(-math.fsum(map(math.fsum, logs)) / count)
    check(math.isclose(record["ppl"], value, rel_tol=1e-12), "Teacher perplexity")
    return value


def layout(stored: Row, depth: int) -> int:
    config = stored["config"]
    for k, v in dict(
        hidden_size=WIDTH,
        intermediate_size=INNER,
        num_hidden_layers=depth,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        head_dim=64,
        vocab_size=VOCAB,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        attention_bias=True,
        architectures=["LlamaForCausalLM"],
    ).items():
        check(config[k] == v, "Full-width config")
    shapes = {
        "model.embed_tokens.weight": [VOCAB, WIDTH],
        "model.norm.weight": [WIDTH],
        "lm_head.weight": [VOCAB, WIDTH],
    }
    for i in range(depth):
        p = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[p + norm + ".weight"] = [WIDTH]
        for k in "qkvo":
            shapes[p + f"self_attn.{k}_proj.weight"] = [WIDTH, WIDTH]
            shapes[p + f"self_attn.{k}_proj.bias"] = [WIDTH]
        for k in ("gate", "up", "down"):
            shapes[p + f"mlp.{k}_proj.weight"] = (
                [WIDTH, INNER] if k == "down" else [INNER, WIDTH]
            )
    check(
        stored["shapes"] == shapes
        and stored["unit_gains"]
        == sorted(k for k in shapes if k.endswith("norm.weight")),
        "Full-width tensors or gains",
    )
    return sum(math.prod(s) for s in shapes.values())


def teachers(dev: Row, split: Row, base: Path) -> Row:
    data = dev["full1536"]
    files = data["files"]
    verify_bank(dev["atlas"])
    result = {}
    check(set(data["teachers"]) == set(TEACHERS), "Teacher roster")
    for key, (repo, src, tokenizer) in TEACHERS.items():
        entry = data["teachers"][key]
        h = entry["health"]
        engine = entry["engine"]
        donor = dev["atlas"]["candidates"][repo.lower()]
        (header,) = [
            r for r in dev["fitted"]["inventory"]["headers"] if r["repo"] == repo
        ]
        depth, width, _ = header["config"]
        check(
            header["split"] == "fit"
            and h["repo"] == repo
            and h["revision"] == donor["revision"] == header["revision"]
            and h["config"] == header["sha256"]
            and h["component"] == donor["component"]
            and h["tokenizer"] == tokenizer
            and h["trust_remote_code"] is False
            and sha(canonical(h["shards"])) == donor["identity"],
            "Teacher origin",
        )
        bank = files if src.startswith("native1536/") else dev["fitted"]["files"]
        for path, expected in {**h["shards"], "tokenizer.json": tokenizer}.items():
            check(bank[f"{src}/{path}"] == expected, "Source file")
        folder = f"native1536/teachers/{key}/"
        check(
            files[folder + "health.json"] == sha(canonical(h))
            and files[f"native1536/prose/{key}/receipt.json"] == sha(canonical(engine)),
            "Teacher receipt",
        )
        check(
            h["implementation"]
            == {
                p: sha((base / p).read_bytes())
                for p in ("projection.py", "teacher_inputs.py", "teacher_health.py")
            }
            and engine["script"] == sha((base / "teacher_prose.py").read_bytes()),
            "Projection script",
        )
        check(
            h["layers"] == depth
            and h["source_width"] == width
            and len(h["layers_fit"]) == depth,
            "Teacher dimensions",
        )
        layout(entry["stored"], depth)
        check(
            h["files"]["tokenizer.json"] == TOKENIZER
            and all(files[folder + k] == v for k, v in h["files"].items())
            and engine["checkpoint"] == h["files"]["model.safetensors"],
            "Projected checkpoint",
        )
        check(
            engine["vllm"] == "0.10.1.1"
            and engine["prose"] == h["prose"] == split["prose_sha256"] == PROSE,
            "Teacher evaluator",
        )
        projection = h["basis"]
        check(
            projection["rank"] == WIDTH
            and projection["seed"] == SEED
            and 0 < projection["energy"] <= 1
            and 0 <= projection["orthogonality_error"] < 1e-8,
            "Activation basis",
        )
        check(
            h["probes"]
            == dict(
                bank=BANK,
                counts=[4096, 512, 512],
                indices="db06325105e17ab2cef03e2ebb91283feebcb84bcc9040c0deb07460269802fe",
            ),
            "Calibration sample",
        )
        for fit in (
            h["readout"],
            *[layer[k] for layer in h["layers_fit"] for k in ("o", "down")],
        ):
            check(
                0 <= fit["after"] <= fit["before"] < math.inf
                and 0 < fit["penalty"] < math.inf,
                "Ridge fit",
            )
        ids = split["passages"]
        result[key] = dict(
            repo=repo,
            revision=h["revision"],
            component=h["component"],
            layers=depth,
            source_width=width,
            energy=projection["energy"],
            native_ppl=likelihood(h["native"], ids, False),
            native_tokens=h["native"]["tokens"],
            transformers_ppl=likelihood(h["projected"], ids, True),
            projected_ppl=likelihood(engine, ids, True),
            projected_tokens=engine["tokens"],
            checkpoint=engine["checkpoint"],
        )
    return result


def inputs(dev: Row) -> Row:
    data = dev["full1536"]
    scope = data["scope"]
    check(
        data["files"]["native1536/scope.json"] == sha(canonical(scope))
        and scope["functional"] == FUNCTIONAL
        and scope["hyper"] == dev["fitted"]["source"]["checkpoints/3-49.safetensors"],
        "Conditioning artifacts",
    )
    pool = dev["atlas"]["candidates"]
    fit = {d["component"] for d in pool.values()}
    check(
        scope["fit"]
        == sorted(k for k, v in pool.items() if v["chart"] == "causal_text_llm")
        and scope["fit_overlap"] == [],
        "Fit membership",
    )
    targets = scope["targets"]
    for key, repo in TARGETS.items():
        src = targets[key]
        (header,) = [
            r for r in dev["fitted"]["inventory"]["headers"] if r["repo"] == repo
        ]
        check(
            src["repo"] == repo
            and src["revision"] == header["revision"]
            and src["split"] == header["split"] == "val"
            and src["component"] not in fit,
            "Validation target",
        )
    for key in ("mamba-1.4b", "mamba-2.8b"):
        origin = dev["prints"][key]["target"]
        check(
            targets[key]
            == dict(
                repo=origin["repo"],
                revision=origin["revision"],
                component=origin["component"],
                attention_tensors=0,
                split="heldout",
            )
            and origin["component"] not in fit,
            "Blind target",
        )
    vectors = scope["vectors"]
    check(
        set(vectors) == set(scope["encoded"]) == set(targets) | {"pareto", "mean"}
        and all(
            len(v) == 128 and all(math.isfinite(x) for x in v)
            for group in (vectors, scope["encoded"])
            for v in group.values()
        )
        and vectors["pareto"]
        == [(x + y) / 2 for x, y in zip(vectors["code"], vectors["math"], strict=True)],
        "Fingerprint geometry",
    )
    jobs = dev["fitted"]["jobs"][:48]
    for suite in SUITES:
        count = sum(
            (i + 1) * 256 // 48 - i * 256 // 48
            for i, job in enumerate(jobs)
            if suite in pool[job["repo"].lower()]["screens"]
        )
        check(
            scope["masks"][suite] == dict(addresses=count, excluded_mass=0),
            "Scope mask",
        )
    return dict(
        targets=targets,
        fit_overlap=scope["fit_overlap"],
        masks=scope["masks"],
        hyper=scope["hyper"],
    )


def floor(dev: Row, split: Row) -> Row:
    data = dev["full1536"]
    files = data["files"]
    blank = data["blank"]
    receipt = blank["receipt"]
    count = layout(blank["stored"], 16)
    folder = f"models/{BLANK}/"
    check(
        files[folder + "print.json"] == sha(canonical(receipt))
        and receipt["name"] == BLANK
        and receipt["base_checkpoint"] is None
        and receipt["seed"] == 51
        and receipt["sgd_tokens"] == 0
        and receipt["donors"] == []
        and receipt["parameters"] == count
        and receipt["sha256"]["tokenizer.json"] == TOKENIZER
        and all(files[folder + k] == v for k, v in receipt["sha256"].items()),
        "Blank identity",
    )
    model = receipt["sha256"]["model.safetensors"]
    records = blank["measurements"]
    for task, row in records.items():
        prefix = f"native1536/blank/{task}/"
        raw = json.dumps(
            {k: v for k, v in row.items() if k != "items"},
            sort_keys=True,
            allow_nan=False,
        ).encode()
        check(
            files[prefix + "receipt.json"] == sha(raw)
            and all(
                files[prefix + "native/" + k] == h
                for k, h in row.get("artifacts", {}).items()
            ),
            "Blank artifacts",
        )
        if task in SUITES:
            reference = dev["fitted"]["measurements"]["matched-blank"][task]
            check(row["items"] == reference["items"], "Upstream question binding")
    return dict(
        checkpoint=model,
        parameters=count,
        **measured(BLANK, records, model, split, dev["installations"]),
    )


def replay_full(dev: Row, split: Row, base: Path) -> Row:
    data = dev["full1536"]
    files = data["files"]
    check(
        set(data) == {"files", "teachers", "scope", "previous", "blank"}
        and data["previous"]
        == "338d5374f598fbcbe8842e5ff4ca3054a9c279a1f5383bbb2c6e07ada23777a8"
        and files["SHA256SUMS"] == ORIGINAL
        and files["frozen/SHA256SUMS"] == TRAINED
        and files["frozen/development.json.gz"] == PREVIOUS,
        "Previous volume",
    )
    rows = teachers(dev, split, base)
    passed = healthy(rows)
    check(not passed, "Changed teacher outcome requires a separate synthesis record")
    return dict(
        status="blocked_before_synthesis",
        width=WIDTH,
        heads=HEADS,
        intermediate=INNER,
        teachers=rows,
        teacher_ppl_limit=25,
        teachers_healthy=passed,
        eligible=False,
        scope=inputs(dev),
        models={BLANK: floor(dev, split)},
        unmeasured=["full1536-" + key for key in PLANNED],
    )
