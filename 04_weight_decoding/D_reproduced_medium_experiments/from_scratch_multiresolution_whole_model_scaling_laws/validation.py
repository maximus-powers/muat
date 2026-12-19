"""Portable checks on projected teachers, learned parameters and measured prints."""

from __future__ import annotations

import json
import math
import struct
from typing import Any
from confirmation import judge
from design import CORPORA, NEURAL, RETRIEVAL, ROSTER, PRIMARY, design, tasks
from metrics import (
    Row,
    SUITES,
    IMAGES,
    check,
    sha,
    canonical,
    benchmark,
    induction,
    retention,
)

INVENTORY = "bd6edc3dcf468d4c022fad27ea4c71a9495afcdaa0abc57cddd7371c9f96fdcb"
BANK = "a0a2340c813cbdf7fc0c9be22fe9fefe4cf06614bfe7469d9ef257efd61fd021"
STRATA = (
    "full_vocab_lexical",
    "rope_phase_induction",
    "counterfactual_prefix_and_null_sink",
)
PEAKS = ("raw_cosine", "aligned_cosine", "gauge_cosine")
DENSE = ("naive-average", "ghn3", "pdiff")


def hexid(s: Any) -> bool:
    return (
        isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
    )


def inventory(data: Row, atlas: Row) -> list[list[int]]:
    rows = data["headers"]
    check(
        sha(canonical(data) + b"\n") == INVENTORY
        and len(rows) == 158
        and data["catalogue"] == 160000
        and not data["explicit"],
        "Inventory drift",
    )
    pins = {r["repo"]: r["revision"] for r in rows}
    check(
        len(pins) == len(rows) and all(hexid(r["sha256"]) for r in rows), "Header pins"
    )
    for r in atlas["candidates"].values():
        check(pins[r["repo"]] == r["revision"], "Missing donor header")
    for repo, r in atlas["targets"].items():
        check(pins[repo] == r["revision"], "Missing target header")
    return [list(t) for t in sorted({tuple(r["config"]) for r in rows})]


def fit_check(data: Row, atlas: Row) -> None:
    check(set(data) == {str(n) for n in CORPORA}, "Missing fit")
    prev: set[int] = set()
    for n in CORPORA:
        group = data[str(n)]
        r = group["hyper"]
        d = group["decoder"]
        check(
            r["checkpoint"] == d["hyper"]
            and r["fit_counts"][0] == d["corpus"] == n
            and r["seed"] == 49
            and r["steps"] == 384
            and r["active"] == 110224
            and hexid(r["checkpoint"]),
            "Hypernetwork fit",
        )
        check(
            len(r["loss"]) == 12
            and all(math.isfinite(x) and x >= 0 for x in r["loss"]),
            "Hypernetwork loss",
        )
        if n < 10000:
            indices = set(r["indices"])
            check(
                len(indices) == len(r["indices"]) == n and prev < indices,
                "Small fit mask",
            )
            prev = indices
        check(
            group["crossings"] == 0
            and group["fit_rows"] == n
            and hexid(group["identities"]),
            "Fit identities",
        )
        check(
            d["steps"] == 768
            and d["seed"] == 51
            and d["target_sgd_tokens"] == 0
            and d["objective"] == "fit_parameter_row_mse"
            and len(d["history"]) == 13
            and all(math.isfinite(x) and x >= 0 for x in d["history"])
            and hexid(d["sha256"]),
            "Training trace",
        )
        check(
            {
                "decoder.0.weight",
                "decoder.2.weight",
                "rows.weight",
                "depth.weight",
                "family.weight",
                "hyper.atom.weight",
                "hyper.keys.weight",
                "bridge.weight",
            }
            <= set(d["active"]),
            "Untrained decoder head",
        )
        anchors = d["anchors"]
        check(
            sha(canonical(anchors)) == d["source"]
            and len(anchors) == 4
            and len({r["component"] for r in anchors}) == 3,
            "Weight supervision",
        )
        for a in anchors:
            check(
                a["split"] == "fit"
                and a["component"]
                not in {j["component"] for j in atlas["targets"].values()}
                and all(hexid(a[k]) for k in ("raw", "aligned"))
                and (n >= 10000 or a["idx"] in r["indices"]),
                "Teacher split",
            )


def layout(name: str, record: Row, atlas: Row) -> None:
    d = design(name)["depth"]
    dense = name in DENSE
    state = record["stored"]
    cfg = state["config"]
    check(
        cfg["architectures"] == ["UltraCircuitForCausalLM"]
        and cfg["torch_dtype"] == "bfloat16"
        and cfg["active_suite"] is None
        and cfg["num_hidden_layers"] == d
        and cfg["hidden_size"] == 64
        and cfg["intermediate_size"] == 192
        and cfg["side"] == 16
        and cfg["r_atom"] == 8
        and cfg["num_attention_heads"] == cfg["num_key_value_heads"] == 1
        and cfg["vocab_size"] == 152064
        and cfg["k"] == 2
        and cfg["rope_theta"] == 10000
        and cfg["mlp_only_layers"] == list(range(0, d, 1 if dense else 2)),
        "Stored architecture",
    )
    shapes = {
        "embedding": [152064, 64],
        "unembedding": [152064, 64],
        "final_norm": [64],
    }
    for i in range(d):
        keys = {k: [1, 64, 64] for k in "qkvo"}
        keys.update(
            input_norm=[64],
            post_norm=[64],
            gate=[192, 64],
            up=[192, 64],
            down=[64, 192],
        )
        if i % 2 and not dense:
            keys.update(
                {
                    "atoms.gate": [256, 8, 64],
                    "atoms.up": [256, 8, 64],
                    "atoms.down": [256, 64, 8],
                    "atoms.left": [16, 64],
                    "atoms.right": [16, 64],
                    "sinks": [2, 64],
                }
            )
        shapes.update({f"{i}.{k}": shape for k, shape in keys.items()})
    check(
        shapes == state["shapes"]
        and sum(math.prod(v) for v in shapes.values()) == record["parameters"],
        "Emitted tensor layout",
    )
    if name not in RETRIEVAL:
        check(
            not cfg["provenance"]
            and not cfg["lineages"]
            and not cfg["ancestral_donors"],
            "Unexpected routed access",
        )
        return
    bank = {a["identity"]: a for a in atlas["candidates"].values()}
    check(
        cfg["ancestral_donors"] == sorted(bank)
        and cfg["lineages"]
        == cfg["ancestral_lineages"]
        == sorted({j["component"] for j in bank.values()}),
        "Ancestry mismatch",
    )
    trace = record["details"]["routing"]
    blocks = cfg["provenance"][1]
    check(
        len(blocks) == 48
        and len(set(trace["sketches"])) == 48
        and all(hexid(h) for h in trace["sketches"]),
        "Operator count",
    )
    check(
        cfg["provenance"] == [blocks if i % 2 else [] for i in range(d)],
        "Layer provenance",
    )
    used = set()
    counts = dict.fromkeys(SUITES, 0)
    for i, item in enumerate(blocks):
        b = item["block"]
        check(
            sha(canonical(b)) == item["sha256"]
            and b["start"] == i * 256 // 48
            and b["stop"] == (i + 1) * 256 // 48,
            "Address drift",
        )
        (source,) = b["source_donors"]
        check(source in bank and source not in used, "Unknown or repeated donor")
        used.add(source)
        donor = bank[source]
        check(
            b["source_lineages"] == [donor["component"]]
            and b["eligible_suites"] == sorted(donor["screens"]),
            "Unscreened address",
        )
        for s in b["eligible_suites"]:
            counts[s] += b["stop"] - b["start"]
    check(
        trace["masks"]
        == {k: dict(addresses=v, excluded_mass=0.0) for k, v in counts.items()}
        and counts["gsm8k"] == 0,
        "Excluded activation mass",
    )


def probes(params: Row, details: Row) -> None:
    n = params["probes"]
    stride = 1048576 // n
    stops = [math.ceil(x / stride) for x in (0, 152064, 597504, 1048576)]
    counts = [b - a for a, b in zip(stops[:-1], stops[1:], strict=True)]
    check(
        details["panel"] == dict(counts=counts, stride=stride, bank=BANK, chunk=16384)
        and len(details["passes"]) == params["sweeps"]
        and 0 < details["peak_cuda"] < 4_000_000_000,
        "Probe coverage",
    )
    for sweep in details["passes"]:
        check(
            sweep["counts"] == dict(zip(STRATA, counts, strict=True))
            and len(sweep["second_moment"]) == params["depth"]
            and all(
                math.isfinite(x) and x > 0
                for x in [*sweep["second_moment"], sweep["eos_norm"]]
            ),
            "Incomplete sweep",
        )


def audit_check(
    name: str, row: Row, record: Row, tuples: list[list[int]], teachers: list[str]
) -> Row:
    config = record["stored"]["config"]
    check(
        row["checkpoint"] == record["sha256"]["model.safetensors"]
        and row["sources"] == teachers
        and row["inventory"] == INVENTORY,
        "Audit binding",
    )
    key = [config["num_hidden_layers"], config["hidden_size"], config["side"] ** 2]
    check(key not in tuples, "Live configuration clone")
    stats: Row = dict(config_clones=0)
    if name in RETRIEVAL:
        check(
            row.get("rejection") == "Configuration clone or lineage conflict"
            and "certificate" not in row,
            "Missing ancestry rejection",
        )
        deletions = row["block_deletions"]
        check(
            set(deletions) == set(config["lineages"]) == set(row["shares"])
            and len(deletions) == 20
            and len({d["sha256"] for d in deletions.values()}) == 20,
            "Lineage coverage",
        )
        total = math.fsum(r["l2"] for r in deletions.values())
        for k, r in deletions.items():
            count = sum(
                b["block"]["stop"] - b["block"]["start"]
                for b in config["provenance"][1]
                if b["block"]["source_lineages"] == [k]
            )
            check(
                r["parameters"] == count * 3 * 64 * 8 * (key[0] // 2)
                and hexid(r["sha256"])
                and r["l2"] > 0
                and math.isclose(row["shares"][k], r["l2"] / total, rel_tol=1e-12),
                "Lineage effect",
            )
        stats.update(shares=row["shares"], rejection=row["rejection"])
        scores = row["projected"]["scores"]
    else:
        cert = row["certificate"]
        check(
            sha(canonical({k: v for k, v in cert.items() if k != "sha256"}))
            == cert["sha256"]
            and cert["inventory"] == tuples
            and cert["config"] == key
            and cert["config_clones"] == 0
            and cert["zero_base_trunk"] is True
            and len(cert["source_donors"]) == 4
            and cert["max_allowed_cosine"] == 0.9999,
            "Projected certificate",
        )
        stats["certificate"] = cert["sha256"]
        scores = cert
    check(all(0 <= scores[k] <= 1 + 1e-12 for k in PEAKS), "Similarity bounds")
    stats.update({k: scores[k] for k in PEAKS})
    stats["below_limit"] = all(scores[k] < 0.9999 for k in PEAKS)
    return stats


def runtime_check(name: str, record: Row, measurements: Row, original: Row) -> None:
    cfg = record["stored"]["config"]
    registered = record["sha256"]
    files = {
        k: v
        for k, v in original.items()
        if k not in {"config.json", "model.safetensors"}
    }
    check(
        set(registered) == set(original)
        and all(registered[k] == v for k, v in files.items())
        and sha((json.dumps(cfg, sort_keys=True, indent=2) + "\n").encode())
        == registered["config.json"],
        "Tokenizer or model configuration drift",
    )
    for task, r in measurements.items():
        if task not in SUITES:
            continue
        prefix = {
            "lm_eval": ["lm_eval", "run", "--model", "vllm"],
            "lighteval": ["lighteval", "vllm"],
            "evalplus": ["evalplus.evaluate", "--model"],
        }[r["package"]]
        check(r["command"][: len(prefix)] == prefix, "Upstream invocation")
        if name not in RETRIEVAL:
            check(
                "active_suite" not in r and "config_sha256" not in r,
                "Unrequested routing",
            )
            continue
        view = dict(cfg, active_suite=task)
        if r.get("coalesced") is True:
            merged: list[Row] = []
            for entry in cfg["provenance"][1]:
                b = entry["block"]
                if (
                    merged
                    and task in b["eligible_suites"]
                    and task in merged[-1]["eligible_suites"]
                ):
                    a = merged.pop()
                    merged.append(
                        dict(
                            start=a["start"],
                            stop=b["stop"],
                            source_donors=a["source_donors"] + b["source_donors"],
                            source_lineages=sorted(
                                set(a["source_lineages"] + b["source_lineages"])
                            ),
                            eligible_suites=[task],
                        )
                    )
                else:
                    merged.append(b)
            blocks = [dict(block=b, sha256=sha(canonical(b))) for b in merged]
            view["provenance"] = [
                blocks if layer else [] for layer in cfg["provenance"]
            ]
        check(
            r["config_sha256"] == sha(json.dumps(view, sort_keys=True).encode()),
            "Suite configuration mismatch",
        )


def measured(name: str, records: Row, checkpoint: str, split: Row, env: Row) -> Row:
    check(set(records) == set(tasks(name)), "Trained panel coverage")
    summary: Row = {}
    for task, r in records.items():
        pkg = r.get("package", "lm_eval")
        check(
            (r["task"], r["arm"], r["checkpoint"], r["vllm"])
            == (task, name, checkpoint, "0.10.1.1")
            and r["image"] == IMAGES[pkg]
            and r["packages"] == env[pkg]["packages"],
            "Measurement identity",
        )
        if task == "retention":
            summary[task] = retention(r["witnesses"], split["passages"])
            check(summary[task]["tokens"] == 13854, "Suffix coverage")
        elif task == "induction":
            summary[task] = induction(r["trials"])
        else:
            if name in RETRIEVAL:
                check(
                    r.get("active_suite") == task and hexid(r.get("config_sha256")),
                    "Suite binding",
                )
            if task in ("mbpp", "humaneval"):
                check(
                    {k: judge(pair) for k, pair in r["outcomes"].items()}
                    == r["scores"],
                    "Native EvalPlus pair",
                )
            check(all(hexid(h) for h in r["artifacts"].values()), "Native digest")
            summary[task] = benchmark(task, r, split)
    summary["primary"] = {
        k: sum(summary[t][k] for t in PRIMARY) for k in ("correct", "n")
    }
    return summary


def input_check(name: str, details: Row, dev: Row) -> None:
    target = design(name)["target"]
    if name.startswith("blind-"):
        # CUDA reduction order in the original standardized entropy calculation
        # is device-dependent. Bind the exact 128-value input digest as well.
        fingerprint = dev["prints"]["mamba-" + target]["target"]
        expected = {
            "1.4b": "66fde23b2fee47947333d039f2e2c2f30adbe8a55fb5a5da25d3b4bb21ec82ff",
            "2.8b": "ab7d993e049955e732f1161b6cadb93592d1d54e72f8c64292f5f5d778966250",
        }[target]
        check(
            details["blind"] == fingerprint
            and fingerprint["attention_tensors"] == 0
            and fingerprint["component"]
            not in {d["component"] for d in dev["atlas"]["candidates"].values()},
            "Blind target drift",
        )
    else:
        vector = dev["prints"]["condition-" + target]["contrast"]["vectors"][target]
        expected = sha(canonical(struct.unpack("<128f", struct.pack("<128f", *vector))))
    check(details["input"] == expected, "Fingerprint substitution")


def origin_checks(dev: Row) -> list[str]:
    data = dev["fitted"]
    names = {"neural-code", "neural-math", "neural-pareto", *RETRIEVAL}
    targets = dev["prints"]["condition-pareto"]["contrast"]["targets"]
    components = {dev["atlas"]["candidates"][k]["component"] for k in targets.values()}
    check(
        len(components) == 1 and set(data["components"]) == names,
        "Target component coverage",
    )
    (origin,) = components
    conflicts = []
    for name in sorted(names):
        r = data["components"][name]
        rec = data["prints"][name]
        teachers = data["fits"][str(rec["design"]["corpus"])]["decoder"]["anchors"]
        overlap = origin in {a["component"] for a in teachers}
        routed = origin in rec["stored"]["config"]["lineages"]
        check(
            r["component"] == origin
            and r["checkpoint"] == rec["sha256"]["model.safetensors"]
            and r["in_teachers"] is overlap
            and r["in_operators"] is routed,
            "Target component mismatch",
        )
        if overlap or routed:
            check(
                r.get("rejection") == "Configuration clone or lineage conflict"
                and "certificate" not in r,
                "False target independence",
            )
            conflicts.append(name)
    return conflicts


def replay_fitted(dev: Row, split: Row, old: Row) -> Row:
    data = dev["fitted"]
    atlas = dev["atlas"]
    tuples = inventory(data["inventory"], atlas)
    fit_check(data["fits"], atlas)
    teachers = [a["raw"] for a in data["fits"]["115060"]["decoder"]["anchors"]]
    check(
        all(set(data[k]) == set(ROSTER) for k in ("prints", "measurements", "audits")),
        "Fitted roster",
    )
    models: Row = {}
    prompts: Row = {}
    for name in ROSTER:
        r = data["prints"][name]
        params = design(name)
        check(
            r["design"] == params
            and r["name"] == name
            and r["base_checkpoint"] is None
            and r["sgd_tokens"] == 0
            and all(hexid(x) for x in r["sha256"].values()),
            "Print design",
        )
        layout(name, r, atlas)
        runtime_check(
            name, r, data["measurements"][name], dev["prints"]["circuit-16"]["sha256"]
        )
        check(
            len(r["variance"]) == 3
            and all(math.isfinite(v) and v > 0 for v in r["variance"]),
            "Residual variance",
        )
        for task, item in data["measurements"][name].items():
            if task in SUITES:
                check(
                    set(item["items"]) == set(item["scores"])
                    and prompts.setdefault(task, item["items"]) == item["items"],
                    "Unpaired upstream prompts",
                )
        details = r["details"]
        if name in (*NEURAL, *RETRIEVAL):
            train = data["fits"][str(params["corpus"])]["decoder"]
            check(
                details["decoder"] == train["sha256"]
                and details["hyper"] == train["hyper"]
                and hexid(details["input"]),
                "Decoder identity",
            )
            input_check(name, details, dev)
            if name in RETRIEVAL:
                probes(params, details)
        elif name in DENSE:
            check(details["sources"] == teachers, "Comparison teachers")
            if name != "naive-average":
                check(
                    hexid(details["trained"])
                    and details["revision"]
                    == {
                        "ghn3": "b3289ac20dc151da49913d638b56656002cab213",
                        "pdiff": "0ecca89fe6cdf4faaecad7d563c5e70d7c2a3d36",
                    }[name],
                    "Comparison implementation",
                )
        checkpoint = r["sha256"]["model.safetensors"]
        m = measured(
            name, data["measurements"][name], checkpoint, split, dev["installations"]
        )
        m.update(
            parameters=r["parameters"],
            checkpoint=checkpoint,
            variance=r["variance"],
            audit=audit_check(name, data["audits"][name], r, tuples, teachers),
        )
        if name in RETRIEVAL:
            m["peak_cuda"] = details["peak_cuda"]
            m["distinct_summaries"] = len(
                {sha(canonical(s)) for s in details["passes"]}
            )
        models[name] = m
    check(
        len({m["checkpoint"] for m in [*old.values(), *models.values()]})
        == len(old) + len(ROSTER),
        "Repeated print",
    )
    return models


def provenance(data: Row, atlas: Row) -> int:
    ids = (
        "8d188c5572320f576c5299cfdfd70877d54f38a4022dd9e3204f1332688ad598",
        "e4ef4c090de240bc5b947e2f7d41f26922bf70bd1c69ba303db52806f14c0ff9",
        "5b5ff01aca42940f6d539bc6b4615c3f66d31856fb312ec1750b5bf91a3a15a7",
        "d41b8cc02bc187200cf2526f6d8f12f77add899089131105fc1885d47a6466ee",
    )
    check(
        len(data["source"]) == 148
        and sha(canonical(data["source"]))
        == "c92e67599d2f005854d20db91df5567059a6de045afcd644998629b468ac7b2c",
        "Hypernetwork inventory drift",
    )
    events = []

    def log(record: Row, name: str, task: str, image: str) -> None:
        check(
            record["path"].startswith("logs/" + name + "/" + task + "/")
            and record["image"] == image
            and hexid(record["bundle"])
            and hexid(record["sha256"])
            and data["files"][record["path"]] == record["sha256"]
            and 0 < record["start"] < record["finish"],
            "Execution trace",
        )
        events.extend([(record["start"], 1), (record["finish"], -1)])

    check(
        data["control"]
        == "79dcae9d453c891b29af56594ac5bf4825803e1d7d7aad07f4b9115c420aad2a",
        "Calibration digest",
    )
    for n, key in zip(CORPORA, ids, strict=True):
        fit = data["fits"][str(n)]
        check(fit["identities"] == key, "Fit split drift")
        log(fit["train"], str(n), "train", IMAGES["lm_eval"])
        if n < 10000:
            log(fit["corpus"], str(n), "corpus", IMAGES["lm_eval"])
    check(
        data["screen"]["sha256"] == BANK
        and not any(data["screen"]["hits"].values())
        and data["screen"]["max_cosine"] < data["screen"]["threshold"]
        and data["screen"]["counts"] == [152064, 445440, 451072],
        "Screen coverage",
    )
    jobs = data["jobs"]
    check(
        len(jobs) == 51 and len({j["repo"] for j in jobs}) == 51,
        "Live sketch inventory",
    )
    for j in jobs[:48]:
        donor = atlas["candidates"][j["repo"].lower()]
        check(
            j["donor"]
            and j["split"] == "fit"
            and j["revision"] == donor["revision"]
            and j["component"] == donor["component"]
            and set(j["clean"]) & set(SUITES) == set(donor["screens"]),
            "Operator eligibility",
        )
    for name in ROSTER:
        r = data["prints"][name]
        log(r["log"], name, "generate", IMAGES["lm_eval"])
        if name in RETRIEVAL:
            check(
                r["details"]["routing"]["sketches"]
                == [data["source"][f"sketches/{i:03}.safetensors"] for i in range(48)],
                "Operator identity",
            )
        for task, rec in data["measurements"][name].items():
            log(rec["log"], name, task, rec["image"])
    peak = running = 0
    for _, step in sorted(events):
        running += step
        peak = max(peak, running)
    check(peak <= 8 and running == 0, "Worker ceiling")
    return peak


def trend(values: list[int], names: list[str], models: Row) -> Row:
    x = list(map(math.log, values))
    y = [math.log(models[k]["retention"]["ppl"]) for k in names]
    u, v = math.fsum(x) / len(x), math.fsum(y) / len(y)
    beta = math.fsum((a - u) * (b - v) for a, b in zip(x, y, strict=True)) / math.fsum(
        (a - u) ** 2 for a in x
    )
    total = math.fsum((b - v) ** 2 for b in y)
    residual = math.fsum(
        ((b - v) - beta * (a - u)) ** 2 for a, b in zip(x, y, strict=True)
    )
    return dict(
        x=values,
        arms=names,
        slope=beta,
        intercept=v - beta * u,
        r_squared=1 - residual / total if total else None,
    )


def contrasts(models: Row) -> Row:
    from design import DEPTHS, SCALES

    scaling = dict(
        probes=trend(
            list(SCALES), [f"probe-{s}" for s in SCALES[:-1]] + ["closed"], models
        ),
        depth=trend(
            list(DEPTHS), ["closed"] + [f"depth-{s}" for s in DEPTHS[1:]], models
        ),
        corpus=trend(
            list(CORPORA), [f"fit-{s}" for s in CORPORA[:-1]] + ["closed"], models
        ),
    )
    pairs = {}
    for t in ("code", "math", "pareto", "mean"):
        m = models["neural-" + t]
        pairs[t] = {
            k: sum(m[s]["correct"] for s in tasks_)
            for k, tasks_ in [
                ("code", ("humaneval", "mbpp")),
                ("math", ("math_500", "minerva_math")),
            ]
        }
    flip = (
        pairs["code"]["code"] > pairs["math"]["code"]
        and pairs["math"]["math"] > pairs["code"]["math"]
    )
    return dict(scaling=scaling, contrasts=pairs, flip=flip)
