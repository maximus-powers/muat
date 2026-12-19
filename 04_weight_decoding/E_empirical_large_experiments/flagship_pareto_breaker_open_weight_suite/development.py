"""Validate immutable development evidence without external packages or Git."""

from __future__ import annotations

import gzip
from pathlib import Path

from metrics import (
    Row,
    Scores,
    DEV,
    ROSTER,
    SIZES,
    PRIMARY,
    ABLATIONS,
    S_CLEAN,
    TASKS,
    canonical,
    check_metrics,
    floor,
    load,
    macro,
    need,
    parse,
    retention,
    sha,
    validate_panel,
    veto,
)
from panels import PANELS

LOCKED = "4037f9e538876e30a2a8e84ab3cfb0f9c513bf1c86831a30f631157804cee226"
PRE = "5ef04609c949d2827c111e23fc501d1478dce0a1668f314da7f4c404600ab196"
MU = "2c7c8f189435841cb4a70209af4681cf1456864eff074d5c6acf0e4dfed9f234"
PIN = "ea896d210f671c4b15995b8c7200b7a1ef433c2a"
PARTS = ("selection", "calibration")
ENGINE = {
    "lm": "lm",
    "retention": "lm",
    "light": "light",
    "live": "live",
    "mbpp": "code",
    "humaneval": "code",
    "bigcodebench": "code",
}


def inventory(file: Path, h: str, count: int) -> dict[str, str]:
    raw = file.read_bytes()
    rows = {line[66:]: line[:64] for line in raw.decode().splitlines()}
    need(sha(raw) == h and len(rows) == count, "volume inventory")
    return rows


def packages(root: Path, repo: Path | None = None) -> None:
    spec = load(root / "packages.json")
    need(
        len(spec["files"]) == 111
        and spec["digest"] == sha(canonical(spec["files"])) == LOCKED,
        "source digest",
    )
    if repo is not None:
        actual = {
            str(p.relative_to(repo)): sha(p.read_bytes())
            for p in repo.glob("0*/[a-z]*-*/src/**/*.py")
        }
        need(actual == spec["files"], "package tree")


def ids_for(index: Row) -> dict[str, list[int]]:
    need(set(index) == set(TASKS) | {"retention"}, "index coverage")
    ids = {t: [entry["index"] for entry in rows] for t, rows in index.items()}
    for t, v in ids.items():
        need(
            all(type(i) is int and i >= 0 for i in v)
            and sorted(set(v)) == v
            and all(len(e["question_sha256"]) == 64 for e in index[t]),
            "flat IDs",
        )
    return ids


def identity(r: Row, arm: str, part: str, g: str, images: Row, baseline: Row) -> None:
    x = r["execution"]
    need(
        (r["arm"], r["split"], r["group"], r["engine"], r["backend"], r["version"])
        == (arm, part, g, "v1", "vllm", "0.10.1.1"),
        "receipt identity",
    )
    need(
        r["trust_remote_code"] is False
        and r["seed"] == 0
        and r["tp"] == (2 if arm.startswith("32B") else 1)
        and r["pp"] == (2 if arm == "32B-moe" else 1),
        "engine settings",
    )
    need(
        x["block_network"] is True
        and x["image_id"] == images[ENGINE[g]]
        and r["offline"] == baseline["offline"]
        and r["packages_sha256"] == baseline["packages_sha256"],
        "runtime drift",
    )


def counters(scores: Scores, record: Row) -> None:
    need(set(scores) == set(record["panels"]) == set(TASKS), "task list")
    for t, items in scores.items():
        k = sum(items.values())
        check_metrics(dict(k=k, n=len(items), rate=k / len(items)), record["panels"][t])
    check_metrics(
        dict(
            primary_macro=macro(scores),
            macro=macro(scores, True),
            auxiliary_mbpp=sum(scores["mbpp"].values()) / len(scores["mbpp"]),
        ),
        record,
    )


def verify(root: Path) -> Row:
    pre = inventory(root / "prestage.sha256", PRE, 852)
    mu = inventory(root / "compiled.sha256", MU, 659)
    for hashes, names in (
        (
            pre,
            [
                "checkpoint_manifest.json",
                "sources.json",
                "source_sha256.json",
                "splits_manifest.json",
                "images.json",
            ],
        ),
        (
            mu,
            [
                "scoreboard.json",
                "donor_provenance.json",
                "mergekit_audit.json",
                "decontamination.json",
                "runtime/packages.json",
                "verification/reference_hashes.json",
                "verification/checkpoint_hashes.json",
                "verification/token_identity.json",
            ],
        ),
    ):
        for name in names:
            need(sha((root / Path(name).name).read_bytes()) == hashes[name], name)
    packages(root)
    dev = load(root / "scoreboard.json")
    provenance = load(root / "donor_provenance.json")
    need(
        dev["pin"] == provenance["pin"] == PIN
        and dev["heldout_generations"] == dev["heldout_scores"] == 0
        and set(dev["arms"]) == set(DEV),
        "development boundary",
    )
    need(
        sorted(provenance["S_clean"]) == sorted(dev["primary"]) == list(S_CLEAN)
        and provenance["primary_lineages"] == 1
        and len(provenance["D_clean"]) == 2,
        "provenance",
    )
    for donor in provenance["D_clean"]:
        need(
            donor["split"] == "fit" and all(donor["eligibility"][t] for t in S_CLEAN),
            "donor eligibility",
        )
    archive = parse(gzip.decompress((root / "development.json.gz").read_bytes()))
    for name, body in archive.items():
        need(sha(body.encode()) in (pre.get(name), mu.get(name)), name)

    def entry(name: str) -> Row:
        return parse(archive[name])

    counts = load(root / "splits_manifest.json")["draw"]["counts"]
    images = load(root / "images.json")
    verified = load(root / "token_identity.json")
    ref = load(root / "reference_hashes.json")
    edited = load(root / "checkpoint_hashes.json")
    need(
        set(ref) == set(DEV) - set(PRIMARY) - set(ABLATIONS)
        and set(edited) == set(PRIMARY + ABLATIONS),
        "checkpoint roster",
    )
    upstream = load(root / "checkpoint_manifest.json")
    need(
        upstream["verified_twice"] is True
        and upstream["shards"] == 161
        and sum(len(v["safetensors"]) for v in upstream["models"].values()) == 161,
        "upstream shards",
    )
    for key, value in upstream["models"].items():
        need(
            all(
                pre[f"weights/{key}/{f}"] == h for f, h in value["safetensors"].items()
            ),
            "weight hash",
        )
    need(
        sum(v["shards"] for v in edited.values()) == 65
        and sum(v["shards"] for v in ref.values()) == 92,
        "verified shards",
    )
    need(
        not any(load(root / "decontamination.json")["retained_hits"].values()),
        "fit contamination",
    )
    need(
        load(root / "mergekit_audit.json")["primary_same_shape_donor_count"]
        == dict.fromkeys(SIZES, 0),
        "reference provenance",
    )
    dev_ids = {q: ids_for(entry(f"banks/{q}/index.json")) for q in ("fit", *PARTS)}
    floors: Row = {}
    errors = []
    for arm, row in dev["arms"].items():
        inv = "inventories/" + arm + ".json"
        model = entry(inv)
        info = (ref | edited)[arm]
        need(
            info["all_sha256"]
            and info["inventory_sha256"] == sha(archive[inv].encode())
            and model["bytes"] == info["bytes"],
            "checkpoint inventory",
        )
        need(
            sum(k.endswith(".safetensors") for k in model["sha256"]) == info["shards"],
            "shards",
        )
        path = ("weights/" if arm in SIZES else "compiled/") + arm
        source = mu if arm in edited else pre
        need(
            all(source[path + "/" + f] == h for f, h in model["sha256"].items()),
            "checkpoint bytes",
        )
        if arm in edited:
            trace = entry("trace/" + arm + ".json")
            need(
                trace["parameters"] == row["parameters"] == model["parameters"]
                and trace["active_gflops_token"] == row["active_gflops_token"],
                "checkpoint accounting",
            )
        pooled: Scores = {t: {} for t in TASKS}
        all_w: list[Row] = []
        joined: list[int] = []
        if arm in ref:
            captured = entry("retention/verified/" + arm + ".json")
            full = captured.pop("witnesses")
            need(captured == verified[arm] and len(full) == 128, "capture identity")
        for j, q in enumerate(PARTS):
            ids = dev_ids[q]
            need(
                sum(len(ids[t]) for t in TASKS) == (128, 120)[j]
                and len(ids["retention"]) == 64,
                "development denominator",
            )
            code = entry(f"banks/{q}/code_ids.json")
            scores: Scores = {}
            for g in PANELS:
                name = f"evidence/{arm}/{q}/{g}.json"
                r = entry(name)
                need(
                    sha(archive[name].encode()) == row[q]["sha256"][name],
                    "receipt checksum",
                )
                identity(r, arm, q, g, images, entry(f"evidence/3B/{q}/{g}.json"))
                need(
                    r["execution"]["inventory_sha256"] == info["inventory_sha256"]
                    and r["execution"]["split_manifest_sha256"]
                    == pre["splits_manifest.json"],
                    "worker inputs",
                )
                scores.update(validate_panel(g, r, ids, code))
                if g == "retention":
                    w = r["retention"]["witnesses"]
                    if arm in ref:
                        tokenized = full[64 * j : 64 * j + 64]
                        need(
                            [
                                {
                                    k: v
                                    for k, v in item.items()
                                    if k not in ("token_ids", "finish_reason")
                                }
                                for item in tokenized
                            ]
                            == w,
                            "reference recapture",
                        )
                        w = tokenized
                    actual = retention(w, ids["retention"])
                    errors.append(check_metrics(actual, row[q]["retention"]))
                    errors.append(check_metrics(actual, dict(r["retention"], n=64)))
                    joined.extend(ids["retention"])
                    all_w.extend(w)
            counters(scores, row[q])
            for t, v in scores.items():
                need(pooled[t].keys().isdisjoint(v), "development overlap")
                pooled[t].update(v)
        counters(pooled, row["pooled"])
        errors.append(
            check_metrics(retention(all_w, joined), row["pooled"]["retention"])
        )
        if arm in SIZES:
            floors[arm] = {}
            for t, v in pooled.items():
                n = counts[t]["counts"]["heldout"]
                p = floor(sum(v.values()), len(v), n)
                check_metrics(
                    dict(reserved_n=n, diagnostic_floor=p), row["pooled"]["panels"][t]
                )
                floors[arm][t] = p
    smoke = load(root / "selection_smoke.json")
    need(set(smoke) == set(PANELS), "smoke coverage")
    ids = {t: v[:2] for t, v in dev_ids["selection"].items()}
    code = entry("banks/selection/code_ids.json")
    for c in code.values():
        c["ids"] = c["ids"][:2]
    for g, r in smoke.items():
        identity(
            r, "3B", "selection", g, images, entry(f"evidence/3B/selection/{g}.json")
        )
        validate_panel(g, r, ids, code)
        for t in PANELS[g]:
            if t in code:
                need(r["native_ids"]["ids"] == code[t]["ids"], "selection native IDs")
        need(
            r["execution"]["runner_sha256"]
            == "014e2a6ca74557c8b956cb2b49390c4ffd12a9b32283701c3a8560ccb6748090",
            "smoke runner",
        )
    smoke_retention = smoke["retention"]["retention"]
    check_metrics(
        retention(smoke_retention["witnesses"], ids["retention"]),
        dict(smoke_retention, n=2),
    )
    arms = dev["arms"]
    for size in ("3B", "7B"):
        candidates = [a for a in DEV if a.startswith(size + "-C-")]
        eligible = [
            a
            for a in candidates
            if all(
                not veto(arms[a][q]["retention"], arms[size][q]["retention"])
                for q in ("calibration", "pooled")
            )
        ]
        need(len(eligible) == 1 and eligible[0] in PRIMARY, "router selection")
    need(
        tuple(
            a
            for a in DEV
            if a not in ("32B-moe", "32B-ties")
            or arms[a]["pooled"]["retention"]["eos"] >= 0.1
        )
        == ROSTER,
        "reference admission",
    )
    return dict(
        topology={
            a: {
                k: entry(f"evidence/{a}/selection/lm.json")["execution"][k]
                for k in ("gpu", "checkpoint_mount")
            }
            for a in ROSTER
        },
        floors=floors,
        ids=dev_ids,
        baselines={g: entry(f"evidence/3B/selection/{g}.json") for g in PANELS},
        max_error=max(errors),
        inventory=ref | edited,
    )
