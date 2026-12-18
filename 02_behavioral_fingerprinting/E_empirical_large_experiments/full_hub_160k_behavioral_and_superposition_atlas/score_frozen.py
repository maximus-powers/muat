"""Replay the registered decision rule with only the standard library."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path

from metrics import Row, canonical, compare, require, sha, smoke

ROOT = Path(__file__).resolve().parent
SCOPE = "full_hub_160k_behavioral_and_superposition_atlas_stage2"
LOCKED = "4037f9e538876e30a2a8e84ab3cfb0f9c513bf1c86831a30f631157804cee226"
SCORER = (
    "score_frozen.py",
    "metrics.py",
    "confirmation.py",
    "custody.py",
    "PROTOCOL.md",
    "ANALYSIS_PLAN.md",
    "packages.json",
    "smoke.json",
    "isolation.py",
)
VERSIONS = {
    k: "1.0.0"
    for k in ("behavioral-fingerprinting", "behavioral-algebra", "weight-decoding")
}


def checksum(path: Path) -> str:
    require(
        path.is_file() and not path.is_symlink(),
        f"missing or indirect file {path.name}",
    )
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path: Path) -> Row:
    raw = path.read_bytes()
    obj = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    if not isinstance(obj, dict):
        raise ValueError("expected object")
    return obj


def checked(root: Path, name: str) -> Path:
    p = Path(name)
    require(
        not p.is_absolute() and ".." not in p.parts and p.as_posix() == name,
        "invalid path",
    )
    target = root / p
    require(target.resolve() == root.resolve() / p, "indirect path")
    return target


def sums(root: Path) -> dict[str, str]:
    result = {}
    source = checked(root, "SHA256SUMS")
    for text in source.read_text().splitlines():
        digest, name = text.split("  ", 1)
        require(
            name not in result and checksum(checked(root, name)) == digest,
            "checksum mismatch " + name,
        )
        result[name] = digest
    require(
        source.read_bytes()
        == "".join(f"{v}  {k}\n" for k, v in sorted(result.items())).encode(),
        "checksum encoding",
    )
    return result


def audit(binding: Row) -> Row:
    return dict(binding=binding, independent=True, preclaim=True, verdict="pass")


def receipt(common: Row, cases: Row, binding: Row, execution: str) -> Row:
    return dict(
        binding=binding, execution=execution, cases=cases, report=compare(common, cases)
    )


def verify_export(root: Path, common: Row, binding: Row, expected: str) -> str:
    path = root / "heldout.json"
    commitment = root / "heldout.sha256"
    if not path.exists() and not commitment.exists():
        return "sealed"
    require(
        not commitment.is_symlink()
        and commitment.is_file()
        and commitment.read_bytes() == (checksum(path) + "  heldout.json\n").encode(),
        "export digest",
    )
    data = read(path)
    require(sha(canonical(data["cases"])) == expected, "unbound cases")
    run = data["execution"]
    require(isinstance(run, str) and bool(run.strip()), "missing execution")
    replay = receipt(common, data["cases"], binding, run)
    require(canonical(replay) == path.read_bytes(), "export replay mismatch")
    return "replayed"


def screening(path: Path, suites: list[str]) -> dict[str, int]:
    audit_data = read(path)
    result = {}

    def mink(tokens: list[float]) -> float:
        require(
            bool(tokens) and all(math.isfinite(t) and t <= 0 for t in tokens),
            "log probability",
        )
        n = max(1, len(tokens) // 5)
        return math.fsum(sorted(tokens)[:n]) / n

    for k, pairs in audit_data["token_scores"].items():
        mask = 0
        require(set(pairs) == set(suites), "incomplete screen")
        for i, suite in enumerate(suites):
            original, twin = pairs[suite]
            gap = mink(original) - mink(twin)
            report = audit_data["reports"][suite]
            syntax = report["ast_overlap_count"] == 0
            tokens = all(
                report[x] == 0
                for x in (
                    "exact_overlap_count",
                    "ngram_overlap_count",
                    "verbatim50_overlap_count",
                )
            )
            require(
                audit_data["evidence"][k][suite]
                == dict(
                    mink_gap=gap,
                    ast_clean=syntax,
                    token_clean=tokens,
                    provenance="direct",
                ),
                "screen replay",
            )
            if tokens and syntax and gap <= 2.0:
                mask |= 1 << i
        result[k] = mask
    return result


def replay_mask(
    suites: list[str],
    direct: dict[str, int],
    parents: dict[str, list[str]],
    aliases: dict[str, str],
    masks: dict[str, set[str]],
) -> None:
    full = (1 << len(suites)) - 1
    graph: dict[str, set[str]] = {}
    scores: dict[str, int] = {}
    for k, links in parents.items():
        key = aliases.get(k, k)
        scores[key] = scores.get(key, full) & direct.get(k, 0)
        group = graph.setdefault(key, set())
        group.update(aliases.get(p, p) for p in links)
        group.discard(key)
    for name in TopologicalSorter(graph).static_order():
        for parent in graph.get(name, ()):
            scores[name] &= scores.get(parent, 0)
    for name in parents:
        expected = scores[aliases.get(name, name)]
        actual = sum(1 << suites.index(s) for s in masks.get(name, ()))
        require(expected == actual, "eligibility propagation")


def verify_index(
    root: Path, summary: Row, common: Row, cases: Row
) -> dict[str, list[str]]:
    keys: dict[str, str] = {}
    identities: dict[str, str] = {}
    tiers: Counter[str] = Counter()
    families: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    clean: Counter[str] = Counter()
    masks: dict[str, set[str]] = {}
    aliases: dict[str, str] = {}
    parents: dict[str, list[str]] = {}
    owners: dict[str, str] = {}
    live = read(root / "live.json")
    panel = read(root / "panels.json")
    require(
        panel["seed"] == summary["seed"]
        and len(set(panel["indices"])) == len(panel["indices"]) == 256
        and set(panel["indices"]) <= set(range(288)),
        "panel",
    )
    spectra = read(root / "spectra.json.gz")
    require(set(spectra) == set(live) and len(live) == summary["live"], "live spectra")
    for key, charts in spectra.items():
        require(sorted(charts) == live[key]["charts"], "spectrum chart mismatch")
        for spectrum in charts.values():
            values = spectrum["singular_values"]
            require(
                0 < len(values) <= 256
                and all(math.isfinite(x) and x >= 0 for x in values)
                and values == sorted(values, reverse=True)
                and values[0] > 0,
                "singular values",
            )
            total = math.fsum(values)
            rank = math.exp(
                -math.fsum(x / total * math.log(x / total) for x in values if x > 0)
            )
            require(
                math.isclose(rank, spectrum["effective_rank"], rel_tol=1e-10)
                and math.isclose(256 / rank, spectrum["load"], rel_tol=1e-10),
                "spectrum rank",
            )
    pins = read(root / "pins.json.gz")
    methods = read(root / "screen.json.gz")["methods"]
    direct = screening(root / "screen.json.gz", common["suites"])
    require(
        len(direct) == summary["direct_screens"] and set(direct) == set(methods),
        "screened count",
    )
    require(set(direct) <= set(live), "non-live evidence")
    for i in range(0, 160000, 40000):
        with gzip.open(root / f"catalog_{i:06}.jsonl.gz", "rb") as f:
            for raw in f:
                row = json.loads(raw)
                k = row["repo"].lower()
                require(
                    k not in keys
                    and bool(re.fullmatch("[a-f0-9]{40}", row["revision"]))
                    and bool(re.fullmatch("[a-f0-9]{64}", row["lfs_oid"]))
                    and row["parameters"] > 0,
                    "invalid checkpoint",
                )
                s = row["split"]
                require(s in ("fit", "val", "heldout"), "split label")
                keys[k] = s
                owner = owners.setdefault(row["lfs_oid"], k)
                if owner != k:
                    aliases[k] = owner
                parents[k] = row["edges"]
                require(row["clone_alias_of"] == aliases.get(k), "alias mismatch")
                require(
                    (k in live) == (row["measurement_tier"] == "live_gpu_forward"),
                    "live tier mismatch",
                )
                if "shards" in row:
                    parts = row["shards"]
                    oid = (
                        next(iter(parts.values()))
                        if len(parts) == 1
                        else sha(canonical(sorted(parts.values())).rstrip(b"\n"))
                    )
                    require(
                        set(parts) == set(row["files"]) and row["lfs_oid"] == oid,
                        "weight set",
                    )
                else:
                    require(
                        row["header"]["oid"] == row["lfs_oid"]
                        and len(row["files"]) == 1,
                        "range identity",
                    )
                if k in live:
                    pin = pins[row["repo"].replace("/", "__") + ".json"]
                    require(
                        sha(canonical(pin).rstrip(b"\n")) == live[k]["pin"]
                        and row["lfs_oid"] == pin["lfs_oid"]
                        and live[k]["trust_remote_code"] is False
                        and live[k]["shards"] == len(row["files"])
                        and live[k]["gpu"].startswith("NVIDIA "),
                        "live pin",
                    )
                    require(
                        row["revision"] == live[k]["revision"]
                        and live[k]["weights_retained"] == 0,
                        "live provenance",
                    )
                for item in (
                    k,
                    *row["edges"],
                    row["component"],
                    "oid:" + row["lfs_oid"],
                ):
                    require(identities.setdefault(item, s) == s, "crossing lineage")
                tiers[row["measurement_tier"]] += 1
                splits[s] += 1
                families[row["family"]] += 1
                if row["eligible"]:
                    clean.update(row["eligible"])
                    masks[k] = set(row["eligible"])
    require(
        len(keys) == summary["rows"] == 160000
        and dict(tiers) == summary["tiers"]
        and dict(families) == summary["modalities"]
        and dict(splits) == summary["split"],
        "population totals",
    )
    require(
        len(families) == 6
        and len(common["suites"]) == 15
        and {s: clean[s] for s in common["suites"]} == summary["eligible"],
        "eligibility totals",
    )
    require(
        all(keys[k] == "fit" for k in common["fit"])
        and all(keys[k] == "val" for k in cases),
        "analysis split",
    )
    require(
        96 <= tiers["live_gpu_forward"] <= 160
        and len(common["donors"]) == summary["clean_donors"] >= 36,
        "evidence size",
    )
    require(
        set(tiers)
        <= {
            "live_gpu_forward",
            "cached_lora_hotswap",
            "clone_alias_exact",
            "nf4_parent_surrogate",
            "header_spectral_chart",
        },
        "unsupported tier",
    )
    require(
        len(aliases) == summary["aliases"]
        and sum(map(len, parents.values())) == summary["parent_edges"],
        "ancestry counts",
    )
    replay_mask(common["suites"], direct, parents, aliases, masks)
    anchors: dict[str, Counter[str]] = {s: Counter() for s in splits}
    for k, entry in live.items():
        if len(entry["charts"]) > 1:
            anchors[keys[k]].update(entry["charts"])
    require(
        anchors == summary["anchors"]
        and all(set(counts) == set(families) for counts in anchors.values()),
        "anchor coverage",
    )
    require(
        set(common["fit"])
        == {k for k, v in live.items() if keys[k] == "fit" and len(v["charts"]) > 1},
        "fit anchor set",
    )
    require(
        set(cases)
        == {k for k, v in live.items() if keys[k] == "val" and len(v["charts"]) > 1},
        "validation anchor set",
    )
    require(
        set(read(root / "extension.json")["fit"])
        == {k for k in live if keys[k] == "fit"},
        "extension leakage",
    )
    require(
        read(root / "clean_donors_manifest.json")["donors"] == common["donors"],
        "donor export",
    )
    for name, row in common["donors"].items():
        require(
            keys[name] == "fit"
            and methods[name] == "next_token"
            and set(row["quality"]) == masks[name],
            "unverified donor",
        )
    require(
        set(common["donors"])
        == {k for k in masks if keys[k] == "fit" and methods[k] == "next_token"},
        "missing donor",
    )
    return {
        k: v["charts"]
        for k, v in live.items()
        if keys[k] == "heldout" and len(v["charts"]) > 1
    }


def verify(root: Path = ROOT) -> tuple[Row, Row, str]:
    hashes = sums(root)
    packages = read(root / "packages.json")
    require(
        len(packages["files"]) == 111
        and packages["versions"] == VERSIONS
        and sha(canonical(packages["files"])) == packages["digest"] == LOCKED,
        "package drift",
    )
    dev = read(root / "dev_freeze_manifest.json")
    require(
        dev["scope"] == SCOPE
        and dev["packages"] == LOCKED
        and dev["status"] == "frozen"
        and dev["custody"] == [0] * 5,
        "freeze status",
    )
    require(
        set(hashes)
        == set(dev["files"]) | {"dev_freeze_manifest.json", "scorer_binding.json"}
        and all(hashes[k] == v for k, v in dev["files"].items()),
        "incomplete checksums",
    )
    binding = dict(
        scope=SCOPE,
        freeze=hashes["dev_freeze_manifest.json"],
        scorer=hashes["scorer_binding.json"],
    )
    require(
        read(root / "scorer_binding.json")
        == dict(
            scope=SCOPE, freeze=binding["freeze"], files={n: hashes[n] for n in SCORER}
        ),
        "scorer binding",
    )
    trial = read(root / "smoke.json")
    require(
        trial["block_network"] is True
        and trial["code_sha256"] == hashes["metrics.py"]
        and trial["gpu"] == "NVIDIA L40S"
        and trial["network_failure"]
        in {"gaierror", "TimeoutError", "OSError", "ConnectionRefusedError"}
        and trial["items"] == 1
        and trial["sha256"] == smoke()["sha256"],
        "isolated smoke",
    )
    manifest = read(root / "manifest.json")
    for name, value in manifest["artifacts"].items():
        if name in hashes:
            require(hashes[name] == value, "remote binding")
    data = read(root / "development.json.gz")
    reserved = verify_index(root, manifest["summary"], data["common"], data["cases"])
    require(len(reserved) == manifest["summary"]["reserved_bridges"], "reserved count")
    require(
        canonical(compare(data["common"], data["cases"]))
        == (root / "validation.json").read_bytes(),
        "development replay",
    )
    status = verify_export(root, data["common"], binding, dev["cases_sha256"])
    if status == "replayed":
        cases = read(root / "heldout.json")["cases"]
        require(
            {k: sorted(v) for k, v in cases.items()} == reserved, "reserved anchor set"
        )
    return dev, binding, status


if __name__ == "__main__":
    dev, binding, status = verify()
    print(
        json.dumps(
            dict(packages=LOCKED, validation="replayed", heldout=status, **binding),
            sort_keys=True,
        )
    )
