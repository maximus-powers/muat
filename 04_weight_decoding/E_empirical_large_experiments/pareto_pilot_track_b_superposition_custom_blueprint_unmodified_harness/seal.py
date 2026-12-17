"""Fail-closed admission for a separate authorized confirmation run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from score_frozen import replay, sha, valid_claim


def verify(root: Path, packages: Path, config: Path) -> str:
    replay(root)
    binding = json.loads((root / "scorer_binding.json").read_text())
    for folder, group in [(root, "study"), (packages, "packages")]:
        for name, value in binding[group].items():
            if sha(folder / name) != value:
                raise ValueError("Source drift: " + name)
    if sha(config) != binding["config"]:
        raise ValueError("Configuration drift")
    return sha(root / "scorer_binding.json")


def check_model(cache: Path, manifest: dict[str, Any], key: str) -> Path:
    source = key in manifest["config"]["models"]
    parent = cache / ("sources" if source else "candidates")
    folder = parent / key
    files = manifest["models"][key]
    if parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise ValueError("Model artifact directory missing or linked: " + key)
    names = {p.name for p in folder.iterdir()}
    if source:
        names.discard("checksums.json")
    if not files or set(files) != names:
        raise ValueError("Model artifact inventory mismatch: " + key)
    for name, expected in files.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Model artifact mismatch: {key}/{name}")
    return folder


def check_models(cache: Path, manifest: dict[str, Any]) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cfg = manifest["config"]
    if set(manifest["models"]) != set(cfg["arms"]) | set(cfg["models"]):
        raise ValueError("Incomplete checkpoint set")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(lambda key: check_model(cache, manifest, key), manifest["models"])
        )


def inventory(store: Any, folder: Path) -> dict[str, int]:
    names = {p.name for p in folder.iterdir()} if folder.exists() else set()
    return {
        "claims": store.len(),
        "locks": int("exclusive.lock" in names),
        "outputs": len(names - {"exclusive.lock"}),
    }


def reserve(
    store: Any,
    volume: Any,
    folder: Path,
    binding: str,
    authorization: str,
    owner: str,
    *,
    skip_reload: bool = False,
) -> None:
    """A stale mount never establishes authority, even after an exclusive create."""
    claim = {"binding": binding, "authorization": authorization, "owner": owner}
    if not valid_claim(claim, binding):
        raise PermissionError("Invalid authorization or owner")
    key = "confirmation"
    if any(inventory(store, folder).values()):
        raise FileExistsError("Existing confirmation state")
    if not store.put(key, claim, skip_if_exists=True):
        raise FileExistsError("Previously reserved")
    folder.mkdir(exist_ok=True)
    lock = folder / "exclusive.lock"
    encoded = json.dumps(claim, sort_keys=True, separators=(",", ":")) + "\n"
    with lock.open("x") as stream:
        stream.write(encoded)
    volume.commit()
    volume.reload()
    if (
        skip_reload
        or lock.read_text() != encoded
        or store.get(key) != claim
        or inventory(store, folder) != {"claims": 1, "locks": 1, "outputs": 0}
    ):
        raise PermissionError("Reloaded claim or lock does not match")


def confirmation_prose() -> list[str]:
    import urllib.request

    with urllib.request.urlopen(
        "https://datasets-server.huggingface.co/rows?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=100",
        timeout=60,
    ) as response:
        if response.headers["x-revision"] != "b08601e04326c79dfdd32d625aee71d232d685c3":
            raise ValueError("Prose revision changed")
        docs = [
            e["row"]["text"]
            for e in json.load(response)["rows"]
            if not e["truncated_cells"] and len(e["row"]["text"]) >= 200
        ]
    if len(docs) < 4:
        raise ValueError("Missing prose")
    return docs[:4]


def verify_development(manifest: dict[str, Any]) -> None:
    import math

    import torch
    from behavioral_algebra.lcb_routing import fit_prompt_clusters
    from behavioral_algebra.vertex_champion_and_mink_gate import (
        ClusterVertexChampionField,
    )
    from weight_decoding.gauss_seidel_multisweep_contract import (
        canonicalize_json_payload_for_replay,
    )
    from weight_decoding.superposition_custom_blueprint_compiler import allocation

    cfg = manifest["config"]
    development = manifest["development"]
    loads = development["measure"]["loads"]
    high, low = allocation(loads, cfg["extra_layers"])
    if (
        len(loads) != 28
        or len(development["measure"]["larger_loads"]) != 36
        or set(high) & set(low)
    ):
        raise ValueError("Bad allocation")
    for name in ("compiled", "sequence"):
        row = development[name]
        if (
            row["loads"] != loads
            or len(row["selection"]) != 4
            or not 0 < row["active_peak_bytes"] < 2_000_000_000
            or row["rate"]
            != cfg["rates"][row["selection"].index(max(row["selection"]))]
        ):
            raise ValueError("Bad compilation receipt")
        for decision in row["canaries"]:
            gap = decision["gap"]
            if decision["quarantine"] or not math.isfinite(gap) or gap > 2:
                raise ValueError("Quarantined donor")
    sequence = development["sequence"]
    field = ClusterVertexChampionField(
        fit_prompt_clusters(manifest["banks"]["P_fit"], 2),
        torch.tensor(sequence["bounds"], dtype=torch.float64),
    )
    if field.champions.tolist() != sequence["champions"]:
        raise ValueError("Champion mismatch")
    if (
        sorted(development["sequence"]["champions"]) != [0, 1]
        or canonicalize_json_payload_for_replay(manifest) != manifest
    ):
        raise ValueError("Invalid development freeze")
