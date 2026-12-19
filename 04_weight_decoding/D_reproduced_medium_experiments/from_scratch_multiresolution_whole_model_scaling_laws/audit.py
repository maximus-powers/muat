"""Check all exported weights against the available projected teacher tensors."""

from __future__ import annotations

import json
import sys
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from weight_decoding.from_scratch_model_printer import (
    AntiCopyLineageAuditor,
    PrintedModel,
    Donor,
    RoPEOptimalTransportSynthesizer,
    _orientations,
    _TensorProfile,
    _digest,
)

from anchors import ANCHORS
from charts import restore
from corpus import digest
from metrics import Row, canonical, check, sha


def without(model: Any, lineage: str) -> Row:
    # Each address owns all three SwiGLU factors. Deleting those rows
    # removes exactly the selected lineage under the fixed key/sink policy.
    deleted = {}
    for layer, blocks in enumerate(model.provenance):
        for b in blocks:
            if lineage in b.source_lineages:
                check(b.source_lineages == (lineage,), "Shared address")
                for key in ("gate", "up", "down"):
                    deleted[f"{layer}.atoms.{key}", b.start, b.stop] = True
    data = model.tensors()
    delta = 0.0
    affected = 0
    for key, lo, hi in deleted:
        values = data[key][lo:hi]
        affected += values.numel()
        delta += float(values.double().square().sum())
    removed = {k: v.clone() if ".atoms." in k else v for k, v in data.items()}
    for key, lo, hi in deleted:
        removed[key][lo:hi].zero_()
    return dict(parameters=affected, l2=math.sqrt(delta), sha256=_digest(removed))


def load(root: Path, name: str) -> tuple[Any, Row]:
    folder = root / "models" / name
    config = json.loads((folder / "config.json").read_bytes())
    receipt = json.loads((folder / "print.json").read_bytes())
    for key in ("model.safetensors", "config.json"):
        check(digest(folder / key) == receipt["sha256"][key], "Weight identity")
    state = load_file(str(folder / "model.safetensors"))
    return PrintedModel.from_checkpoint(
        config, {k: v.float().clone() for k, v in state.items()}
    ), receipt


def peaks(model: Any, donors: list[Any]) -> Row:
    """Same comparisons as certify, independent of the ancestry decision."""
    grouped: dict[tuple[int, ...], list[tuple[str, Any]]] = {}
    for key, x in model.tensors().items():
        grouped.setdefault(tuple(x.shape), []).append((key, _TensorProfile(x)))
    scores = {k: 0.0 for k in ("raw_cosine", "aligned_cosine", "gauge_cosine")}
    pairs = {}
    for donor in donors:
        aligned = RoPEOptimalTransportSynthesizer().canonical(donor.model, model)
        for kind, bank in (("raw_cosine", donor.model), ("aligned_cosine", aligned)):
            for source, x in _orientations(bank.tensors()):
                targets = grouped.get(tuple(x.shape))
                if not targets:
                    continue
                profile = _TensorProfile(x)
                for key, candidate in targets:
                    raw, gauge = candidate.compare(profile)
                    for measure, v in ((kind, raw), ("gauge_cosine", gauge)):
                        check(math.isfinite(v), "Nonfinite comparison")
                        if v > scores[measure]:
                            scores[measure] = v
                            pairs[measure] = [donor.lineage, source, key, kind]
    return dict(scores=scores, pairs=pairs)


def projected_teachers(root: Path) -> tuple[list[Row], list[Any]]:
    sources = json.loads((root / "charts/sources.json").read_bytes())
    teachers = []
    for idx, j in zip(ANCHORS, sources, strict=True):
        folder = root / "charts" / str(idx) / "raw"
        check(digest(folder / "model.safetensors") == j["raw"], "Teacher identity")
        teacher = restore(folder)
        teacher = PrintedModel.from_checkpoint(
            teacher.checkpoint_config(),
            {k: v.clone() for k, v in teacher.tensors().items()},
        )
        teachers.append(
            Donor(j["component"], teacher, 0, torch.empty(0), torch.empty(0))
        )
    return sources, teachers


def component_checks(root: Path, inventory: Path) -> None:
    """Test actual Atlas origins separately from the synthetic-target tensor screen."""
    from design import RETRIEVAL

    atlas = json.loads((root / "atlas.json").read_bytes())
    targets = json.loads((root / "conditioning.json").read_bytes())["targets"]
    components = {atlas["candidates"][n]["component"] for n in targets.values()}
    (origin,) = components
    sources, teachers = projected_teachers(root)
    rows = json.loads(inventory.read_bytes())["headers"]
    tuples = sorted({tuple(r["config"]) for r in rows})

    def absent(lineage: str) -> Any:
        raise ValueError("Missing common donor chart for " + lineage)

    results = {}
    for name in ("neural-code", "neural-math", "neural-pareto", *RETRIEVAL):
        model, rec = load(root, name)
        result: Row = dict(
            checkpoint=rec["sha256"]["model.safetensors"],
            component=origin,
            in_teachers=any(a["component"] == origin for a in sources),
            in_operators=origin in model.lineages,
        )
        try:
            result["certificate"] = AntiCopyLineageAuditor().certify(
                model, teachers, origin, tuples, absent
            )
        except ValueError as exc:
            result["rejection"] = str(exc)
        results[name] = result
        print(name, result.get("rejection"), flush=True)
    path = root / "audits" / "components.json"
    if not path.exists():
        with path.open("xb") as f:
            f.write(canonical(results))
    check(path.read_bytes() == canonical(results), "Conflicting component record")


def run(root: Path, name: str, inventory: Path) -> None:
    model, receipt = load(root, name)
    target = receipt["details"].get("blind", {}).get("component", "behavioral-midpoint")
    data = json.loads(inventory.read_bytes())
    tuples = sorted({tuple(r["config"]) for r in data["headers"]})
    sources, teachers = projected_teachers(root)
    # These are the actual raw chart tensors, with no fabricated full models
    # for operator sketches. Keep the auditor's refusal on incomplete inputs.
    result: Row = dict(
        checkpoint=receipt["sha256"]["model.safetensors"],
        inventory=digest(inventory),
        sources=[j["raw"] for j in sources],
    )
    if model.lineages:
        ablations = {k: without(model, k) for k in model.lineages}
        total = sum(v["l2"] for v in ablations.values())
        check(
            total > 0 and all(v["l2"] > 0 for v in ablations.values()), "Zero influence"
        )
        result["block_deletions"] = ablations
        result["shares"] = {k: v["l2"] / total for k, v in ablations.items()}

    def missing(lineage: str) -> Any:
        raise ValueError("Missing common donor chart for " + lineage)

    try:
        result["certificate"] = AntiCopyLineageAuditor().certify(
            model, teachers, target, tuples, missing
        )
    except ValueError as exc:
        result["rejection"] = str(exc)
        result["projected"] = peaks(model, teachers)
    out = root / "audits"
    out.mkdir(exist_ok=True)
    (out / (name + ".json")).write_bytes(canonical(result))
    print(
        name,
        sha(canonical(result)),
        result.get("rejection"),
        {k: v for k, v in result.get("certificate", {}).items() if "cosine" in k},
        flush=True,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        root = Path("/out") if Path("/out").exists() else Path("/study")
        inventory = Path(__file__).with_name("inventory.json")
        if sys.argv[1] == "components":
            component_checks(root, inventory)
        else:
            run(root, sys.argv[1], inventory)
