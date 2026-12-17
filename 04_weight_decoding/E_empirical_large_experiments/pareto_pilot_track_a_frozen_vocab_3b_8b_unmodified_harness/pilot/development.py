"""Build development checkpoints in a separate versioned volume subtree."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal
import torch

from .capture import calibration, eligibility
from .compiler import export, fit, means, target
from .custody import RESOURCES, VERSION, A, B, preflight, sha
from .frontier import giant
from .panel import trajectory
from .policy import FRONTIER, MUAT, gap_table, inputs
from .policy import eligibility as matrix_row
from .replay import read, screen_complete
from .templates import TEMPLATES, audit

MODELS = Path(__file__).with_name("models.json")
ARMS = MUAT


def sources(size: str) -> list[str]:
    if size not in ("1.5B", "3B", "7B"):
        raise ValueError("Unknown size")
    names = ["code-" + size, "reason-" + size]
    if size != "3B":
        names.append("math-" + size)
    return names


def download(root: Path, name: str) -> Path:
    from huggingface_hub import snapshot_download

    spec = read(MODELS)[name]
    path = root / "sources" / name
    # Hub download metadata stays outside the immutable model inventory.
    incoming = root / "downloads" / name
    snapshot_download(
        repo_id=spec["repo"],
        revision=spec["revision"],
        local_dir=incoming,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        max_workers=3,
    )
    path.mkdir(parents=True, exist_ok=False)
    for file in incoming.iterdir():
        if file.is_file():
            file.replace(path / file.name)
    if {p.name for p in path.glob("*.safetensors")} != spec["weights"].keys():
        raise ValueError("Incomplete checkpoint")
    for filename, expected in spec["weights"].items():
        if sha(path / filename) != expected:
            raise ValueError("Weight drift")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    if audit(path, tok, spec["revision"]) != read(TEMPLATES)[name]:
        raise ValueError("Tokenizer drift")
    return path


def load(path: Path) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    return model, tok


def build(
    study: str, root: Path, size: str, arm: str, screen_sha: str
) -> dict[str, Any]:
    if arm not in ARMS or study != A:
        raise ValueError(arm)
    roster = inputs(size, arm)
    gaps = gap_table()
    status = matrix_row(roster, gaps)
    details: dict[str, Any] = {"roster": roster, "eligibility": status, "captures": {}}
    donors = []
    specs = read(MODELS)
    shared = read(MODELS.with_name("frontier_hashes.json"))
    from .custody import verify_checkpoint

    for name in roster:
        path = (
            (Path("/giants") / VERSION if name in FRONTIER else root)
            / "captures"
            / (name + ".json")
        )
        digest = sha(path)
        if name in FRONTIER and digest != shared[name]:
            raise ValueError("Shared frontier capture drift")
        record = read(path)
        if (
            record["revision"] != specs[name]["revision"]
            or record["screen"] != screen_sha
            or record["mink"] != gaps[name]
            or {n: v for n, v in record["files"].items() if n.endswith(".safetensors")}
            != specs[name]["weights"]
        ):
            raise ValueError("Capture identity mismatch")
        details["captures"][name] = digest
        donors.append(torch.tensor(record["likelihood"]))
    traces = torch.stack(donors)
    if (
        traces.shape != (len(roster), 320)
        or not traces.isfinite().all()
        or (traces > 0).any()
    ):
        raise ValueError("Invalid likelihoods")
    if arm in ("same_size_champion", "r1_only"):
        details["champion"] = roster[0]
        wanted = traces[0, :256]
    else:
        pool = traces[:-2] if arm == "compiled" else traces
        if arm != "global_convex":
            details["champion"] = roster[int(pool[:, 256:].mean(1).argmax())]
        if arm == "compiled":
            wanted = target(pool, traces[-2], traces[-1], arm)
        elif arm == "global_convex":
            wanted = pool[:, :256].mean(0)
        else:
            wanted = pool[pool[:, 256:].mean(1).argmax(), :256]
    base = read(root / "captures" / (size + ".json"))
    verify_checkpoint(root / "sources" / size, base["files"])
    model, tok = load(root / "sources" / size)
    candidate = fit(model, tok, wanted, blueprint=False)
    dest = root / "candidates" / size / arm
    details["parameters"] = export(candidate, tok, dest)
    details["files"] = {f.name: sha(f) for f in dest.iterdir()}
    ppl, metrics = calibration(candidate, tok)
    from behavioral_algebra.pareto import NaturalStopMetrics

    from .capture import admitted

    details["guard_pass"] = admitted(
        (base["ppl"], NaturalStopMetrics(**base["rollouts"])), (ppl, metrics)
    )
    return dict(details, ppl=ppl, rollouts=asdict(metrics))


def worker(
    study: str,
    name: str,
    arm: str,
    report: dict[str, Any],
    twins: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    import hashlib

    from pilot.custody import canonical

    from .canaries import verify

    screen_complete(report)
    verify(twins)
    if any(preflight(study).values()):
        raise PermissionError("Custody changed")
    started = time.monotonic()
    torch.manual_seed(41017)
    vol = modal.Volume.from_name(RESOURCES[study][0], create_if_missing=False)
    vol.reload()
    root = Path("/cache") / VERSION
    fingerprint = hashlib.sha256(canonical(report)).hexdigest()
    out = (
        root
        / ("captures" if not arm else "builds")
        / (name + ("-" + arm if arm else "") + ".json")
    )
    if out.exists():
        raise FileExistsError(out)
    data: dict[str, Any] = {}
    if arm:
        data = build(study, root, name, arm, fingerprint)
    else:
        path = download(root, name)
        if name in ("32B", "72B", "r1-32B"):
            logp, data["peak_bytes"], data["mink"] = giant(path, name, twins)
            data["likelihood"] = logp.tolist()
        else:
            data["files"] = {f.name: sha(f) for f in path.iterdir()}
            model, tok = load(path)
            if "-" in name:
                data["mink"] = eligibility(name, model, tok, twins)
                data["likelihood"] = means(
                    model, tok, [trajectory(i) for i in range(320)]
                ).tolist()
            else:
                ppl, metrics = calibration(model, tok)
                data.update(
                    ppl=ppl,
                    rollouts=asdict(metrics),
                    parameters=sum(p.numel() for p in model.parameters()),
                )
    data.update(
        revision=read(MODELS)[name]["revision"],
        screen=fingerprint,
        gpu_seconds=time.monotonic() - started,
        call_id=modal.current_function_call_id(),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)
    vol.commit()
    return data


def compile_worker(size: str, arm: str, report: dict[str, Any]) -> dict[str, Any]:
    import hashlib

    from .custody import canonical

    screen_complete(report)
    if any(preflight(A).values()):
        raise PermissionError("Custody changed")
    vol = modal.Volume.from_name(RESOURCES[A][0])
    vol.reload()
    modal.Volume.from_name(RESOURCES[B][0]).reload()
    root = Path("/cache") / VERSION
    out = root / "builds" / f"{size}-{arm}.json"
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(41017)
    started = time.monotonic()
    fingerprint = hashlib.sha256(canonical(report)).hexdigest()
    data = build(A, root, size, arm, fingerprint)
    data.update(
        screen=fingerprint,
        revision=read(MODELS)[size]["revision"],
        call_id=modal.current_function_call_id(),
        gpu_seconds=time.monotonic() - started,
    )
    with out.open("xb") as f:
        f.write(canonical(data))
    vol.commit()
    return data


def recover_trace(name: str, report: dict[str, Any]) -> dict[str, Any]:
    """Complete a screened source whose previous capture stopped before fitting."""
    import hashlib

    from .custody import canonical

    screen_complete(report)
    if name not in {"code-3B", "code-7B", "reason-7B"} or any(preflight(A).values()):
        raise PermissionError("Expected a screened local donor and empty custody")
    volume = modal.Volume.from_name(RESOURCES[A][0])
    volume.reload()
    root = Path("/cache") / VERSION
    path = root / "sources" / name
    out = root / "captures" / (name + ".json")
    if out.exists():
        raise FileExistsError(out)
    spec = read(MODELS)[name]
    files = {p.name: sha(p) for p in path.iterdir()}
    if {k: v for k, v in files.items() if k.endswith(".safetensors")} != spec[
        "weights"
    ]:
        raise ValueError("Weights changed")
    model, tok = load(path)
    if audit(path, tok, spec["revision"]) != read(TEMPLATES)[name]:
        raise ValueError("Source identity drift")
    record = read(MODELS.with_name("quarantine.json"))[name]
    result = {
        "files": files,
        "revision": spec["revision"],
        "screen": hashlib.sha256(canonical(report)).hexdigest(),
        "mink": record["mink"],
        "screen_call_id": record["call_id"],
        "call_id": modal.current_function_call_id(),
        "likelihood": means(model, tok, [trajectory(i) for i in range(320)]).tolist(),
    }
    with out.open("xb") as f:
        f.write(canonical(result))
    volume.commit()
    return result


def launch_models(study: Path, canaries: Path) -> None:
    from .canaries import verify

    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    verify(read(canaries))
    if study.name != A or any(preflight(A).values()):
        raise PermissionError("Invalid custody")
    from .schedule import compile_missing

    compile_missing(study)
