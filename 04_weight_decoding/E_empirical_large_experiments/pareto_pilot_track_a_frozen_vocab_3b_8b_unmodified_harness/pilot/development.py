"""Build development checkpoints in a separate versioned volume subtree."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal
import torch
from weight_decoding.detached_modal_runner import run_detached

from .capture import calibration, eligibility
from .compiler import export, fit, means, target
from .custody import RESOURCES, VERSION, A, B, preflight, sha
from .dispatch import image
from .frontier import giant
from .panel import trajectory
from .replay import read, screen_complete
from .templates import TEMPLATES, audit

MODELS = Path(__file__).with_name("models.json")
ARMS = ("compiled", "champion", "global_convex")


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
    if arm not in (*ARMS, "same_size_champion"):
        raise ValueError(arm)
    from .harness import TASKS

    quarantine = read(Path(__file__).with_name("quarantine.json"))
    for excluded in quarantine.values():
        if set(excluded["mink"]) != TASKS or not any(
            value > 2 for value in excluded["mink"].values()
        ):
            raise ValueError("Unverified quarantine")
    eligible = [name for name in sources(size) if name not in quarantine]
    if not eligible:
        raise ValueError("No eligible donor")
    roster = (
        eligible if arm == "same_size_champion" else [*eligible, "r1-32B", "32B", "72B"]
    )
    if set(roster) & quarantine.keys():
        raise ValueError("Quarantined frontier donor")
    donors = []
    for name in roster:
        record = read(root / "captures" / (name + ".json"))
        if (
            set(record["mink"]) != TASKS
            or any(not -float("inf") < gap <= 2 for gap in record["mink"].values())
            or record["screen"] != screen_sha
            or record["revision"] != read(MODELS)[name]["revision"]
        ):
            raise ValueError("Capture identity mismatch")
        donors.append(torch.tensor(record["likelihood"]))
    if arm == "same_size_champion":
        traces = torch.stack(donors)
        if traces.shape != (len(eligible), 320) or not traces.isfinite().all():
            raise ValueError("Incomplete local donor traces")
        best = int(traces[:, 256:].mean(1).argmax())
        wanted = traces[best, :256]
    else:
        wanted = target(torch.stack(donors[:-2]), donors[-2], donors[-1], arm)
    model, tok = load(root / "sources" / size)
    details: dict[str, Any] = {"roster": roster}
    if arm == "same_size_champion":
        details["champion"] = eligible[best]
    if study == B:
        from blueprint import grow

        model, details["loads"] = grow(model, tok)
        details["active_intermediate_sizes"] = model.config.active_intermediate_sizes
    candidate = fit(model, tok, wanted, blueprint=study == B)
    dest = root / "candidates" / size / arm
    details["parameters"] = export(candidate, tok, dest)
    details["files"] = {f.name: sha(f) for f in dest.iterdir()}
    ppl, metrics = calibration(candidate, tok)
    from behavioral_algebra.pareto import NaturalStopMetrics

    from .capture import admitted

    base = read(root / "captures" / (size + ".json"))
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


def launch_models(study: Path, canaries: Path) -> None:
    from .harness import TASKS

    report = read(study / "results" / "prompt_screen.json")
    screen_complete(report)
    from .canaries import verify

    twins = read(canaries)
    verify(twins)
    if set(twins) != TASKS or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or any(not isinstance(s, str) or not s.strip() for s in pair)
        or pair[0] == pair[1]
        for pair in twins.values()
    ):
        raise ValueError("Incomplete Min-K canaries")
    if any(preflight(study.name).values()):
        raise PermissionError("Non-empty custody namespace")
    sizes = ("3B", "7B") if study.name == A else ("1.5B",)
    app = modal.App("pareto-development")
    vol = modal.Volume.from_name(RESOURCES[study.name][0], create_if_missing=False)
    im = image(study)
    if study.name == B:
        im = im.add_local_file(study / "blueprint.py", "/opt/packages/blueprint.py")
    fn = app.function(
        image=im,
        cpu=4,
        memory=65536,
        gpu="L4",
        volumes={"/cache": vol},
        secrets=[modal.Secret.from_name("zeno-hf-token")],
        timeout=86400,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
        include_source=False,
    )(worker)
    names = [
        "1.5B",
        "3B",
        "7B",
        *(n for size in sizes for n in sources(size)),
        "32B",
        "72B",
        "r1-32B",
    ]
    handles = study.parents[2] / ".local_agent_state" / study.name / VERSION
    for name, arm in [(n, "") for n in names] + [
        (size, a) for size in sizes for a in ARMS
    ]:
        handle = handles / (name + "_" + arm + ".json")
        if handle.exists():
            raise FileExistsError("Resolve the existing detached call before dispatch")
        result: dict[str, Any] = run_detached(
            app, fn, handle, study.name, name, arm, report, twins
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
