"""Detached development and one-use confirmation entry points. Run with Python 3.11."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import modal
from weight_decoding.detached_modal_runner import (  # type: ignore[import-untyped]
    run_detached,
)

if TYPE_CHECKING:
    from cross_family_llm_synthesis.custody import (
        LEDGER,
        VOLUME,
        authorization_digest,
        read_approval,
        register_human_approval,
        require_approval,
    )
else:
    from custody import (
        LEDGER,
        VOLUME,
        authorization_digest,
        read_approval,
        register_human_approval,
        require_approval,
    )
if TYPE_CHECKING:
    from cross_family_llm_synthesis.score_frozen import (
        BINDING,
        HELD,
        approval_record,
        canonical,
        digest,
        require,
        verify,
    )
else:
    from score_frozen import (
        BINDING,
        HELD,
        approval_record,
        canonical,
        digest,
        require,
        verify,
    )

COMMON = Path(__file__).resolve().parent
ROOT = COMMON.parents[2]
PACKAGES = (
    "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
    "03_behavioral_algebra/behavioral-algebra/src",
    "04_weight_decoding/weight-decoding/src",
)


def dependencies() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): digest(p)
        for pkg in PACKAGES
        for p in sorted((ROOT / pkg).rglob("*.py"))
    }


def preflight(study: Path, claims: Any, volume: Any) -> dict[str, int]:
    key = study.name + ":upstream_v1:stage2"
    try:
        entries = [
            e.path for e in volume.listdir("refinement_state/" + key, recursive=True)
        ]
    except (FileNotFoundError, modal.exception.NotFoundError):
        entries = []
    locks = sum(p.endswith("/lock.json") for p in entries)
    state = {
        "claims": int(claims.contains(key)),
        "locks": locks,
        "outputs": len(entries) - locks,
    }
    require(not any(state.values()), "Attempt consumed")
    state["approvals"] = int(read_approval(key) is not None)
    return state


def dispatch(study: Path, *, held: bool) -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "action",
        choices=["preflight", "register-approval", "score"]
        if held
        else ["stock", "edit"],
    )
    parser.add_argument("--binding-sha256")
    options = parser.parse_args()
    approval = (
        authorization_digest(os.environ.get("MUAT_HUMAN_AUTHORIZATION"))
        if held and options.action != "preflight"
        else ""
    )
    volume = modal.Volume.from_name(VOLUME)
    claims = modal.Dict.from_name(LEDGER)
    state = preflight(study, claims, volume)
    print(json.dumps(state))
    if options.action == "preflight":
        return
    slug = study.name
    if held:
        require(
            options.binding_sha256 == digest(study / BINDING)
            and not (study / HELD).exists(),
            "Supply the sealed binding digest",
        )
        manifest = verify(study)
        require(
            manifest["packages"] == dependencies(), "Package changes require review"
        )
        require(
            all(digest(COMMON / k) == v for k, v in manifest["shared"].items()),
            "Runner changed",
        )
        expected = approval_record(
            slug, f"{slug}:upstream_v1:stage2", digest(study / BINDING), approval
        )
        require(
            approval != digest(study / "results/dev_freeze_manifest.json"),
            "Authorization collision",
        )
        if options.action == "register-approval":
            register_human_approval(expected)
            return
        require_approval(expected)
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use Python 3.11 for the serialized worker")
    app = modal.App("muat-upstream-evaluation")
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("openssl")
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "datasets==3.6.0",
            "lm_eval[hf]==0.4.13",
            "accelerate==1.12.0",
            "numpy==2.2.6",
            "scipy==1.15.3",
            "sentencepiece==0.2.1",
        )
        .env(
            {
                "HF_HUB_DISABLE_XET": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
    )
    for pkg in PACKAGES:
        image = image.add_local_dir(
            ROOT / pkg,
            remote_path="/repo/" + pkg,
            ignore=["**/__pycache__/**", "**/*.egg-info/**"],
        )
    image = image.add_local_dir(
        study,
        remote_path="/repo/" + str(study.relative_to(ROOT)),
        ignore=["**/__pycache__/**", ".ruff_cache/**"],
    )
    if study != COMMON:
        image = image.add_local_dir(
            COMMON,
            remote_path="/repo/" + str(COMMON.relative_to(ROOT)),
            ignore=["**/__pycache__/**", ".ruff_cache/**"],
        )

    study_path = str(study.relative_to(ROOT))
    common_path = str(COMMON.relative_to(ROOT))

    @app.function(
        image=image,
        gpu="L4",
        cpu=4.0,
        memory=12288,
        volumes={"/vol": volume},
        secrets=[modal.Secret.from_name("zeno-hf-token")],
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
        timeout=3600,
    )
    def worker(
        paths: tuple[str, ...], name: str, action: str, binding: str | None, run: str
    ) -> dict[str, Any]:
        import json
        import sys
        from pathlib import Path

        location = Path("/repo") / study_path
        sys.path[:0] = [
            str(location),
            "/repo/" + common_path,
            *("/repo/" + p for p in paths),
        ]
        if action == "score":
            result: dict[str, Any] = import_module("custody").confirm(
                location, binding, volume, claims, approval
            )
            return result
        panel = json.loads((location / "results/screen.json").read_bytes())
        stock = None
        if action == "edit":
            stock = import_module("upstream").develop(
                "stock",
                panel,
                Path("/vol/refinement_state/upstream_v1/open") / run,
                volume,
            )
        result = import_module("upstream").develop(
            "stock" if action == "stock" else name,
            panel,
            Path("/vol/refinement_state/upstream_v1/open") / run,
            volume,
            stock,
        )
        if stock is not None:
            result["stock_measurement"] = stock
        return dict(result)

    run = uuid4().hex
    local = ROOT / ".local_agent_state" / slug / run
    result = run_detached(
        app,
        worker,
        local / "call.json",
        PACKAGES,
        slug,
        options.action,
        options.binding_sha256,
        run,
    )
    if held:
        with (study / HELD).open("xb") as out:
            out.write(canonical(result))
        verify(study)
    else:
        (local / "development.json").write_bytes(canonical(result))
