"""Single-use publication and call recovery, including a synthetic-only exercise."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from weight_decoding import resilient_stage2_custody as custody

from score_frozen import (
    DIRECTIVE,
    GROUPS,
    SCOPE,
    STUDY,
    TASKS,
    canonical,
    inspect,
    plan,
    replay,
    require,
    sha,
    verified,
)

# Historical reservation metadata only. Never open a worker result or an export.
ORIGINAL_CLAIM = "0a2659ca356520831a61d6d828d120e46c2bc5f28e89b174ea74d4cd582cee4b"
ORIGINAL_PLAN = "bcb1858d7f12b145024b400d032164f8944c021b779ed031cf779ff668ecfb8d"


def check_custody(cache: Path, *, sealed: bool) -> str:
    """Verify the original reservation separately from the active ledger."""
    from uuid import UUID

    from score_frozen import FROZEN_PATH, SPOOL, file_sha

    original = cache / "stage1/frozen"
    require(not original.is_symlink(), "Linked original freeze")
    historical = {
        "tokens": sha(UUID(DIRECTIVE).bytes),
        "bindings": sha((STUDY + "_stage2").encode()),
        "claims": ORIGINAL_CLAIM,
    }
    history = "0/0/0/0/0"
    if original.exists() or any((cache / k).exists() for k in historical):
        for folder, name in historical.items():
            path = cache / folder
            require(
                not path.is_symlink()
                and path.is_dir()
                and {p.name for p in path.iterdir()} == {name},
                "Unexpected historical " + folder,
            )
            suffix = "/plan.json" if folder == "claims" else ""
            require(
                file_sha(cache, folder + "/" + name + suffix) == ORIGINAL_PLAN,
                "Historical reservation drift",
            )
        require(
            original.is_dir()
            and not (original / "heldout").is_symlink()
            and not (original / "heldout/commitment.sha256").exists()
            and not (original / "heldout/commitment.sha256").is_symlink(),
            "Unexpected historical commitment",
        )
        history = "1/1/1/1/0"
    spool = cache / SPOOL
    study = cache / FROZEN_PATH
    require(
        not (cache / "stage1").is_symlink()
        and not study.is_symlink()
        and not spool.is_symlink(),
        "Linked custody directory",
    )
    if sealed:
        output = study / "heldout"
        require(
            (not spool.exists() or (spool.is_dir() and not any(spool.iterdir())))
            and not output.exists()
            and not output.is_symlink(),
            "Active custody is not empty",
        )
        return f"Tokens/bindings/claims/plans/commitments: v1 {history}, v2 0/0/0/0/0."
    return f"Historical custody: {history}."


def commit(volume: custody.Volume, root: Path, path: str, body: bytes) -> None:
    try:
        custody.publish_exclusive(root, Path(path), body)
    except FileExistsError:
        if verified(root, path) != body:
            raise ValueError("Conflicting immutable record") from None
    volume.commit()


def authorize(
    study: Path, token: str, audit: Path, *, synthetic: bool
) -> tuple[custody.Authorization, bytes]:
    manifest, hashes = inspect(study, synthetic=synthetic)
    if synthetic and not (study / "SYNTHETIC").is_file():
        raise ValueError("Synthetic exercise requires its fixture")
    if not synthetic and (
        manifest.get("status") != "complete"
        or audit != Path("/referee")
        or (study / "SYNTHETIC").exists()
    ):
        raise PermissionError("Independent audit and complete study required")
    body = verified(audit, "audit.json")
    proof = json.loads(body)
    if body != canonical(proof) or proof != {
        "scope": SCOPE,
        "status": "independent-pass",
        "binding": hashes,
        "synthetic": synthetic,
    }:
        raise PermissionError("Audit does not cover this freeze")
    binding = custody.Binding(SCOPE, **hashes)
    expected = f"human:{DIRECTIVE}:{SCOPE}"
    authorization = custody.Authorization(SCOPE, sha(expected.encode()), binding)
    authorization.validate(token, SCOPE, binding)
    return authorization, canonical({**proof, "audit_sha256": sha(body)})


def from_id(call_id: str) -> Any:
    import modal

    return modal.FunctionCall.from_id(call_id).hydrate()


def coordinate(
    study: Path,
    spool: Path,
    volume: custody.Volume,
    token: str,
    audit: Path,
    spawn: Callable[[str], Any],
    reattach: Callable[[str], Any],
    *,
    synthetic: bool = False,
    prepare: Callable[[], None],
) -> str:
    permission, claim = authorize(study, token, audit, synthetic=synthetic)
    manifest, _ = inspect(study, synthetic=synthetic)
    names = plan(manifest["arms"])
    if (study / "heldout").is_symlink():
        raise ValueError("Invalid export directory")
    if (study / "heldout" / "commitment.sha256").exists():
        return replay(study, synthetic=synthetic)
    prepare()
    ledger = custody.CoordinatorLedger(spool, volume)
    identity = sha(claim)
    results = ledger.coordinate(
        claim_sha256=identity,
        execution_id=identity,
        scope=SCOPE,
        binding=permission.binding,
        token=token,
        approval=permission,
        workers=names,
        spawn=spawn,
        from_id=reattach,
    )
    rows = {}
    for key, result in zip(names, results, strict=True):
        if result["worker"] != key or result["claim"] != identity:
            raise ValueError("Wrong worker result")
        rows[key] = result["scores"]
    measurements = canonical(rows)
    for name, data in (
        ("claim.json", claim),
        ("scores.json", measurements),
        ("commitment.sha256", (sha(claim + measurements) + "\n").encode()),
    ):
        commit(volume, study, "heldout/" + name, data)
    volume.reload()
    return replay(study, synthetic=synthetic)


def copy_export(
    root: Path,
    destination: Path,
    fetch: Callable[[str], bytes],
    *,
    synthetic: bool = False,
) -> str:
    """Copy only authenticated study files and the completed confirmation."""
    manifest, binding = inspect(root, synthetic=synthetic)
    with TemporaryDirectory(dir=destination.parent) as directory:
        tmp = Path(directory)
        for name in [
            *manifest["files"],
            "dev_freeze_manifest.json",
            "scorer_binding.json",
            "SHA256SUMS",
        ]:
            path = tmp / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(verified(root, name))
        (tmp / "heldout").mkdir()
        for name in ("claim.json", "scores.json", "commitment.sha256"):
            (tmp / "heldout" / name).write_bytes(fetch(name))
        require(inspect(tmp, synthetic=synthetic)[1] == binding, "Different freeze")
        message = replay(tmp, synthetic=synthetic)
        shutil.copytree(tmp, destination)
        return message


def fixture(study: Path, audit: Path, volume: custody.Volume) -> None:
    script = Path(__file__).with_name("score_frozen.py").read_bytes()
    manifest = {
        "study": STUDY,
        "synthetic": True,
        "stage2": "sealed",
        "arms": ["fixture"],
        "panels": {t: {"open": [0], "heldout": [1, 2]} for t in TASKS},
        "files": {"score_frozen.py": sha(script), "SYNTHETIC": sha(b"exercise\n")},
    }
    raw = canonical(manifest)
    binding = canonical(
        {
            "study": STUDY,
            "scope": SCOPE,
            "manifest": sha(raw),
            "scorer": sha(script),
            "workers": list(plan(["fixture"])),
        }
    )
    data = {
        "score_frozen.py": script,
        "SYNTHETIC": b"exercise\n",
        "dev_freeze_manifest.json": raw,
        "scorer_binding.json": binding,
    }
    data["SHA256SUMS"] = "".join(
        f"{sha(data[k])}  {k}\n" for k in sorted(data)
    ).encode()
    for key, payload in data.items():
        commit(volume, study, key, payload)
    proof = {
        "scope": SCOPE,
        "status": "independent-pass",
        "binding": {
            "freeze_manifest_sha256": sha(raw),
            "scorer_binding_sha256": sha(binding),
        },
        "synthetic": True,
    }
    commit(volume, audit, "audit.json", canonical(proof))


def synthetic_result(key: str, identity: str) -> dict[str, Any]:
    if key not in plan(["fixture"]):
        raise ValueError("Synthetic workers only")
    group = key.split("/")[1]
    scores: dict[str, Any] = {}
    for task in GROUPS[group]:
        if group == "plus":
            scores[task] = {"1": ["pass", "pass"], "2": ["pass", "timeout"]}
        elif group == "hard":
            scores[task] = {"1": ["pass"], "2": ["fail"]}
        else:
            scores[task] = {
                str(i): i % 2 for i in (range(64) if task == "G_heldout" else (1, 2))
            }
    return {"worker": key, "claim": identity, "scores": scores}


def exercise(
    root: Path, volume: custody.Volume, worker: Any, reattach: Callable[[str], Any]
) -> list[str]:
    study = root / "export"
    audit = root / "review"
    study.mkdir(exist_ok=True)
    audit.mkdir(exist_ok=True)
    fixture(study, audit, volume)
    script = [sys.executable, "-S", "score_frozen.py"]
    before = subprocess.check_output(script, cwd=study, text=True).strip()
    token = f"human:{DIRECTIVE}:{SCOPE}"
    _, claim = authorize(study, token, audit, synthetic=True)

    def launch(key: str) -> Any:
        return worker.spawn(key, sha(claim))

    def reject(key: str) -> Any:
        raise AssertionError("Unexpected respawn")

    def interrupted(key: str) -> Any:
        handle = launch(key)

        class Interrupted:
            object_id = handle.object_id

            def get(self) -> Any:
                raise InterruptedError("simulated loss after dispatch")

        return Interrupted()

    def fault() -> None:
        raise ConnectionError("Synthetic download fault")

    try:
        coordinate(
            study,
            root,
            volume,
            token,
            audit,
            reject,
            reattach,
            synthetic=True,
            prepare=fault,
        )
    except ConnectionError:
        volume.reload()
        if any(
            (root / p).exists()
            for p in ("tokens", "bindings", "claims", "export/heldout")
        ):
            raise AssertionError("Preflight consumed custody") from None
    else:
        raise AssertionError("Preparation did not precede reservation")

    def ready() -> None:
        inspect(study, synthetic=True)

    try:
        coordinate(
            study,
            root,
            volume,
            token,
            audit,
            interrupted,
            reattach,
            synthetic=True,
            prepare=ready,
        )
    except InterruptedError:
        pass
    else:
        raise AssertionError("Interruption was not exercised")
    coordinate(
        study,
        root,
        volume,
        token,
        audit,
        reject,
        reattach,
        synthetic=True,
        prepare=ready,
    )
    after = subprocess.check_output(script, cwd=study, text=True).strip()
    try:
        custody.publish_exclusive(
            root, Path("export/heldout/scores.json"), b"replacement"
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("Exclusive write failed")
    with TemporaryDirectory() as temp:
        copy = Path(temp) / "replay"
        copied = copy_export(
            study, copy, lambda name: verified(study, "heldout/" + name), synthetic=True
        )
        if (
            copied != after
            or subprocess.check_output(script, cwd=copy, text=True).strip() != after
        ):
            raise AssertionError("Export replay changed")
        (copy / "heldout" / "scores.json").write_bytes(b"{}")
        if (
            subprocess.run(
                script, check=False, cwd=copy, capture_output=True
            ).returncode
            == 0
        ):
            raise AssertionError("Tampering accepted")
    return [
        before,
        after,
        "Input fault before spawn: 0 tokens, 0 bindings, 0 plans, 0 intents, 0 calls.",
        "Reattached all worker IDs. Duplicate publication and tampering rejected.",
    ]
