"""Generic Modal Lean 4.16.0 Wave Bare-Spec & Cumulative Proof/Axiom Verifier.

Replaces per-wave verifier duplication by reading `lean_extensions/wave_registry.json`
and supporting `--wave <N> --mode bare-spec | proofs`:
1. Verifies all prior waves' pinned `.lean` SHA-256 digests byte-for-byte.
2. In `bare-spec` mode: enforces zero comments (`--`, `/-`, `-/`), zero `sorry`,
   absence of `FrameworkWave<N>Proofs.lean`, and clean `lake build` checking every
   `: Prop` declaration in `wave_registry.json`.
3. In `proofs` mode: enforces zero `sorry`/`sorryAx`, binds all cumulative extension
   theorems through Wave `N` to their exact `*Stmt` types, and checks `#print axioms`
   uses only `{propext, Classical.choice, Quot.sound}`.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/opt/muat_lean_base")
)
MILESTONES_DIR = REPO_ROOT / "milestones"
EXT_DIR = (
    REPO_ROOT / "lean_extensions"
    if (REPO_ROOT / "lean_extensions").exists()
    else Path("/src/lean_extensions")
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "git", "ca-certificates", "zstd", "xz-utils")
    .run_commands(
        "curl https://raw.githubusercontent.com/leanprover/elan/master/"
        "elan-init.sh -sSf | sh -s -- -y --default-toolchain "
        "leanprover/lean4:v4.16.0",
        "/root/.elan/bin/elan toolchain install leanprover/lean4:v4.16.0",
    )
    .env(
        {
            "PATH": (
                "/root/.elan/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
            )
        }
    )
    .add_local_file(
        str(MILESTONES_DIR / "lakefile.toml"),
        remote_path="/opt/muat_lean_base/lakefile.toml",
        copy=True,
    )
    .add_local_file(
        str(MILESTONES_DIR / "lean-toolchain"),
        remote_path="/opt/muat_lean_base/lean-toolchain",
        copy=True,
    )
    .add_local_file(
        str(MILESTONES_DIR / "lake-manifest.json"),
        remote_path="/opt/muat_lean_base/lake-manifest.json",
        copy=True,
    )
    .run_commands(
        "mkdir -p /opt/muat_lean_base/01_probe_tomography/lean "
        "/opt/muat_lean_base/02_symmetry_collapse/lean "
        "/opt/muat_lean_base/03_additive_superposition/lean "
        "/opt/muat_lean_base/04_compute_leverage/lean "
        "/opt/muat_lean_base/05_muat_synthesis/lean",
        "cd /opt/muat_lean_base && lake exe cache get",
    )
    .add_local_dir(
        str(EXT_DIR),
        remote_path="/src/lean_extensions",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App("muat-generic-lean-wave-verifier", image=image)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


LEAN_WAVE_VERIFY_CPU_TIMEOUT_SEC = 900
LEAN_WAVE_VERIFY_CPU_RATE_USD_PER_HR = 0.40
LEAN_WAVE_STUDY_SUBCAP_USD = 1.50


@app.function(cpu=4.0, memory=8192, timeout=LEAN_WAVE_VERIFY_CPU_TIMEOUT_SEC)
def verify_lean_wave_remote(wave: int, mode: str) -> dict[str, Any]:
    """Run deterministic Lean 4.16.0 bare-spec or proof verification for wave N."""
    if mode not in ("bare-spec", "proofs"):
        raise ValueError(f"Unsupported mode: {mode} (expected 'bare-spec' or 'proofs')")

    t0 = time.perf_counter()
    ext_src = Path("/src/lean_extensions")
    reg = json.loads((ext_src / "wave_registry.json").read_text(encoding="utf-8"))
    waves_cfg: dict[str, Any] = reg["waves"]
    wave_key = str(wave)
    if wave_key not in waves_cfg:
        raise ValueError(f"Wave {wave} not found in wave_registry.json")

    prior_files_checked = 0
    for w_num in range(1, wave):
        w_entry = waves_cfg[str(w_num)]
        for rel, exp_sha in w_entry.get("files", {}).items():
            act = _sha256_file(ext_src / rel)
            if act != exp_sha:
                raise RuntimeError(
                    f"Pinned Wave-{w_num} file modified: {rel} {act} != {exp_sha}"
                )
            prior_files_checked += 1

    target_cfg = waves_cfg[wave_key]
    spec_p = ext_src / target_cfg["spec_relpath"]
    proof_p = ext_src / target_cfg["proof_relpath"]
    if not spec_p.exists():
        raise RuntimeError(f"Missing spec file: {target_cfg['spec_relpath']}")

    pinned_target_files = target_cfg.get("files", {})
    if mode == "proofs" and target_cfg["spec_relpath"] in pinned_target_files:
        exp_spec = pinned_target_files[target_cfg["spec_relpath"]]
        act_spec = _sha256_file(spec_p)
        if act_spec != exp_spec:
            raise RuntimeError(
                f"Approved Wave-{wave} bare spec modified: {act_spec} != {exp_spec}"
            )

    work = Path(f"/tmp/muat_generic_wave{wave}_{mode.replace('-', '_')}")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(Path("/opt/muat_lean_base"), work, symlinks=True)
    shutil.copytree(ext_src / "MuatExtensions", work / "MuatExtensions")

    if mode == "bare-spec":
        if proof_p.exists():
            raise RuntimeError(
                f"{target_cfg['proof_relpath']} must NOT exist during bare-spec check!"
            )
        raw_spec = spec_p.read_text(encoding="utf-8")
        if re.search(r"\bsorry\b", raw_spec):
            raise RuntimeError(f"sorry token found in {target_cfg['spec_relpath']}!")
        if "--" in raw_spec or "/-" in raw_spec or "-/" in raw_spec:
            raise RuntimeError(
                f"Comment token found in comment-free {target_cfg['spec_relpath']}!"
            )

        target_lib = f"Wave{wave}BareCheck"
        lake_toml = (
            f'name = "muat_ext_w{wave}_bare"\n'
            'version = "0.1.0"\n'
            f'defaultTargets = ["{target_lib}"]\n\n'
            '[[require]]\nname = "mathlib"\nscope = "leanprover-community"\n'
            'rev = "v4.16.0"\n\n'
            '[[lean_lib]]\nname = "MuatExtensions"\n\n'
            f'[[lean_lib]]\nname = "{target_lib}"\n'
        )
        (work / "lakefile.toml").write_text(lake_toml, encoding="utf-8")

        prop_names = [b[0] for b in target_cfg["bindings"]]
        chk_lines = [f"import {target_cfg['spec_import']}", ""]
        for idx, pname in enumerate(prop_names):
            chk_lines.append(f"example : Prop := {pname}")
            chk_lines.append(f"#check ({pname} : Prop) -- w{wave}_{idx}")
        (work / f"{target_lib}.lean").write_text(
            "\n".join(chk_lines) + "\n", encoding="utf-8"
        )

        proc = subprocess.run(
            ["lake", "build", target_lib],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"lake build {target_lib} failed:\n{proc.stdout}\n{proc.stderr}"
            )
        return {
            "comment_free_verified": True,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            f"lean_4_16_0_wave{wave}_bare_spec_ok": True,
            "prior_extension_files_verified": prior_files_checked,
            f"wave{wave}_proofs_present": False,
            f"wave{wave}_prop_declarations_checked": prop_names,
            f"wave{wave}_spec_sha256": _sha256_file(spec_p),
            "wave_verified": wave,
        }

    if not proof_p.exists():
        raise RuntimeError(f"Missing proof file: {target_cfg['proof_relpath']}")
    raw_proof = proof_p.read_text(encoding="utf-8")
    if re.search(r"\bsorry\b", raw_proof):
        raise RuntimeError(f"sorry token found in {target_cfg['proof_relpath']}!")

    target_lib = f"Wave{wave}ProofAudit"
    lake_toml = (
        f'name = "muat_ext_w{wave}_proofs"\n'
        'version = "0.1.0"\n'
        f'defaultTargets = ["{target_lib}"]\n\n'
        '[[require]]\nname = "mathlib"\nscope = "leanprover-community"\n'
        'rev = "v4.16.0"\n\n'
        '[[lean_lib]]\nname = "MuatExtensions"\n\n'
        f'[[lean_lib]]\nname = "{target_lib}"\n'
    )
    (work / "lakefile.toml").write_text(lake_toml, encoding="utf-8")

    imports: list[str] = []
    all_bindings: list[list[str]] = []
    for w_num in range(1, wave + 1):
        w_entry = waves_cfg[str(w_num)]
        imports.extend(w_entry["proof_imports"])
        all_bindings.extend(w_entry["bindings"])

    audit_lines = [f"import {imp}" for imp in imports] + [""]
    for stmt_n, thm_n, tag in all_bindings:
        audit_lines.append(f"theorem audit_{tag} : {stmt_n} := {thm_n}")
        audit_lines.append(f"#print axioms audit_{tag}")
    (work / f"{target_lib}.lean").write_text(
        "\n".join(audit_lines) + "\n", encoding="utf-8"
    )

    proc = subprocess.run(
        ["lake", "build", target_lib],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    out_all = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0:
        raise RuntimeError(f"lake build {target_lib} failed:\n{out_all}")
    if "sorryAx" in out_all:
        raise RuntimeError(f"sorryAx detected in axiom audit!\n{out_all}")

    allowed = set(reg["allowed_axioms"])
    axioms_by_thm: dict[str, list[str]] = {}
    for _stmt_n, _thm_n, tag in all_bindings:
        pat = rf"'audit_{tag}' depends on axioms:\s*\[([^\]]*)\]"
        m = re.search(pat, out_all)
        if not m:
            if f"'audit_{tag}' does not depend on any axioms" in out_all:
                axioms_by_thm[tag] = []
                continue
            raise RuntimeError(
                f"Missing #print axioms output for audit_{tag}:\n{out_all}"
            )
        axs = [a.strip() for a in m.group(1).split(",") if a.strip()]
        bad = set(axs) - allowed
        if bad:
            raise RuntimeError(f"Disallowed axioms {bad} in {tag}!")
        axioms_by_thm[tag] = axs

    core_cnt = int(reg.get("core_verified_declarations", 33))
    return {
        "axioms_by_theorem": axioms_by_thm,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "extension_theorems_verified": len(all_bindings),
        "prior_extension_files_verified": prior_files_checked,
        "total_repo_verified_declarations": core_cnt + len(all_bindings),
        f"wave{wave}_proofs_sha256": _sha256_file(proof_p),
        f"wave{wave}_spec_sha256": _sha256_file(spec_p),
        "wave_verified": wave,
    }


@app.local_entrypoint()
def main(
    wave: int = 5,
    mode: str = "bare-spec",
    write_receipt: bool = True,
) -> None:
    """CLI entrypoint writing deterministic audit JSON under lean_extensions/."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))
    _ = guard.sync_all_sources(REPO_ROOT)
    eid = guard.reserve_batch(
        BatchReservationSpec(
            study_id="lean_waves",
            stage=f"verify_wave{wave}_{mode}",
            decorated_timeout_sec=LEAN_WAVE_VERIFY_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=LEAN_WAVE_VERIFY_CPU_RATE_USD_PER_HR,
        ),
        study_subcap_usd=LEAN_WAVE_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=LEAN_WAVE_VERIFY_CPU_TIMEOUT_SEC,
        app_id=str(getattr(app, "app_id", "") or ""),
    )
    try:
        res = verify_lean_wave_remote.remote(wave=wave, mode=mode)
        guard.finalize_batch(
            eid,
            succeeded=True,
            worker_elapsed_secs=[float(res["elapsed_sec"])],
            app_id=str(getattr(app, "app_id", "") or ""),
        )
    except Exception as exc:
        guard.finalize_batch(
            eid,
            succeeded=False,
            app_id=str(getattr(app, "app_id", "") or ""),
            error_summary=str(exc),
        )
        raise
    res["hydrated_lean_image_object_id"] = str(image.object_id or "")
    if write_receipt and wave >= 5:
        suffix = "bare_spec_check.json" if mode == "bare-spec" else "proofs_audit.json"
        out_p = EXT_DIR / f"wave{wave}_{suffix}"
        out_p.write_text(
            json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(res, indent=2, sort_keys=True))
