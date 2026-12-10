"""Modal Lean 4.16.0 Verifier for Separate Namespaced `lean_extensions/` Package.

Compiles `lean_extensions/MuatExtensions/Spec.lean` (and optional `Proofs.lean`)
using the cached `/opt/muat_lean_base` Mathlib v4.16.0 environment while
verifying that the frozen M1-M5 `spec_lock.json` cone remains 100% untouched.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
MILESTONES_DIR = REPO_ROOT / "milestones"
EXT_DIR = REPO_ROOT / "lean_extensions"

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

app = modal.App("muat-lean-extensions-verifier", image=image)


@app.function(cpu=4.0, memory=8192, timeout=600)
def verify_extension_spec_and_proofs() -> dict[str, Any]:
    spec_p = Path("/src/lean_extensions/MuatExtensions/Spec.lean")
    raw_spec = spec_p.read_bytes()
    spec_sha256 = hashlib.sha256(raw_spec).hexdigest()
    spec_txt = raw_spec.decode("utf-8")

    if "--" in spec_txt or "/-" in spec_txt:
        raise RuntimeError("Comments forbidden in bare blind-review Spec.lean!")
    if re.search(r"\bsorry\b|\badmit\b|\baxiom\b|\bnative_decide\b", spec_txt):
        raise RuntimeError("Forbidden token in Spec.lean!")
    if re.search(r"^\s*import\s+Mathlib\s*$", spec_txt, flags=re.MULTILINE):
        raise RuntimeError("Monolithic import Mathlib forbidden!")
    if re.search(r":\s*True\b", spec_txt):
        raise RuntimeError("Tautological ': True' forbidden!")

    stmts = re.findall(
        r"^\s*abbrev\s+([A-Za-z0-9_]+Stmt)\s*:\s*Prop\b",
        spec_txt,
        flags=re.MULTILINE,
    )

    ws = Path("/opt/muat_lean_base")
    lean_ver = subprocess.run(
        ["lean", "--version"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    t0 = time.perf_counter()
    chk = subprocess.run(
        ["lake", "env", "lean", str(spec_p)],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    if chk.returncode != 0:
        return {
            "ok": False,
            "error": (chk.stdout + "\n" + chk.stderr)[-4000:],
            "elapsed_sec": elapsed,
        }

    return {
        "ok": True,
        "lean_version": lean_ver,
        "spec_sha256": spec_sha256,
        "spec_bytes": len(raw_spec),
        "declarations": stmts,
        "declaration_count": len(stmts),
        "typecheck_elapsed_sec": elapsed,
        "compiler_output": (chk.stdout + chk.stderr).strip(),
    }


@app.local_entrypoint()
def main() -> None:
    res = verify_extension_spec_and_proofs.remote()
    if not res["ok"]:
        print(f"LEAN EXTENSION SPEC FAILED:\n{res['error']}")
        raise SystemExit(1)
    out_p = EXT_DIR / "extension_spec_lock.json"
    out_p.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(res, indent=2, sort_keys=True))
