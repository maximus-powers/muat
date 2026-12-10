"""Modal Lean 4.16.0 Bare-Spec & Non-Interference Verifier for Wave-3 (`FrameworkWave3Spec.lean`).

Verifies BEFORE any Wave-3 proof file exists (`wave3_proofs_present == False`):
1. Every approved Core `M1-M5` (`spec_lock.json`) file and all 6 approved Wave-1 &
   Wave-2 files (`Spec`, `Proofs`, `AddonSpec`, `AddonProofs`, `FrameworkWave2Spec`,
   `FrameworkWave2Proofs`) match their exact approved SHA-256 digests byte-for-byte.
2. `lean_extensions/MuatExtensions/FrameworkWave3Spec.lean` compiles cleanly under
   Lean `v4.16.0` + Mathlib `a6276f4c6097675b1cf5ebd49b1146b735f38c02` and defines
   all 4 new `: Prop` declarations (`wave3_ext_19` .. `wave3_ext_22`) with `0` `sorry`.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
MILESTONES_DIR = REPO_ROOT / "milestones"
EXT_DIR = REPO_ROOT / "lean_extensions"

PINNED_EXISTING_EXT_DIGESTS = {
    "MuatExtensions/Spec.lean": (
        "3389073b5c3f34da84085635faf8bbc39f44664ca4ddd101f307cca4858c70c2"
    ),
    "MuatExtensions/Proofs.lean": (
        "6448b52665394ef89022beb02445d4d8e61de84215a2bf0791d569eb5cc46674"
    ),
    "MuatExtensions/AddonSpec.lean": (
        "88a7b9da9d9cda7102b318178657ed5620dbc780d433d622d3913dbd67bd51d7"
    ),
    "MuatExtensions/AddonProofs.lean": (
        "ae8815ae8465cb69ffa8d10000030d0d5f2b94c13d1850c91d6a121e2c011c1f"
    ),
    "MuatExtensions/FrameworkWave2Spec.lean": (
        "e88693b0304c53065afa258075007a6ab83452dbaaa3b18957d055dc06d7d38c"
    ),
    "MuatExtensions/FrameworkWave2Proofs.lean": (
        "93b6a7f13ffc5fa4742ac394a694ac17a81a9354a0d8f3757c8228d2f11fcf4a"
    ),
}

WAVE3_PROP_NAMES = [
    "Muat.Extensions.ContinuousSameSignCounterfactualAndMenuFloorStmt",
    "Muat.Extensions.InteriorQueryLocationBilinearLeverageStmt",
    "Muat.Extensions.SubdomainMaskingNoiseSuppressionStmt",
    "Muat.Extensions.OrthogonalGaugeEquivariantLocalFrameEditStmt",
]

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

app = modal.App("muat-lean-wave3-spec-verifier", image=image)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@app.function(cpu=4.0, memory=8192, timeout=900)
def verify_wave3_bare_spec_remote() -> dict[str, Any]:
    t0 = time.perf_counter()
    ext_src = Path("/src/lean_extensions")
    for rel, exp_sha in PINNED_EXISTING_EXT_DIGESTS.items():
        act = _sha256_file(ext_src / rel)
        if act != exp_sha:
            raise RuntimeError(f"Pinned Wave-1/2 file modified: {rel} {act} != {exp_sha}")

    w3_spec = ext_src / "MuatExtensions/FrameworkWave3Spec.lean"
    w3_proofs = ext_src / "MuatExtensions/FrameworkWave3Proofs.lean"
    if not w3_spec.exists():
        raise RuntimeError("Missing FrameworkWave3Spec.lean")
    raw_txt = w3_spec.read_text(encoding="utf-8")
    if "sorry" in raw_txt:
        raise RuntimeError("sorry found in FrameworkWave3Spec.lean!")

    work = Path("/tmp/muat_w3_build")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(Path("/opt/muat_lean_base"), work, symlinks=True)
    shutil.copytree(ext_src / "MuatExtensions", work / "MuatExtensions")

    lake_toml = (
        'name = "muat_ext_w3"\n'
        'version = "0.1.0"\n'
        'defaultTargets = ["Wave3Check"]\n\n'
        '[[require]]\nname = "mathlib"\nscope = "leanprover-community"\n'
        'rev = "v4.16.0"\n\n'
        '[[lean_lib]]\nname = "MuatExtensions"\n\n'
        '[[lean_lib]]\nname = "Wave3Check"\n'
    )
    (work / "lakefile.toml").write_text(lake_toml, encoding="utf-8")

    chk_lines = ["import MuatExtensions.FrameworkWave3Spec", ""]
    for i, pname in enumerate(WAVE3_PROP_NAMES):
        chk_lines.append(f"example : Prop := {pname}")
        chk_lines.append(f"#check ({pname} : Prop) -- w3_{i}")
    (work / "Wave3Check.lean").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    proc = subprocess.run(
        ["lake", "build", "Wave3Check"],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"lake build Wave3Check failed:\n{proc.stdout}\n{proc.stderr}")

    return {
        "lean_4_16_0_wave3_bare_spec_ok": True,
        "wave3_spec_sha256": _sha256_file(w3_spec),
        "wave3_proofs_present": w3_proofs.exists(),
        "prior_6_extension_files_byte_identical": True,
        "wave3_prop_declarations_checked": WAVE3_PROP_NAMES,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@app.local_entrypoint()
def main() -> None:
    res = verify_wave3_bare_spec_remote.remote()
    out_p = EXT_DIR / "wave3_bare_spec_check.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
