"""Reconstruct the historical study paths without changing the checkout."""

import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

from .paths import ALGEBRA, DECODING

FINGERPRINTING = Path("02_behavioral_fingerprinting")
DECODE = Path("03_weight_decoding")
EDIT = Path("04_weight_editing")
REFINE = Path("05_behavioral_refinement")
SMALL = "C_controlled_small_experiments"
MEDIUM = "D_reproduced_medium_experiments"
LARGE = "E_empirical_large_experiments"
FIXTURES = Path("tooling/prescale_readiness/fixtures")
HISTORY = "8e9b67fe7241e3015f5376d518cac2884e685a35"

PACKAGES = (
    FINGERPRINTING / "behavioral-fingerprinting",
    DECODE / "weight-decoding",
    EDIT / "weight-editing",
    REFINE / "behavioral-refinement",
)
STUDIES = {
    DECODE / SMALL: (
        "adapter_reconstruction.py",
        "transformer_lora_conic_multitoken_v3",
        "transformer_lora_hillclimb_v2",
        "transformer_lora_scale_gate_410m_v5",
        "transformer_lora_secant_kl_v4",
        "transformer_lora_synthesis",
    ),
    DECODE / MEDIUM: ("sane", "text_to_lora"),
    DECODE / LARGE: (
        "from_scratch_bakeoff",
        "from_scratch_hillclimb_v2",
        "llm_weight_decoding",
        "yoneda_decode",
        "yoneda_graft",
    ),
    EDIT / SMALL: (
        "causal_subject_routing_v3",
        "multiblock_collateral_hillclimb_v2",
        "multiblock_editing_and_merging",
        "preserved_subspace.py",
        "relation_frame_paraphrase_v4",
        "scale_gate_paraphrase_v5",
    ),
    EDIT / MEDIUM: ("alphaedit",),
    EDIT / LARGE: ("sequential_edits.py",),
    REFINE / SMALL: (
        "planted_resolution_tree",
        "query_pool_decoupling",
        "schedule_and_chunking_matrix",
        "specialist_pareto_and_secant",
    ),
    REFINE / MEDIUM: ("recurrent_parameter_generation",),
    REFINE / LARGE: ("cross_family_llm_synthesis",),
}
EXPERIMENTS = {
    "alphaedit": EDIT / MEDIUM,
    "llm_weight_decoding": DECODE / LARGE,
    "probex": FINGERPRINTING / MEDIUM,
    "sane": DECODE / MEDIUM,
    "text_to_lora": DECODE / MEDIUM,
}
_IGNORE = shutil.ignore_patterns(
    ".git",
    ".local_agent_state",
    ".env*",
    ".venv",
    ".lake",
    ".turbo",
    "node_modules",
    "__pycache__",
    "*.pyc",
    ".*_cache",
    "*.egg-info",
)


def _link(source: str | Path, target: str | Path) -> None:
    try:
        os.link(source, target)
    except FileExistsError:
        raise
    except OSError:
        shutil.copy2(source, target)


def _stage(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        target.symlink_to(source.readlink())
    elif source.is_dir():
        shutil.copytree(
            source, target, symlinks=True, ignore=_IGNORE, copy_function=_link
        )
    else:
        _link(source, target)


def _packages(repo: Path, dest: Path) -> None:
    """Split the distributions, using archived text only for changed files."""
    _, decoding, editing, refinement = PACKAGES
    weights = repo / DECODING / "weight-decoding"
    algebra = repo / ALGEBRA / "behavioral-algebra"
    for package in PACKAGES[1:]:
        fixtures = repo / FIXTURES / package.name
        for name in ("README.md", "CHANGELOG.md", "pyproject.toml"):
            _stage(fixtures / name, dest / package / name)
        for path in fixtures.rglob("*.py.in"):
            _stage(path, dest / package / path.relative_to(fixtures).with_suffix(""))

    # List unchanged members explicitly so new tests and configs cannot leak in.
    def members(source: Path, target: Path, names: str) -> None:
        for name in names.split():
            _stage(source / name, dest / target / name)

    members(
        weights / "configs",
        decoding / "configs",
        "adapter_reconstruction.json adapter_reconstruction_rank.json hillclimb_v2.json "
        "lora_hillclimb_v051.yaml lora_synthesis.json sane_v02_functional_cnn.json "
        "sane_v02_functional_resnet.json t2l_sft_v03_descriptions.json t2l_sft_v03_support.json",
    )
    members(
        weights / "configs",
        editing / "configs",
        "collateral_hillclimb_v050.yaml multiblock.json preserved_subspace.json preserved_subspace_threshold.json",
    )
    members(
        weights / "configs",
        refinement / "configs",
        "candidate_block_beam_search.json closed_loop_ridge_refiner.json "
        "conditioning_ablation_2x2.json dual_state_default.json weight_tied_extrapolation.json",
    )
    members(
        algebra / "configs", refinement / "configs", "pareto_and_secant_targets.json"
    )
    members(
        weights / "tests",
        decoding / "tests",
        "test_adapter_reconstruction.py test_behavioral_probes.py test_from_scratch_heads.py "
        "test_functional_decoding.py test_hillclimb_v2.py test_lora_shared_chart.py "
        "test_lora_synthesis.py test_rematerialized_sharding.py",
    )
    members(
        weights / "tests",
        editing / "tests",
        "test_multiblock_editing.py test_preserved_subspace.py test_track4b_hillclimb.py",
    )
    members(
        weights / "tests", refinement / "tests", "conftest.py test_ridge_refiner.py"
    )
    modules = weights / "src/weight_decoding"
    members(
        modules,
        decoding / "src/weight_decoding",
        "adapter_losses.py behavioral_probes.py coupled_decoder.py from_scratch_heads.py "
        "functional_decoding.py hillclimb_v2.py lora_shared_chart.py lora_synthesis.py rematerialized_sharding.py",
    )
    members(
        weights / "src/weight_editing",
        editing / "src/weight_editing",
        "__init__.py context_damped_multiblock.py hybrid_ties_nullspace.py "
        "loeo_attribution.py multiblock_allocator.py nullspace_merge.py projection.py woodbury.py",
    )
    original = refinement / "src/behavioral_refinement"
    members(modules, original, "atoms.py ridge_refiner.py stream.py")
    members(
        algebra / "src/behavioral_algebra",
        original,
        "diagnostics.py targets.py py.typed",
    )


def materialize(repo_root: Path, dest: Path) -> dict[str, Any]:
    """Populate an empty workspace. Treat hardlinked input files as read-only."""
    repo = repo_root.resolve(strict=True)
    dest = dest.resolve()
    if dest.is_relative_to(repo) or repo.is_relative_to(dest):
        raise ValueError("Use a separate output directory outside the source tree")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError(f"Output directory must be empty: {dest}")
    # Rebuild historical roots from the current pillars. Local caches or
    # results left at the old paths must never enter the reconstructed tree.
    excluded = {
        ALGEBRA.name,
        DECODING.name,
        DECODE.name,
        EDIT.name,
        REFINE.name,
        "experiments",
        "node_modules",
    }
    for entry in repo.iterdir():
        if entry.name in excluded or (
            entry.name.startswith(".")
            and entry.name not in {".gitignore", ".github", ".githooks"}
        ):
            continue
        _stage(entry, dest / entry.name)
    _packages(repo, dest)
    for section, studies in STUDIES.items():
        for study in studies:
            domain = (
                ALGEBRA
                if study
                in {"specialist_pareto_and_secant", "cross_family_llm_synthesis"}
                else DECODING
            )
            _stage(repo / domain / section.name / study, dest / section / study)
    _stage(repo / FIXTURES / "sequential_edits.md", dest / EDIT / LARGE / "README.md")
    (dest / "experiments").mkdir()
    for name, section in EXPERIMENTS.items():
        (dest / "experiments" / name).symlink_to(Path("..") / section / name)
    return {
        "root": str(dest),
        "packages": list(map(str, PACKAGES)),
        "experiments": sorted(EXPERIMENTS),
    }


def check_mounts(legacy_root: Path) -> dict[str, Any]:
    """Inspect local image declarations with the SDK replaced in an isolated interpreter."""
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(Path(__file__).with_name("_mounts.py"))],
        cwd=legacy_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return {"mounts": json.loads(result.stdout)}


def _history(repo: Path, root: Path, env: dict[str, str]) -> None:
    """Give git show, log and ls-files their own historical HEAD and index."""
    if not (repo / ".git").exists() or not shutil.which("git"):
        return
    if (root / ".git").exists():
        raise ValueError("Expected a fresh workspace")
    git = partial(subprocess.run, cwd=root, env=env, check=True)
    objects = git(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            "objects",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    git(["git", "init", "-q"])
    (root / ".git/objects/info/alternates").write_text(objects)
    available = git(
        ["git", "rev-parse", "--verify", "--quiet", HISTORY + "^{commit}"],
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if available.returncode == 0:
        git(["git", "update-ref", "--no-deref", "HEAD", HISTORY])
        git(["git", "read-tree", HISTORY])


def launch(repo_root: Path, root: Path, command: list[str]) -> int:
    """Run a command against the original package imports and study paths."""
    root = root.resolve()
    env = os.environ.copy()
    # Hooks may export repository overrides. Never update the caller's HEAD or index.
    for name in (
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
    ):
        env.pop(name, None)
    _history(repo_root.resolve(), root, env)
    paths = [str(root / package / "src") for package in PACKAGES] + [str(root)]
    if existing := env.get("PYTHONPATH"):
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(command, cwd=root, env=env, check=False).returncode


if __name__ == "__main__":
    from .cli import main

    main(["legacy-layout", *sys.argv[1:]])
