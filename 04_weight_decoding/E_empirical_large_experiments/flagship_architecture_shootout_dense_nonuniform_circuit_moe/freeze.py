"""Refuse to sign incomplete or mixed development evidence."""

from __future__ import annotations

import json
from pathlib import Path

from score_frozen import (
    ARMS,
    PACKAGES,
    SCOPE,
    STUDY,
    canonical,
    development,
    file_sha,
    plan,
    replay,
    require,
    sha,
    stock_floors,
)


def sources(repo: Path) -> dict[str, str]:
    files = {
        str(p.relative_to(repo)): sha(p.read_bytes())
        for p in sorted(repo.glob("0[234]*/*/src/**/*.py"))
    }
    require(
        len(files) == 108 and sha(canonical(files)) == PACKAGES, "Workspace changed"
    )
    return files


def freeze(root: Path) -> None:
    for path in (
        "SYNTHETIC",
        "heldout",
        "dev_freeze_manifest.json",
        "scorer_binding.json",
        "SHA256SUMS",
    ):
        require(not (root / path).exists(), "Refusing to overwrite " + path)
    files = {
        str(p.relative_to(root)): sha(p.read_bytes())
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and not any(
            k.startswith(".") or k == "__pycache__" for k in p.relative_to(root).parts
        )
    }
    require(
        all(Path(n).suffix in (".py", ".json", ".md", ".ini") for n in files),
        "Unexpected extension",
    )
    manifest = {
        "study": STUDY,
        "synthetic": False,
        "status": "complete",
        "stage2": "sealed",
        "arms": ARMS,
        "packages": sources(root.parents[2]),
        "package_sha256": PACKAGES,
        "panels": json.loads((root / "split.json").read_bytes())["panels"],
        "files": files,
    }
    rows = {
        arm: json.loads((root / "results" / (arm + ".json")).read_bytes())
        for arm in ARMS
    }
    manifest["stock_floors"] = stock_floors(
        rows, json.loads((root / "split.json").read_bytes())["panels"]
    )
    retention = json.loads((root / "screen.json").read_bytes())["retention"]
    require(
        set(retention) == {"stage1", "public", "within"}
        and all(
            0 <= row["max_tfidf"] < 0.50 and -1 <= row["max_minilm"] < 0.50
            for row in retention.values()
        ),
        "Incomplete or contaminated retention screen",
    )
    development(root, manifest)
    raw = canonical(manifest)
    binding = canonical(
        {
            "study": STUDY,
            "scope": SCOPE,
            "manifest": sha(raw),
            "scorer": file_sha(root, "score_frozen.py"),
            "workers": list(plan(ARMS)),
        }
    )
    for name, data in (
        ("dev_freeze_manifest.json", raw),
        ("scorer_binding.json", binding),
    ):
        with (root / name).open("xb") as stream:
            stream.write(data)
        files[name] = sha(data)
    (root / "SHA256SUMS").write_bytes(
        "".join(f"{files[n]}  {n}\n" for n in sorted(files)).encode()
    )
    print(replay(root))


if __name__ == "__main__":
    freeze(Path(__file__).resolve().parent)
