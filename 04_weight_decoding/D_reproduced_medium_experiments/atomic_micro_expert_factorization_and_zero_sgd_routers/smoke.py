"""Synthetic fixture, replay and tamper checks. Never uses a real approval."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from weight_decoding.resilient_stage2_custody import publish_exclusive

from custody import CACHE, SPOOL, TEST_TOKEN, audit_record, bind, coordinate
from score_frozen import RESERVED, SCOPE, SUITES, ZERO, canonical, digest, read, require


def fixture_files(root: Path) -> None:
    data = dict(
        scope=SCOPE, synthetic=True, custody=ZERO, finalists=["stock", "synthetic"]
    )
    panels = {
        "open": {s: list(range(24)) for s in SUITES},
        "held": {s: list(range(24, 24 + n)) for s, n in RESERVED.items()},
    }
    (root / "panels.json").write_bytes(canonical(dict(panels=panels)))
    (root / "dev_freeze_manifest.json").write_bytes(canonical(data))
    files = {
        p: digest(root / p) for p in ("score_frozen.py", "panels.json", "custody.py")
    }
    manifest = digest(root / "dev_freeze_manifest.json")
    (root / "scorer_binding.json").write_bytes(
        canonical(dict(manifest=manifest, files=files))
    )
    checks = {
        **files,
        "dev_freeze_manifest.json": manifest,
        "scorer_binding.json": digest(root / "scorer_binding.json"),
    }
    (root / "SHA256SUMS").write_text(
        "".join(f"{v}  {k}\n" for k, v in sorted(checks.items()))
    )


def exercise(root: Path, volume: Any, spool: Any, worker: Any) -> dict[str, Any]:
    require(
        not (CACHE / "stage1").exists() and not (root / ".git").exists(),
        "Isolated storage required",
    )
    fixture_files(root)
    publish_exclusive(CACHE, Path("fixture"), b"test")
    volume.commit()
    b = bind(root, True)
    audit = canonical(audit_record(root, b, True))
    publish_exclusive(SPOOL, Path("preclaim") / (b.claim_key + ".json"), audit)
    spool.commit()
    spool.reload()
    key = coordinate(root, volume, worker, TEST_TOKEN, fixture=True)
    second = coordinate(root, volume, worker, TEST_TOKEN, fixture=True)
    require(key == second, "Reattachment changed the export")
    exports = list((CACHE / "v2/exports").glob("*.json"))
    require(len(exports) == 1, "Duplicate publication")
    try:
        publish_exclusive(CACHE, exports[0].relative_to(CACHE), b"tamper")
    except FileExistsError:
        pass
    else:
        raise ValueError("Exclusive publication failed")
    obj = read(exports[0])
    files = list((CACHE / "v2/artifacts").glob("*/transcripts.json"))
    require(
        len(files) == 1 and digest(files[0]) == obj["transcripts_sha256"],
        "Transcript custody",
    )
    require(set(read(files[0])) == set(obj["outcomes"]), "Incomplete transcripts")
    obj["outcomes"]["stock/humaneval"]["base"][0] = "invalid-status"
    bad = root / "modified.json"
    bad.write_text(json.dumps(obj))
    code = subprocess.run(
        [
            sys.executable,
            "-S",
            str(root / "score_frozen.py"),
            "--synthetic",
            str(bad),
            digest(bad),
        ]
    ).returncode
    require(code == 1, "Failed to reject modified item")
    return dict(
        binding=b.scorer_binding_sha256,
        commitment=key,
        workers=len(obj["outcomes"]),
        tamper=code,
        reattached=True,
        cache_symlink=CACHE.is_symlink(),
        spool_symlink=SPOOL.is_symlink(),
    )
