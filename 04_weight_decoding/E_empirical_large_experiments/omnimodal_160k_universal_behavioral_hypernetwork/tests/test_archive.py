from __future__ import annotations
import gzip
import json
import shutil
from pathlib import Path
from typing import Any
import pytest
from score_frozen import ROOT, read, verify, validate


@pytest.fixture(scope="module")
def frozen() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        gzip.decompress((ROOT / "development.json.gz").read_bytes())
    )
    return data


@pytest.mark.parametrize(
    "defect", ["donor", "budget", "screen", "private", "replicates"]
)
def test_reject_mutations(frozen: dict[str, Any], defect: str) -> None:
    import copy

    d = copy.deepcopy(frozen)
    if defect == "donor":
        d["receipts"][0]["split"] = "val"
    elif defect == "budget":
        d["runs"][2]["flops"] += 1
    elif defect == "screen":
        d["screen"]["hits"]["syntax"] = 1
    elif defect == "private":
        d["vault"]["private_after"] = False
    else:
        d["runs"].pop()
    with pytest.raises(ValueError):
        validate(d, read(ROOT / "splits_manifest.json"))


def test_archive(tmp_path: Path) -> None:
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        name = line.split("  ")[1]
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    shutil.copyfile(ROOT / "SHA256SUMS", tmp_path / "SHA256SUMS")
    assert len(verify(tmp_path)["inventory"]) == 64
    (tmp_path / "metrics.py").write_bytes(b"")
    with pytest.raises(ValueError):
        verify(tmp_path)
