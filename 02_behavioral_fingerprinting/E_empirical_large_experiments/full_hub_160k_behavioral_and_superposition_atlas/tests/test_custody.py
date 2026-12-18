from pathlib import Path

import pytest

from custody import ENTRY, TOKEN, authorize, publish, state
from metrics import canonical, sha, smoke
from score_frozen import ROOT, SCOPE, audit, receipt, verify, verify_export


class Disk:
    commits = 0

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        pass


def test_worker_cannot_reenter(tmp_path: Path) -> None:
    disk = Disk()
    assert state(tmp_path, tmp_path) == [0] * 5
    publish(tmp_path, ENTRY, b"first", disk)
    with pytest.raises(FileExistsError):
        publish(tmp_path, ENTRY, b"first", disk)
    assert disk.commits == 1 and state(tmp_path, tmp_path) == [0, 0, 1, 0, 0]


def test_authorization_needs_independent_binding() -> None:
    binding = dict(scope=SCOPE, freeze="a" * 64, scorer="b" * 64)
    authorize(TOKEN, binding, audit(binding))
    with pytest.raises(ValueError):
        authorize(TOKEN + "x", binding, audit(binding))
    for k in ("preclaim", "independent"):
        with pytest.raises(ValueError):
            authorize(TOKEN, binding, dict(audit(binding), **{k: False}))
    with pytest.raises(ValueError):
        authorize(TOKEN, binding, audit(dict(binding, scorer="c" * 64)))


def test_synthetic_export_and_tamper(tmp_path: Path) -> None:
    assert smoke()["items"] == 1
    channels = ("a", "b")
    arms = ("stitched", "shuffled", "truncated")
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    common = {
        "fit": [],
        "donors": {},
        "suites": [],
        "random": {c: [[0.0, 0.0]] for c in channels},
        "maps": {
            a: {c: {"encode": identity, "decode": identity} for c in channels}
            for a in arms
        },
    }
    cases = {"test": {c: {a: [2.0, 1.0] for a in (*arms, "pc")} for c in channels}}
    bound = sha(canonical(cases))
    assert verify_export(tmp_path, common, {}, bound) == "sealed"
    path = tmp_path / "heldout.json"
    data = canonical(receipt(common, cases, {}, "simulation"))
    path.write_bytes(data)
    commitment = tmp_path / "heldout.sha256"
    commitment.write_text(sha(data) + "  heldout.json\n")
    assert verify_export(tmp_path, common, {}, bound) == "replayed"
    altered = data.replace(b'"mse":0.0', b'"mse":1.0', 1)
    assert len(altered) == len(data) and data != altered
    path.write_bytes(altered)
    with pytest.raises(ValueError):
        verify_export(tmp_path, common, {}, bound)
    commitment.write_text(sha(altered) + "  heldout.json\n")
    with pytest.raises(ValueError):
        verify_export(tmp_path, common, {}, bound)


def test_real_directory_in_either_state() -> None:
    _, _, status = verify()
    assert status == ("replayed" if (ROOT / "heldout.json").exists() else "sealed")
