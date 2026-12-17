"""No live reservations or future prompt construction in these tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Self
from unittest.mock import MagicMock

import pytest
from analyze import analyze, paired_interval
from barrier import input_id, reserve
from score_frozen import config, digest, emit, export, make_receipt, read, replay
from survey import group, inspect_open


class Claims(dict[str, Any]):
    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        if key in self or not skip_if_exists:
            return False
        self[key] = value
        return True


class Volume:
    def __init__(self, path: Path, skip_reload: bool):
        self.path = path
        self.skip_reload = skip_reload
        self.saved = b""

    def commit(self) -> None:
        self.saved = self.path.read_bytes()
        self.path.write_bytes(b"stale")

    def reload(self) -> None:
        if self.saved and not self.skip_reload:
            self.path.write_bytes(self.saved)


@pytest.mark.parametrize("skip_reload", [False, True])
def test_reload(tmp_path: Path, skip_reload: bool) -> None:
    state = tmp_path / "state"
    volume = Volume(state / "lock.json", skip_reload)
    claims = Claims()

    def attempt() -> dict[str, str]:
        return reserve(
            state,
            claims,
            volume,
            "key",
            "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "in-Abc7:123-0",
            "b" * 64,
            lambda: "b" * 64,
            "fc-test",
        )

    if skip_reload:
        with pytest.raises(ValueError):
            attempt()
    else:
        assert attempt() == claims["key"]
        with pytest.raises(RuntimeError):
            attempt()


def test_reserved_rejected_before_network() -> None:
    with pytest.raises(ValueError):
        inspect_open({"stage": 2})
    assert input_id("in-a0:11234-1") == "in-a0:11234-1"
    with pytest.raises(ValueError):
        input_id("in-a0:11234")
    assert paired_interval([0] * 8) == [0, 0]


def test_alias_requires_object_identity() -> None:
    rows = [
        {
            "repo": str(i),
            "sha256": h * 64,
            "layout": "same",
            "status": "eligible",
            "stratum": "causal",
        }
        for i, h in enumerate("aba")
    ]
    group(rows)
    assert rows[1]["status"] == "eligible" and rows[2]["clone_alias_of"] == "0"


def test_replay_rechecks_coverage(tmp_path: Path) -> None:
    root = tmp_path / "domain" / "experiments" / "study"
    root.mkdir(parents=True)
    cfg = tmp_path / "domain" / "behavioral-fingerprinting" / "configs"
    cfg.mkdir(parents=True)
    config = {
        "probe_count": 256,
        "reserved": 2,
        "minimum_reserved_measured": 1,
        "maximum_reserved_infrastructure_fraction": 0.1,
    }
    emit(cfg / "wild_10k_atlas_cartographer.json", config)
    roster = [{"repo": str(i), "revision": str(i) * 40, "stage": 2} for i in range(2)]
    (root / "manifest.json").write_text(json.dumps(roster))
    claim = {
        "binding": "a" * 64,
        "owner": "in-a:123-1",
        "authorization": "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "call_id": "fc-test",
    }
    lock = tmp_path / "lock.json"
    emit(lock, claim)
    directory = tmp_path / "export"
    rows = [
        dict(r, status="measured", fingerprint=[(1, 2, 3, 4)] * 256, quarantine=False)
        for r in roster
    ]
    export(root, directory, claim, rows, lock=lock)
    assert replay(root, directory, claim["binding"])["measured"] == 2
    for failed in (
        [dict(r, status="excluded") for r in roster],
        [rows[0], dict(rows[1], status="infrastructure")],
    ):
        with pytest.raises(ValueError, match="reserved coverage"):
            analyze(roster, failed, config, reserved=True)
        path = directory / "heldout_vectors.json"
        emit(path, {"rows": failed})
        emit(
            directory / "heldout_receipt.json",
            make_receipt(directory, claim["binding"]),
        )
        with pytest.raises(ValueError, match="reserved coverage"):
            replay(root, directory, claim["binding"])


def test_gap_certificate() -> None:
    import numpy as np
    from analyze import verify_assignment
    from behavioral_fingerprinting.wild_10k_atlas_cartographer import identify

    for matrix in (
        np.eye(8),
        np.ones((8, 8)),
        np.random.default_rng(10).uniform(-1, 1, (8, 8)),
    ):
        pair = identify(matrix)
        verify_assignment(pair, 8)
        pair["min_gap"] += 1e-12
        with pytest.raises(ValueError):
            verify_assignment(pair, 8)


@pytest.mark.parametrize("field", ["owner", "authorization", "binding"])
def test_reloaded_claim_must_match(tmp_path: Path, field: str) -> None:
    claims = Claims()
    state = tmp_path / "state"

    class Drift(Volume):
        def reload(self) -> None:
            super().reload()
            if self.saved:
                claims["key"][field] = "different"

    with pytest.raises(RuntimeError, match="drift"):
        reserve(
            state,
            claims,
            Drift(state / "lock.json", False),
            "key",
            "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "in-ABC:1-2",
            "a" * 64,
            lambda: "a" * 64,
            "fc-test",
        )


def test_binding_rejected_before_claim(tmp_path: Path) -> None:
    claims = Claims()
    state = tmp_path / "state"
    with pytest.raises(ValueError, match="binding"):
        reserve(
            state,
            claims,
            Volume(state / "lock.json", False),
            "key",
            "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "in-ABC:1-2",
            "a" * 64,
            lambda: "b" * 64,
            "fc-test",
        )
    assert not claims and not state.exists()


def test_secondary_annotation_cannot_quarantine() -> None:
    from score_frozen import check_decisions

    row: dict[str, Any] = {
        "status": "measured",
        "chat_template": True,
        "chat_template_status": "native_chat_template",
        "clean": {"verbatim": [-1.0] * 5, "twin": [-1.0] * 5},
        "forensics": {"gap": 0.0, "oren_holm_p": 0.0},
        "quarantine": False,
    }
    check_decisions([row], 2.0)
    with pytest.raises(ValueError, match="decision"):
        check_decisions([dict(row, quarantine=True)], 2.0)


def test_interrupted_shard_resumes_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from collections.abc import Iterator

    import requests
    from freeze import dependencies

    ingestion = next(
        p.parent
        for p in dependencies(Path(__file__).resolve().parent)
        if p.name == "panel.py"
    )
    monkeypatch.syspath_prepend(str(ingestion))
    from stream import Shards

    ranges: list[str | None] = []

    class Response:
        def __init__(self, start: bool):
            self.status_code = 206 if start else 200
            self.headers = {"Content-Range": "bytes 3-5/6"} if start else {}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, size: int) -> Iterator[bytes]:
            if self.status_code == 200:
                yield b"abc"
                raise requests.exceptions.ChunkedEncodingError("short")
            yield b"def"

    def get(url: str, *, headers: dict[str, str], **kw: Any) -> Response:
        ranges.append(headers.get("Range"))
        return Response("Range" in headers)

    monkeypatch.setattr("stream.requests.get", get)
    monkeypatch.setattr("stream.time.sleep", lambda delay: None)
    reader = object.__new__(Shards)
    reader.root = tmp_path
    reader.url = "https://example.invalid/"
    reader.row = {"shards": {"part": hashlib.sha256(b"abcdef").hexdigest()}}
    reader.download("part")
    assert (
        ranges == [None, "bytes=3-"] and (tmp_path / "part").read_bytes() == b"abcdef"
    )
    reader.row["shards"]["part"] = "0" * 64
    with pytest.raises(ValueError, match="whole shard digest"):
        reader.download("part")


def portable(study: Path, *args: str) -> subprocess.CompletedProcess[str]:
    if "--replay" in args and "--commitment" not in args:
        args = (
            *args,
            "--commitment",
            (study / "heldout_commitment.sha256").read_text().strip(),
        )
    return subprocess.run(
        [sys.executable, "-S", "score_frozen.py", *args],
        cwd=study,
        check=False,
        capture_output=True,
        text=True,
        env={},
    )


@pytest.fixture(scope="module")
def mounted_study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from verify_mounts import copy_mounts, synthetic_export

    study = copy_mounts(
        Path(__file__).resolve().parent, tmp_path_factory.mktemp("mount")
    )
    assert not (study.parents[2] / ".git").exists()
    assert (study / "stage2_cli.py").is_file()
    dry = portable(study)
    assert dry.returncode == 0, dry.stderr
    assert dry.stdout.strip() == "Development freeze verified. Stage 2 remains sealed."
    synthetic_export(study, study / "heldout")
    receipt = read(study / "heldout/heldout_receipt.json")
    (study / "heldout_commitment.sha256").write_text(
        receipt["claim_commitment_sha256"] + "\n"
    )
    result = portable(study)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Held-out replay verified."
    return study


@pytest.mark.parametrize(
    "failure",
    [
        "ConnectTimeout",
        "ChunkedEncodingError",
        "SSLError",
        "short_read",
        "http_429",
        "http_503",
        "range_http_200",
        "range_http_206",
        "metadata_error_ValueError",
    ],
)
def test_transport_limit(mounted_study: Path, tmp_path: Path, failure: str) -> None:
    from develop import dispositions

    source = mounted_study / "heldout"
    payload = read(source / "heldout_vectors.json")
    headers = [
        dict(
            r, status="eligible" if i < 100 else failure if i < 351 else "incompatible"
        )
        for i, r in enumerate(payload["rows"])
    ]
    rows = dispositions(headers, payload["rows"][:100])
    roster = read(mounted_study / "manifest.json")
    cfg = config(mounted_study)
    with pytest.raises(ValueError, match="reserved coverage"):
        analyze(roster, rows, cfg, reserved=True)
    rows[350] = dict(payload["rows"][350])
    assert analyze(roster, rows, cfg, reserved=True)["infrastructure"] == 250
    # Simulate a stale scorer that mislabeled transport failures as exclusions.
    for row in payload["rows"][100:351]:
        row["reason"] = failure
    emit(tmp_path / "heldout_vectors.json", payload)
    emit(tmp_path / "heldout_lock.json", read(source / "heldout_lock.json"))
    emit(tmp_path / "heldout_summary.json", read(source / "heldout_summary.json"))
    bound = digest(mounted_study / "scorer_binding.json")
    emit(tmp_path / "heldout_receipt.json", make_receipt(tmp_path, bound))
    result = portable(
        mounted_study,
        "--replay",
        str(tmp_path),
        "--commitment",
        read(tmp_path / "heldout_receipt.json")["claim_commitment_sha256"],
    )
    assert result.returncode and "reserved coverage" in result.stderr


@pytest.mark.parametrize(
    "failure",
    [
        "ReadTimeout",
        "ConnectionError",
        "inconsistent_range",
        "range_http_200",
        "range_http_206",
        "http_429",
        "http_503",
        "metadata_error_ValueError",
        "range_http_429",
        "http_500",
        "HTTP 599",
        "ProxyError",
        "ProtocolError",
    ],
)
def test_transport_sources(failure: str) -> None:
    from develop import dispositions

    row = {"repo": "r", "revision": "a" * 40}
    assert (
        dispositions([dict(row, status=failure)], [])[0]["status"] == "infrastructure"
    )
    assert (
        dispositions(
            [dict(row, status="eligible")],
            [dict(row, error="excluded", reason=failure)],
        )[0]["status"]
        == "infrastructure"
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("authorization", "human:aaaaaaaa-1234-1234-1234-123456789abc"),
        ("owner", "in-replacement:123-0"),
        ("call_id", "fc-replacement"),
        ("lock_sha256", "a" * 64),
        ("claim_commitment_sha256", "a" * 64),
    ],
)
def test_custody_substitution(
    mounted_study: Path, tmp_path: Path, key: str, value: str
) -> None:
    import shutil

    directory = tmp_path / "copy"
    shutil.copytree(mounted_study / "heldout", directory)
    path = directory / "heldout_receipt.json"
    emit(path, {**read(path), key: value})
    result = portable(mounted_study, "--replay", str(directory))
    assert result.returncode and "custody receipt" in result.stderr


def test_external_commitment(mounted_study: Path) -> None:
    result = portable(mounted_study, "--commitment", "f" * 64)
    assert result.returncode and "custody receipt" in result.stderr


def test_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import launch as cli
    import runtime
    from verify_mounts import copy_mounts

    study = copy_mounts(Path(__file__).resolve().parent, tmp_path)
    monkeypatch.setattr(cli, "__file__", str(study / "launch.py"))
    bound = digest(Path(__file__).with_name("scorer_binding.json"))
    args = ["--binding", bound]
    auth = "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert (
        cli.parse_args(["score", *args, "--authorization", auth]).authorization == auth
    )
    assert cli.parse_args(["export", *args]).command == "export"
    for invalid in (
        [],
        ["--authorization", "invalid"],
        ["--authorization", "human:00000000-0000-0000-0000-000000000000"],
    ):
        with pytest.raises(SystemExit):
            cli.parse_args(["score", *args, *invalid])
    app, dry, score, download = (MagicMock() for _ in range(4))
    for fn in (dry, score, download):
        fn.spawn.return_value.object_id = "fc-dummy"
    build = MagicMock(return_value=(app, dry, score, download))
    monkeypatch.setattr(runtime, "build", build)
    with pytest.raises(ValueError, match="binding"):
        cli.main(["preflight", "--binding", "0" * 64])
    build.assert_not_called()
    dry.spawn.return_value.get.return_value = {
        "binding": bound,
        "input": "in-abc",
        "modal": "1.7.0",
        "claims": 0,
        "locks": 0,
        "outputs": 0,
    }
    cli.main(["preflight", *args])
    dry.spawn.assert_called_once_with(bound)
    dry.spawn.return_value.get.return_value["claims"] = 1
    with pytest.raises(ValueError, match="preflight"):
        cli.main(["score", *args, "--authorization", auth])
    score.spawn.assert_not_called()
    download.spawn.assert_not_called()
    dry.spawn.return_value.get.return_value["claims"] = 0
    cli.main(["score", *args, "--authorization", auth])
    score.spawn.assert_called_once_with(auth, bound)


def test_cli_export(
    mounted_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import launch as cli
    import runtime
    from score_frozen import EXPORT_FILES
    from verify_mounts import copy_mounts

    study = copy_mounts(mounted_study, tmp_path)
    monkeypatch.setattr(cli, "__file__", str(study / "stage2_cli.py"))
    bound = digest(study / "scorer_binding.json")
    app, dry, score, download = (MagicMock() for _ in range(4))
    monkeypatch.setattr(runtime, "build", lambda root: (app, dry, score, download))
    download.spawn.return_value.object_id = "fc-dummy"
    download.spawn.return_value.get.return_value = {
        name: (mounted_study / "heldout" / name).read_bytes() for name in EXPORT_FILES
    }
    cli.main(["export", "--binding", bound])
    download.spawn.assert_called_once_with(bound)
    dry.spawn.assert_not_called()
    score.spawn.assert_not_called()
    assert {f.name for f in (study / "heldout").iterdir()} == set(EXPORT_FILES)


def test_open_dispositions_unchanged() -> None:
    from develop import dispositions

    root = Path(__file__).resolve().parent
    rows = read(root / "results/open.json")["rows"]
    attempts = [
        {k: v for k, v in row.items() if k not in ("status", "attempted")}
        for row in rows
        if row["attempted"]
    ]
    assert dispositions(read(root / "headers.json"), attempts) == rows
    assert (
        sum(row["status"] == "infrastructure" for row in rows)
        == read(root / "results/development.json")["coverage"]["infrastructure"]
    )


def test_disjoint_catalogs() -> None:
    root = Path(__file__).resolve().parent
    small = (
        root.parents[2]
        / "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
    )
    rows = read(root / "manifest.json") + read(small / "roster.json")
    reserved = {r["repo"].casefold() for r in rows if r["stage"] == 2}
    assert len(reserved) == 5500
    assert reserved.isdisjoint(
        r["repo"].casefold()
        for r in rows + read(root / "controls.json")
        if r["stage"] == 1
    )


def test_streamed_controls_and_screens() -> None:
    root = Path(__file__).resolve().parent
    rows = read(root / "results/open.json")["rows"]
    controls = {
        r["repo"]: r for r in read(root / "controls.json") if r["stratum"] == "giant"
    }
    giants = [r for r in rows if r["repo"] in controls]
    assert len(giants) == len(controls) == 2
    for row in giants:
        pin = controls[row["repo"]]
        assert row["revision"] == pin["revision"]
        assert row["verified_shards"] == sorted(pin["shards"])
        assert row["peak_layer_bytes"] < 1_500_000_000
        assert row["retained_blobs"] == 0
        assert len(row["fingerprint"]) == 256
    assert {r["repo"] for r in rows if r["status"] == "measured"} == set(
        read(root / "results/eligibility.json")
    )


def test_unsupported_operation_is_not_transport() -> None:
    from develop import dispositions

    header = {"repo": "fixture/model", "revision": "a" * 40, "status": "eligible"}
    result = dispositions(
        [header],
        [
            {
                "repo": header["repo"],
                "reason": "NotImplementedError",
                "error": "infrastructure",
            }
        ],
    )
    assert result[0]["status"] == "excluded"


def test_cross_catalog_separation() -> None:
    from catalog import ROOT
    from separate import SMALL

    rows = read(SMALL) + read(ROOT / "manifest.json")
    forbidden = {r["repo"].casefold() for r in rows if r["stage"] == 1}
    forbidden.update(r["repo"].casefold() for r in read(ROOT / "controls.json"))
    reserved = [r["repo"].casefold() for r in rows if r["stage"] == 2]
    assert len(set(reserved)) == len(reserved) == 5500
    assert forbidden.isdisjoint(reserved)


def metadata_row() -> dict[str, Any]:
    return {
        "repo": "fixture/model",
        "revision": "a" * 40,
        "trust_remote_code": False,
        "stage": 1,
        "stratum": "causal",
        "precision": "FP16",
        "read": 0,
    }


@pytest.mark.parametrize(
    "code", [200, 206, 401, 403, 404, 410, 451, 408, 429, 500, 502, 503, 504]
)
@pytest.mark.parametrize("ranged", [True, False])
def test_metadata_http(
    code: int, ranged: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import requests
    from develop import dispositions

    row = metadata_row()
    response = requests.Response()
    response.status_code = code
    exc = (
        ValueError(f"range_http_{code}")
        if ranged
        else requests.HTTPError(response=response)
    )
    monkeypatch.setattr(
        "survey.scan", MagicMock(return_value=dict(row, status="eligible"))
    )
    monkeypatch.setattr("survey.fetch", MagicMock(side_effect=exc))
    header = inspect_open(row)
    assert header["status"] == ("range_" if ranged else "") + f"http_{code}"
    expected = "excluded" if code in (401, 403, 404, 410, 451) else "infrastructure"
    assert dispositions([header], [])[0]["status"] == expected


@pytest.mark.parametrize(
    "exc", [TimeoutError(), ConnectionResetError(), ValueError("unknown")]
)
def test_metadata_read_errors(exc: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    from develop import dispositions

    row = metadata_row()
    monkeypatch.setattr(
        "survey.scan", MagicMock(return_value=dict(row, status="eligible"))
    )
    monkeypatch.setattr("survey.fetch", MagicMock(side_effect=exc))
    header = inspect_open(row)
    assert header["status"] == "metadata_error_" + type(exc).__name__
    assert dispositions([header], [])[0]["status"] == "infrastructure"


def test_raw_replay_provenance() -> None:
    from score_frozen import check_decisions

    row = next(
        r
        for r in read(Path(__file__).parent / "results/open.json")["rows"]
        if r.get("chat_template") is False
    )
    assert row["chat_template_status"] == "missing_chat_template_raw_fallback"
    with pytest.raises(ValueError, match="template provenance"):
        check_decisions([dict(row, chat_template_status="native_chat_template")], 2.0)


@pytest.fixture(autouse=True)
def synthetic_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "barrier.AUTHORIZED_HUMAN_TOKEN_SHA256",
        hashlib.sha256(b"human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa").hexdigest(),
    )


@pytest.mark.parametrize(
    "groups",
    [
        "1aaa-8aaa",
        "3aaa-8aaa",
        "5aaa-8aaa",
        "4aaa-0aaa",
        "4aaa-caaa",
        "4aaa-faaa",
        "4AAA-8aaa",
    ],
)
def test_invalid_uuid_even_with_matching_digest(
    groups: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from barrier import authorization

    token = f"human:aaaaaaaa-aaaa-{groups}-aaaaaaaaaaaa"
    monkeypatch.setattr(
        "barrier.AUTHORIZED_HUMAN_TOKEN_SHA256",
        hashlib.sha256(token.encode()).hexdigest(),
    )
    with pytest.raises(ValueError):
        authorization(token)


def test_unapproved_uuid() -> None:
    from barrier import authorization

    with pytest.raises(ValueError):
        authorization("human:bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb")
