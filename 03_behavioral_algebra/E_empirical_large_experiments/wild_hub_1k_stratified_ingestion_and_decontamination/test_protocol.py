"""Offline controls never import weights or issue a reserved query."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import requests
from analyze import analyze, cohort_counts
from panel import panel, vault
from score_frozen import ROOT, authorize, replay, verify
from stage2_scorer.evaluate_heldout import input_id, reserve
from statistics_panel import paired


def test_panel() -> None:
    prompts, answers = panel(771341)
    original, twin = vault(771341)
    assert len(set(prompts)) == len(answers) == 576
    assert set(prompts).isdisjoint(original + twin)
    assert set(original).isdisjoint(twin)
    assert all(a.split("=")[1] == b.split("=")[1] for a, b in zip(original, twin))


def test_input_ids() -> None:
    for valid in ("in-ABC132", "in-abc:2728-0"):
        assert input_id(valid) == valid
    for bad in ("in-", "in-x:1", "in-x:-1", "in-x:1-2\n", "abc", None):
        with pytest.raises(ValueError):
            input_id(bad)
    for value in (
        "",
        "yes",
        "human:test",
        "human:00000000-0000-0000-0000-000000000000",
    ):
        with pytest.raises(ValueError):
            authorize(value)


class Claims(dict[str, Any]):
    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


class Volume:
    committed = False

    def reload(self) -> None:
        pass

    def commit(self) -> None:
        self.committed = True


def test_barriers(tmp_path: Path) -> None:
    claims = Claims()
    volume = Volume()
    args = (
        tmp_path,
        claims,
        volume,
        "test",
        "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "in-ABC123:1-2",
        "f" * 64,
        "fc-abc",
    )
    record = reserve(*args)
    assert (
        volume.committed
        and json.loads((tmp_path / "lock.json").read_text()) == record == claims["test"]
    )
    with pytest.raises(RuntimeError):
        reserve(*args)
    claims.clear()
    with pytest.raises(RuntimeError):
        reserve(*args)
    assert not claims


def test_order_statistics() -> None:
    assert paired([1] * 128, [0] * 128)["paired_95_counts"] == [128, 128]
    with pytest.raises(ValueError):
        paired([True] * 128, [0] * 128)


def fixture_headers() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = json.loads(
        (ROOT / "results/headers.json").read_bytes()
    )["rows"]
    # Synthetic statuses only. No reserved requests or prompts.
    pins = json.loads((ROOT / "roster.json").read_bytes())
    rows.extend(
        dict(row, status="eligible" if i < 120 else "excluded")
        for i, row in enumerate(r for r in pins if r["stage"] == 2)
    )
    return rows


def measurements(reserved: int, failures: int) -> dict[str, Any]:
    headers = fixture_headers()
    rows: list[dict[str, Any]] = []
    remaining = {1: 5, 2: reserved}
    for header in headers:
        if header["status"] != "eligible":
            continue
        stage = header["stage"]
        row: dict[str, Any] = {"repo": header["repo"]}
        if remaining[stage]:
            remaining[stage] -= 1
            row.update(
                gate="pass",
                chat_template=True,
                chat_template_status="native_chat_template",
                fingerprint=[[1.0, -1.0, 0.0, 0.0]] * 256,
                correct=[1, 0, 0, 0] * 80,
                evidence={"p_value": 1.0, "min_k_score": -5.0, "gap": 0.0},
                decoy={"p_value": 0.001, "min_k_score": -1.0, "gap": 3.0},
            )
        elif stage == 2 and failures:
            failures -= 1
            row.update(error="infrastructure", reason="Timeout")
        else:
            row["gate"] = "collapsed" if len(rows) % 2 else "nonfinite"
        rows.append(row)
    return {"rows": rows}


def synthetic() -> dict[str, Any]:
    headers = fixture_headers()
    data = measurements(50, 12)
    results = analyze(headers, data, sealed=True)
    return {
        "measurements": data,
        "headers": headers,
        "receipt": {
            "binding": verify(),
            "input": "in-test",
            "call_id": "fc-test",
            "authorization": "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        },
        "binding": verify(),
        **results,
    }


def test_synthetic_replay() -> None:
    data = synthetic()
    assert data["n_open_measured"] == 5
    assert data["n_reserved_measured"] == 50
    assert data["n_infra_failures"] == 12
    replay(data, verify())
    for key in ("n_open_measured", "n_reserved_measured", "n_infra_failures"):
        with pytest.raises(ValueError, match="donor admission"):
            replay(data | {key: data[key] + 1}, verify())
    for prefix in ("500", "1000"):
        pool = data["selection"][prefix]["unquarantined"]
        pool["admitted"] -= 1
        with pytest.raises(ValueError, match="donor admission"):
            replay(data, verify())
        pool["admitted"] += 1
    winner = data["selection"]["500"]["unquarantined"]["winners"]
    original = winner[0]
    winner[0] = "unverified/raw"
    with pytest.raises(ValueError, match="donor admission"):
        replay(data, verify())
    winner[0] = original
    data["report"]["1000"]["correct"]["oren"] += 1
    with pytest.raises(ValueError, match="replay mismatch"):
        replay(data, verify())


def test_all_reserved_downloads_failed(tmp_path: Path) -> None:
    headers = fixture_headers()
    failed = measurements(0, 120)
    assert sum(r.get("gate") == "pass" for r in failed["rows"]) == 5
    assert sum(r.get("error") == "infrastructure" for r in failed["rows"]) == 120
    reason = "insufficient reserved cohort: 0 measured"
    with pytest.raises(ValueError, match=reason):
        analyze(headers, failed, sealed=True)
    # Preserve a coherent zero-delta report and forged positive admission counts.
    forged = synthetic() | {"measurements": failed}
    assert forged["monotone"] and forged["report"]["1000"]["increment"]["delta"] == 0
    artifact = tmp_path / "synthetic.json"
    artifact.write_text(json.dumps(forged))
    from score_frozen import commitment

    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(ROOT / "score_frozen.py"),
            "--replay",
            str(artifact),
            "--commitment",
            commitment(forged),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and reason in result.stderr


@pytest.mark.parametrize(
    ("reserved", "failures", "reason"),
    [(49, 0, "insufficient reserved"), (50, 13, "infrastructure failures")],
)
def test_reserved_thresholds(reserved: int, failures: int, reason: str) -> None:
    headers = fixture_headers()
    data = measurements(reserved, failures)
    with pytest.raises(ValueError, match=reason):
        analyze(headers, data, sealed=True)
    with pytest.raises(ValueError, match=reason):
        replay({"measurements": data, "headers": headers}, "unused")


def test_pass_requires_a_fingerprint() -> None:
    headers = fixture_headers()
    rows = measurements(50, 0)["rows"]
    del next(r for r in rows if r.get("gate") == "pass")["fingerprint"]
    with pytest.raises(ValueError, match="invalid measured donor"):
        cohort_counts(headers, rows, sealed=True)


@pytest.mark.parametrize("status", [401, 403, 404, 410, 451, 429, 500, 503])
def test_http_failures(status: int) -> None:
    from measure import measurement_error

    response = requests.Response()
    response.status_code = status
    result = measurement_error(requests.HTTPError(response=response))
    assert result["error"] == (
        "excluded" if status in (401, 403, 404, 410, 451) else "infrastructure"
    )
    assert result["reason"] == f"http_{status}"


def test_transport_and_format_failures() -> None:
    from measure import measurement_error

    for exc in (
        requests.Timeout(),
        requests.ConnectionError(),
        OSError(),
        ValueError("bad_digest"),
    ):
        assert measurement_error(exc)["error"] == "infrastructure"
    assert measurement_error(ValueError("rank"))["error"] == "excluded"


def test_open_only() -> None:
    rows = json.loads((ROOT / "results/open.json").read_text())["rows"]
    pins = json.loads((ROOT / "roster.json").read_text())
    open_names = {r["repo"] for r in pins if r["stage"] == 1}
    assert len(open_names) == 500
    for row in rows:
        assert row["repo"] in open_names
        if row.get("gate") == "pass":
            assert len(row["fingerprint"]) == 256
            assert len(row["correct"]) == 320


def test_failed_commit_cannot_be_retried(tmp_path: Path) -> None:
    class FailingVolume(Volume):
        def commit(self) -> None:
            raise OSError("interruption")

    claims = Claims()
    args = (
        tmp_path,
        claims,
        FailingVolume(),
        "test",
        "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "in-ABC123",
        "a" * 64,
        "fc-abc",
    )
    with pytest.raises(OSError):
        reserve(*args)
    assert "test" in claims
    with pytest.raises(RuntimeError):
        reserve(*args)


def test_selection_is_blind_to_validation() -> None:
    from analyze import select

    a = {"repo": "a", "correct": [0] * 64 + [1] * 128 + [0] * 128}
    b = {"repo": "b", "correct": [0] * 192 + [1] * 128}
    assert select([a, b], "pareto_lcb", None) == [a] * 4


def test_clean_selection_does_not_require_a_gain() -> None:
    from analyze import select

    incumbent = {"repo": "a", "correct": [0] * 320}
    challenger = {"repo": "b", "correct": [0] * 64 + [1] + [0] * 255}
    assert (
        select([incumbent, challenger], "pareto_lcb", [incumbent] * 4)
        == [incumbent] * 4
    )


def test_native_template_and_raw_fallback() -> None:
    from probes import rendered

    class Chat:
        chat_template = "defined"

        def apply_chat_template(
            self,
            conversation: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            assert not tokenize and add_generation_prompt
            assert conversation == [{"role": "user", "content": "hello"}]
            return "user: hello\nassistant:"

    assert rendered(object(), ["hello"]) == ["hello"]
    assert rendered(Chat(), ["hello"]) == ["user: hello\nassistant:"]


def test_lock_reloaded_from_storage(tmp_path: Path) -> None:
    class Lost(Volume):
        def reload(self) -> None:
            if self.committed:
                (tmp_path / "lock.json").write_text("{}")

    with pytest.raises(RuntimeError, match="durability"):
        reserve(
            tmp_path,
            Claims(),
            Lost(),
            "fixture",
            "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "in-abc",
            "f" * 64,
            "fc-test",
        )


def test_per_suite_replay() -> None:
    from eligibility import eligibility

    rows = json.loads((ROOT / "results/open.json").read_bytes())["rows"]
    assert eligibility(rows) == json.loads(
        (ROOT / "results/eligibility.json").read_bytes()
    )


def test_range_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    import range_check

    row = {
        "status": "inconsistent_range",
        "read": 0,
        "file": "model.safetensors.index.json",
    }
    monkeypatch.setattr(range_check, "fetch", lambda *args: (b"{", 65536, ""))
    assert range_check.resolve(row) == row
    monkeypatch.setattr(range_check, "fetch", lambda *args: (b"{", 65537, ""))
    assert range_check.resolve(row)["status"] == "oversized_json"


@pytest.mark.parametrize("code", [200, 206, 416])
def test_malformed_range_counts_against_coverage(
    code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = fixture_headers()
    rows = measurements(50, 0)["rows"]
    rejected = [h for h in headers if h["stage"] == 2 and h["status"] == "excluded"]
    for h in rejected[:100]:
        h["status"] = f"range_http_{code}"
    with pytest.raises(ValueError, match="infrastructure failures: 100/120"):
        cohort_counts(headers, rows, sealed=True)
    monkeypatch.setattr("analyze.MAX_INFRA_PERCENT", 100)
    assert cohort_counts(headers, rows, sealed=True)["n_infra_failures"] == 100


def test_permanent_range_exclusions() -> None:
    headers = fixture_headers()
    rejected = [h for h in headers if h["stage"] == 2 and h["status"] == "excluded"]
    for h, code in zip(rejected, [401, 403, 404, 410, 451]):
        h["status"] = f"range_http_{code}"
    assert (
        cohort_counts(headers, measurements(50, 0)["rows"], sealed=True)[
            "n_infra_failures"
        ]
        == 0
    )


def test_subword_only_collision() -> None:
    from blind import ngram_screen, token_ngrams

    for n in range(10, 14):
        assert len(token_ngrams(list(range(14)), n)) == 15 - n
    with pytest.raises(ValueError, match="n-gram overlap"):
        ngram_screen(["unrelated"], lambda text: list(range(10)))


def test_raw_provenance() -> None:
    from eligibility import template_status, verify_template

    assert template_status(False) == "missing_chat_template_raw_fallback"
    assert template_status(True) == "native_chat_template"
    rows = measurements(50, 0)["rows"]
    row = next(r for r in rows if r.get("gate") == "pass")
    row["chat_template"] = False
    with pytest.raises(ValueError, match="template provenance"):
        cohort_counts(fixture_headers(), rows, sealed=True)
    row["chat_template_status"] = template_status(False)
    verify_template(row)


def test_open_winners_require_native_templates() -> None:
    rows = json.loads((ROOT / "results/open.json").read_bytes())["rows"]
    native = {r["repo"] for r in rows if r.get("chat_template") is True}
    selection = json.loads((ROOT / "results/development.json").read_bytes())[
        "selection"
    ]
    assert selection["500"]["unquarantined"]["admitted"] == len(native) == 92
    assert all(
        name in native
        for arms in selection.values()
        for arm in arms.values()
        for name in arm["winners"]
    )


@pytest.fixture(autouse=True)
def synthetic_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "score_frozen.AUTHORIZED_HUMAN_TOKEN_SHA256",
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
    from score_frozen import authorize

    token = f"human:aaaaaaaa-aaaa-{groups}-aaaaaaaaaaaa"
    monkeypatch.setattr(
        "score_frozen.AUTHORIZED_HUMAN_TOKEN_SHA256",
        hashlib.sha256(token.encode()).hexdigest(),
    )
    with pytest.raises(ValueError):
        authorize(token)


def test_unapproved_uuid() -> None:
    from score_frozen import authorize

    with pytest.raises(ValueError):
        authorize("human:bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb")
