"""Offline checks of the Stage 2 Hub transport, with a simulated clock."""

from __future__ import annotations

from email.utils import formatdate
from io import BytesIO
from unittest.mock import Mock

import hub_transport
import pytest
import requests
from analyze import infrastructure
from hub_transport import ATTEMPTS, INTERVAL, hub_requests, retry_delay

URL = "https://huggingface.co/fixture/donor/resolve/revision/model.safetensors"


class Clock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(hub_transport, "time", clock)
    monkeypatch.setenv("HF_TOKEN", "fixture")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    return clock


def response(status: int) -> requests.Response:
    result = requests.Response()
    result.status_code = status
    result.raw = BytesIO(b"abcdefgh")
    return result


@pytest.mark.parametrize("status", [429, 503])
def test_retry_range(
    clock: Clock, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    from behavioral_algebra.wild_hub_ingestor import fetch

    busy = response(status)
    busy.headers["Retry-After"] = "68"
    success = response(206)
    success.headers["Content-Range"] = "bytes 0-7/8"
    get = Mock(side_effect=[busy, success])
    monkeypatch.setattr(requests, "get", get)
    with hub_requests():
        raw, size, _ = fetch(
            {"repo": "fixture/donor", "revision": "a" * 40}, "model.safetensors", 0, 7
        )
    assert raw == b"abcdefgh" and size == 8
    assert get.call_count == 2 and requests.get is get
    assert clock.now == 68 and busy.raw.closed
    for call in get.call_args_list:
        assert call.kwargs["headers"] == {
            "Range": "bytes=0-7",
            "Accept-Encoding": "identity",
            "Authorization": "Bearer fixture",
        }


@pytest.mark.parametrize("status", [429, 503])
def test_exhausted(clock: Clock, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    get = Mock(side_effect=[response(status) for _ in range(ATTEMPTS)])
    monkeypatch.setattr(requests, "get", get)
    with hub_requests(), pytest.raises(requests.HTTPError) as error:
        requests.get(URL, stream=True)
    assert get.call_count == ATTEMPTS and clock.now >= 300
    assert error.value.response is not None
    assert error.value.response.status_code == status
    from pathlib import Path

    from score_frozen import ingestion_path

    ingestion_path(Path(__file__).resolve().parents[1])
    from measure import measurement_error

    failure = measurement_error(error.value)
    assert failure == {"reason": f"http_{status}", "error": "infrastructure"}
    assert infrastructure(failure)


def test_origin_and_pacing(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(RuntimeError, match="authentication"), hub_requests():
        pytest.fail("must fail before reservation")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "alternate")
    get = Mock(side_effect=[response(200), response(404)])
    monkeypatch.setattr(requests, "get", get)
    with hub_requests():
        for url in (
            URL.replace("https:", "http:"),
            URL.replace(".co/", ".co.example/"),
        ):
            with pytest.raises(ValueError, match="origin"):
                requests.get(url)
        assert (
            requests.get("https://huggingface.co/api/models/fixture/donor").status_code
            == 200
        )
        assert requests.get(URL, stream=True).status_code == 404
    assert get.call_count == 2 and clock.now == INTERVAL
    for call in get.call_args_list:
        assert call.kwargs["headers"]["Authorization"] == "Bearer alternate"


def test_retry_after_date(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hub_transport.time.time", lambda: 0.0)
    assert retry_delay(formatdate(93, usegmt=True), 0) == 93
    assert 80 <= retry_delay("malformed", 7) <= 82
