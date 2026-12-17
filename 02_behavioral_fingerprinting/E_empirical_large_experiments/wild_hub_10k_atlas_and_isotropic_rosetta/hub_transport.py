"""Pace public Hub reads across all survey and prefetch threads in one scorer."""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit

import requests

ATTEMPTS = 8
INTERVAL = 1 / 6


def retry_delay(header: str | None, attempt: int) -> float:
    minimum = 0.0
    if header:
        try:
            minimum = float(int(header))
        except (ValueError, OverflowError):
            try:
                minimum = parsedate_to_datetime(header).timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                pass
    return max(minimum, min(80, 5 * 2**attempt) + random.uniform(0, 2))


@contextmanager
def hub_requests() -> Iterator[None]:
    """Scope the shared readers' requests.get calls to this single-use container."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Hub authentication required before reservation")
    original = requests.get
    lock = threading.Lock()
    next_start = 0.0

    def pace() -> None:
        nonlocal next_start
        while True:
            with lock:
                now = time.monotonic()
                delay = next_start - now
                if delay <= 0:
                    next_start = now + INTERVAL
                    return
            time.sleep(delay)

    def get(url: str, **kwargs: Any) -> requests.Response:
        nonlocal next_start
        origin = urlsplit(url)
        if (origin.scheme, origin.netloc) != ("https", "huggingface.co"):
            raise ValueError("unexpected Hub origin")
        kwargs["headers"] = {
            **kwargs.get("headers", {}),
            "Authorization": f"Bearer {token}",
        }
        for attempt in range(ATTEMPTS):
            pace()
            response = original(url, **kwargs)
            if response.status_code not in (429, 503):
                return response
            # Release streamed connections before waiting. A single cooldown
            # covers the full pool, including requests for other repositories.
            response.close()
            delay = retry_delay(response.headers.get("Retry-After"), attempt)
            with lock:
                next_start = max(next_start, time.monotonic() + delay)
            if attempt == ATTEMPTS - 1:
                response.raise_for_status()
        raise RuntimeError("Hub retries exhausted")

    with patch.object(requests, "get", get):
        yield
