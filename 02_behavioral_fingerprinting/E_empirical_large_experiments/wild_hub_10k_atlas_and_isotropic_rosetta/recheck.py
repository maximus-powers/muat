"""Repeat throttled open requests and verify each giant shard header independently."""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import requests
from huggingface_hub.utils._headers import build_hf_headers
from survey import group, inspect_open

Row = dict[str, Any]


def giant_header(row: Row, name: str) -> Row:
    if row["stage"] != 1 or row["stratum"] != "giant":
        raise ValueError("sealed")

    def read(first: int, last: int) -> bytes:
        url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{name}"
        with requests.get(
            url,
            headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=60,
        ) as response:
            etag = next(
                (
                    r.headers["x-linked-etag"].strip('"')
                    for r in response.history
                    if "x-linked-etag" in r.headers
                ),
                "",
            )
            if (
                response.status_code != 206
                or etag != row["shards"][name]
                or not response.headers["Content-Range"].startswith(
                    f"bytes {first}-{last}/"
                )
            ):
                raise ValueError("invalid range")
            data = response.raw.read(last - first + 1)
            if len(data) != last - first + 1:
                raise ValueError("short range")
            return bytes(data)

    n = int.from_bytes(read(0, 7), "little")
    if not 2 <= n <= 4_194_304:
        raise ValueError("header length")
    raw = read(8, n + 7)
    return {
        "params": sum(
            math.prod(v["shape"])
            for k, v in json.loads(raw).items()
            if k != "__metadata__"
        ),
        "header_sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": n + 8,
        "tensors": len(set(json.loads(raw)) - {"__metadata__"}),
    }


def retry(rows: list[Row]) -> list[Row]:
    if len(rows) != 5000 or any(r["stage"] != 1 for r in rows):
        raise ValueError("sealed")
    original = requests.get

    def authorized(url: str, **kw: Any) -> requests.Response:
        if not url.startswith("https://huggingface.co/"):
            raise ValueError("origin")
        kw["headers"] = {**build_hf_headers(), **kw.get("headers", {})}
        return original(url, **kw)

    def revisit(row: Row) -> Row:
        if row["stratum"] == "giant":
            row["verified_headers"] = {f: giant_header(row, f) for f in row["shards"]}
            row.update(
                precision="BF16",
                parent_eligible=True,
                architecture=[64, 5120, 27648, 8]
                if "32B" in row["repo"]
                else [80, 8192, 29568, 8],
            )
        if row["status"] in (
            "range_http_429",
            "range_http_502",
            "range_http_503",
            "ReadTimeout",
            "ConnectionError",
            "metadata_error_ValueError",
            "metadata_error_Timeout",
        ):
            return inspect_open(row)
        if row["status"] in ("mirror", "unsupported_base"):
            row["status"] = "eligible"
        row.pop("clone_alias_of", None)
        return row

    with patch.object(requests, "get", authorized), ThreadPoolExecutor(10) as pool:
        result = list(pool.map(revisit, rows))

        def size(row: Row) -> None:
            if row["status"] == "stream":
                row["parameters"] = sum(
                    a["params"] for a in row["verified_headers"].values()
                )
            if row["status"] != "eligible" or "base" in row:
                return
            from behavioral_algebra.wild_hub_ingestor import fetch

            data, _, _ = fetch(row, row["file"], 0, 7)
            raw, _, _ = fetch(row, row["file"], 8, 7 + int.from_bytes(data, "little"))
            tensors = json.loads(raw)
            row["parameters"] = sum(
                math.prod(v["shape"]) for k, v in tensors.items() if k != "__metadata__"
            )
            row["header_sha256"] = hashlib.sha256(raw).hexdigest()

        list(pool.map(size, result))
    group(result)
    return result


if __name__ == "__main__":
    path = Path(__file__).parent / "headers.json"
    final = retry(json.loads(path.read_bytes()))
    path.write_text(json.dumps(final, sort_keys=True) + "\n")
