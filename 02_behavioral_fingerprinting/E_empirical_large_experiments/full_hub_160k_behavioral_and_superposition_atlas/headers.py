"""Content-addressed Range survey. Retain geometry and object IDs only."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from typing import Any
from urllib.parse import quote

import aiohttp

from catalog import HUB, ROOT, TASKS, Row


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def geometry(raw: bytes, size: int) -> Row:
    length = int.from_bytes(raw[:8], "little")
    if not 2 <= length <= size - 8:
        raise ValueError("length")
    data = raw[8 : 8 + length]
    if len(data) < length:
        raise ValueError("incomplete")
    table = json.loads(data)
    table.pop("__metadata__", None)
    shapes = []
    cursor = 0
    for name, t in sorted(table.items(), key=lambda pair: pair[1]["data_offsets"]):
        shape = t["shape"]
        start, end = t["data_offsets"]
        if (
            start != cursor
            or end < start
            or any(type(x) is not int or x < 0 for x in shape)
        ):
            raise ValueError("offset")
        cursor = end
        shapes.append((name, t["dtype"], shape))
    if cursor + 8 + length != size or not shapes:
        raise ValueError("size")
    dims = [s for _, _, s in shapes]
    return dict(
        header_sha256=hashlib.sha256(data).hexdigest(),
        geometry_sha256=digest(sorted(shapes)),
        tensor_count=len(shapes),
        elements=sum(math.prod(s) for s in dims),
        max_dim=max(max(s, default=1) for s in dims),
        matrix_count=sum(len(s) == 2 for s in dims),
        matrix_elements=sum(math.prod(s) for s in dims if len(s) == 2),
        ndim_max=max(map(len, dims)),
        dtypes=dict(Counter(dtype for _, dtype, _ in shapes)),
        bytes=size,
    )


class Reader:
    def __init__(self, client: aiohttp.ClientSession):
        self.client = client
        self.pause = 0.0

    async def part(
        self, row: Row, path: str, start: int, end: int
    ) -> tuple[bytes, str, int]:
        url = f"{HUB}/{row['repo']}/resolve/{row['revision']}/{quote(path)}"
        for i in range(8):
            if self.pause > time.time():
                await asyncio.sleep(self.pause - time.time())
            try:
                async with self.client.get(
                    url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                ) as res:
                    first = (res.history or (res,))[0]
                    rate = first.headers.get("ratelimit", "")
                    match = re.search(r"r=(\d+);t=(\d+)", rate)
                    if match and int(match[1]) < 350:
                        self.pause = time.time() + int(match[2]) + 2
                    if res.status == 429:
                        self.pause = max(
                            self.pause,
                            time.time() + (int(match[2]) if match else 300) + 2,
                        )
                        continue
                    if res.status in {401, 403, 404, 410, 416, 451}:
                        raise ValueError("access_" + str(res.status))
                    if res.status < 500:
                        oid = first.headers.get("x-linked-etag", "").strip('"')
                        span = re.fullmatch(
                            r"bytes (\d+)-(\d+)/(\d+)",
                            res.headers.get("Content-Range", ""),
                        )
                        if (
                            res.status != 206
                            or not span
                            or int(span[1]) != start
                            or int(span[2]) != min(int(span[3]) - 1, end)
                            or not re.fullmatch("[0-9a-f]{64}", oid)
                            or first.headers.get("x-repo-commit") != row["revision"]
                        ):
                            raise ValueError("identity")
                        data = await res.content.readexactly(int(span[2]) - start + 1)
                        return data, oid, int(span[3])
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                asyncio.IncompleteReadError,
            ):
                pass
            await asyncio.sleep(2**i)
        raise ValueError("transport")

    async def inspect(self, row: Row, file: str) -> Row:
        data, oid, size = await self.part(row, file, 0, 65535)
        need = int.from_bytes(data[:8], "little") + 8
        if need > 4194304 or need > size:
            raise ValueError("oversize")
        while len(data) < need:
            more, other, total = await self.part(
                row, file, len(data), min(need - 1, len(data) + 65535)
            )
            if (oid, size) != (other, total):
                raise ValueError("drift")
            data += more
        return dict(oid=oid, **geometry(data, size))

    async def one(self, row: Row) -> Row:
        try:
            record = await self.inspect(row, row["files"][0])
            return {**row, "header": record, "lfs_oid": record["oid"]}
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
            IndexError,
        ) as e:
            return {
                "repo": row["repo"],
                "revision": row["revision"],
                "failure": str(e)[:60],
            }


def rows() -> list[Row]:
    result: dict[str, Row] = {}
    for task in TASKS:
        for src in sorted((ROOT / "survey" / task).glob("*.json.gz")):
            for row in json.loads(gzip.decompress(src.read_bytes()))["rows"]:
                result.setdefault(row["repo"].lower(), row)
    return list(result.values())


async def main(limit: int, tail: bool = False) -> None:
    out = ROOT / "ranges"
    out.mkdir(exist_ok=True)
    done: set[str] = set()
    counts: Counter[str] = Counter()
    for dest in sorted(out.glob("*.json.gz")):
        for row in json.loads(gzip.decompress(dest.read_bytes())):
            done.add(row["repo"].lower())
            counts[row.get("family", "excluded")] += 1
    auth = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
    async with aiohttp.ClientSession(
        headers=auth,
        timeout=aiohttp.ClientTimeout(total=40),
        connector=aiohttp.TCPConnector(limit=15 if tail else 45),
    ) as session:
        reader = Reader(session)
        source = rows()
        if tail:
            source = [r for r in source if r["family"] == "causal_text_llm"][-38000:]
        records = sorted(
            (r for r in source if r["repo"].lower() not in done),
            key=lambda r: digest(r["repo"]),
        )
        print("available", len(records), counts, flush=True)
        start = time.time()
        for i in range(0, min(limit, len(records)), 250):
            batch = records[i : min(i + 250, limit)]
            results = await asyncio.gather(*(reader.one(r) for r in batch))
            dest = out / (
                digest([(r["repo"], r["revision"]) for r in batch]) + ".json.gz"
            )
            temp = dest.with_suffix(".part")
            temp.write_bytes(
                gzip.compress(json.dumps(results, sort_keys=True).encode(), mtime=0)
            )
            temp.replace(dest)
            counts.update(r.get("family", "excluded") for r in results)
            print(
                i + len(results),
                round(time.time() - start, 2),
                counts,
                Counter(r["failure"] for r in results if "failure" in r).most_common(3),
                flush=True,
            )
            if counts.total() - counts["excluded"] >= 162500:
                break


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), "--tail" in sys.argv))
