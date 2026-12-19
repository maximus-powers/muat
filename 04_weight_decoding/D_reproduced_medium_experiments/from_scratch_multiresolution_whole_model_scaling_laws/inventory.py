"""Read architecture metadata at the exact revision of every live Atlas entry."""

from __future__ import annotations

import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metrics import Row, canonical, check, sha


def geometry(cfg: Row) -> list[int]:
    sub = cfg.get("text_config") or cfg.get("llm_config") or cfg
    if "encoder_layers" in sub and "decoder_layers" in sub:
        depth = sub["decoder_layers"] + sub["encoder_layers"]
    else:
        depth = (
            sub.get("num_hidden_layers")
            or sub.get("n_layer")
            or sub.get("num_layers")
            or sub.get("n_layers")
        )
    width = (
        sub.get("hidden_size")
        or sub.get("d_model")
        or sub.get("n_embd")
        or sub.get("dim")
    )
    experts = (
        sub.get("num_experts")
        or sub.get("num_local_experts")
        or sub.get("n_routed_experts")
        or 0
    )
    check(
        all(type(n) is int and n > 0 for n in (depth, width))
        and type(experts) is int
        and experts >= 0,
        "Unknown geometry",
    )
    if width is None:
        raise ValueError("Missing width")
    return [depth, width, experts]


def fetch(row: Row) -> Row:
    import httpx

    repo, revision = row["repo"], row["revision"]
    dest = Path("/study/configs") / (repo.replace("/", "__") + ".json")
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        for attempt in range(5):
            try:
                response = httpx.get(
                    f"https://huggingface.co/{repo}/resolve/{revision}/config.json",
                    headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
                    follow_redirects=True,
                    timeout=30,
                )
                response.raise_for_status()
                check(isinstance(response.json(), dict), "Bad config")
                dest.write_bytes(response.content)
                break
            except httpx.HTTPError as err:
                print(repo, type(err).__name__, flush=True)
                time.sleep(2**attempt)
    raw = dest.read_bytes()
    cfg = json.loads(raw)
    try:
        layout = geometry(cfg)
    except ValueError:
        from transformers import AutoConfig

        sub = cfg.get("text_config") or cfg
        try:
            default = AutoConfig.for_model(**cfg)
            default = getattr(default, "text_config", default)
            layout = [
                int(default.num_hidden_layers),
                int(default.hidden_size),
                int(getattr(default, "num_experts", 0) or 0),
            ]
        except Exception:
            print(repo, sorted(sub), flush=True)
            raise
    return dict(
        repo=repo,
        revision=revision,
        split=row["split"],
        sha256=sha(raw),
        config=layout,
        kind=cfg.get("model_type"),
    )


def main() -> None:
    root = Path("/atlas/bundle")
    manifest = json.loads((root / "manifest.json").read_bytes())["artifacts"]
    live = []
    count = 0
    known = []
    for p in sorted(root.glob("catalog_*.jsonl.gz")):
        check(sha(p.read_bytes()) == manifest[p.name], "Atlas shard")
        for line in gzip.open(p):
            r = json.loads(line)
            count += 1
            if r["measurement_tier"] == "live_gpu_forward":
                live.append(r)
            if (
                "config" in r
                or {"num_hidden_layers", "hidden_size", "num_experts"} <= r.keys()
            ):
                known.append(geometry(r.get("config", r)))
    check(count == 160000 and len(live) == 158, "Catalogue coverage")
    with ThreadPoolExecutor(6) as pool:
        records = list(pool.map(fetch, live))
    Path("inventory.json").write_bytes(
        canonical(dict(headers=records, catalogue=count, explicit=known)) + b"\n"
    )
    print(len(records), len(known), len({tuple(r["config"]) for r in records}))


if __name__ == "__main__":
    main()
