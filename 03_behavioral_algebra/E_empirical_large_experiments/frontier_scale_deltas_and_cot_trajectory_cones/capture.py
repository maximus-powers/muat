"""Collect only open observations. Stream each model once per panel."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer
from upstream.banks import records

HERE = Path(__file__).resolve().parent
ROOT = Path("/vol/refinement_state") / HERE.name
STATE = ROOT / "upstream_v1"


def metadata(i: int) -> tuple[Any, Any, dict[str, Any], dict[str, str], Path]:
    from transformers import AutoConfig, AutoTokenizer

    model = json.loads((HERE / "models.json").read_text())[i]
    info = json.loads((HERE / "metadata.json").read_text())[i]
    rev = model["revision"]
    folder = ROOT / "metadata" / rev
    if (
        info["revision"] != rev
        or len(rev) != 40
        or not all(c in "0123456789abcdef" for c in rev)
    ):
        raise ValueError("Unpinned")
    for filename, digest in info["metadata"].items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("cache mismatch")
    load_tokenizer = AutoTokenizer.from_pretrained
    tok = load_tokenizer(folder, local_files_only=True, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )

    return tok, cfg, info, model, folder


def trajectory(tok: Any, name: str, row: dict[str, Any]) -> tuple[list[int], list[int]]:
    prompt = row["question"]
    if "Instruct" in name or "R1-Distill" in name:
        if not tok.chat_template:
            raise ValueError("Missing native chat template")
        prompt = format_probe_for_tokenizer(tok, prompt)
    ids = tok.encode(prompt, add_special_tokens=False)
    steps = row["answer"].splitlines()
    positions = [len(ids) - 1]
    for j, step in enumerate(steps):
        ids += tok.encode(("\n" if j else "") + step, add_special_tokens=False)
        if j in (0, 1, len(steps) - 1):
            positions.append(len(ids) - 1)
    if len(ids) > 256 or len(positions) != 4:
        raise ValueError("Invalid trajectory")
    return ids, positions


def collect(i: int) -> dict[str, Any]:
    import requests
    from behavioral_algebra.frontier_scale_cones import (
        SingleLayerSafetensorsShardStreamer,
    )

    start = time.monotonic()
    tok, cfg, info, model, folder = metadata(i)
    panel = json.loads((HERE / "splits.json").read_bytes())
    rows = [records("train")[j] for j in panel["fit"]["indices"]["train"]]
    paths = [trajectory(tok, model["model"], row) for row in rows]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v) for v, _ in paths], batch_first=True
    )
    positions = torch.tensor(
        [(j, t) for j, (_, steps) in enumerate(paths) for t in steps]
    )
    labels = torch.tensor(
        [tok.encode(t, add_special_tokens=False) for t in ("\n", ".")]
    ).flatten()
    if labels.shape != (2,):
        raise ValueError("Incompatible readout")
    torch.cuda.reset_peak_memory_stats()

    def fetch(name: str, path: Path) -> None:
        url = f"https://huggingface.co/{model['model']}/resolve/{model['revision']}/{name}"
        from concurrent.futures import ThreadPoolExecutor

        with requests.get(
            url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60
        ) as head:
            head.raise_for_status()
            size = int(head.headers["Content-Range"].split("/")[-1])
        step = 128 << 20
        with path.open("wb") as output:
            output.truncate(size)

        def segment(start: int) -> None:
            end = min(size, start + step) - 1
            for attempt in range(4):
                try:
                    with requests.get(
                        url,
                        headers={"Range": f"bytes={start}-{end}"},
                        stream=True,
                        timeout=(20, 60),
                    ) as response:
                        response.raise_for_status()
                        if (
                            response.headers.get("Content-Range")
                            != f"bytes {start}-{end}/{size}"
                        ):
                            raise ValueError("wrong shard range")
                        with path.open("r+b") as output:
                            output.seek(start)
                            for chunk in response.iter_content(4 << 20):
                                output.write(chunk)
                            if output.tell() != end + 1:
                                raise OSError("truncated range")
                    return
                except (OSError, requests.RequestException):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(segment, range(0, size, step)))
        print("Fetched", name, size, flush=True)

    stream = SingleLayerSafetensorsShardStreamer(
        cfg, folder, info["weights"], fetch, microbatch=1
    )
    obs = stream.run(ids, positions, labels, labels[0].expand(len(positions)))
    peak = torch.cuda.memory_stats()["active_bytes.all.peak"]
    if peak >= 1_100_000_000:
        raise RuntimeError(f"Peak memory {peak}")
    target = STATE / "captures" / f"{i}.pt"
    target.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        {
            "hidden": obs.hidden,
            "logp": obs.label_logp,
            "labels": labels,
            "positions": positions,
        },
        target,
    )
    return {
        "index": i,
        "revision": model["revision"],
        "peak_active_bytes": peak,
        "seconds": time.monotonic() - start,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
    }
