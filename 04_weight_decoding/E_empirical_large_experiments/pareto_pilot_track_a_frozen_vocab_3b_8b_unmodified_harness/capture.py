"""Read a pinned teacher once and cache open observations and homologous blocks."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.frontier_scale_cones import SingleLayerSafetensorsShardStreamer
from behavioral_algebra.vertex_champion_and_mink_gate import mink_canary_quarantine_gate
from panel import CANARIES, banks


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url: str, path: Path) -> None:
    import requests

    with requests.get(
        url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60
    ) as r:
        r.raise_for_status()
        size = int(r.headers["Content-Range"].split("/")[-1])
    step = 128 << 20
    with path.open("wb") as f:
        f.truncate(size)

    def part(start: int) -> None:
        end = min(size, start + step) - 1
        for attempt in range(5):
            try:
                with (
                    requests.get(
                        url,
                        headers={"Range": f"bytes={start}-{end}"},
                        stream=True,
                        timeout=(30, 90),
                    ) as response,
                    path.open("r+b") as out,
                ):
                    response.raise_for_status()
                    if (
                        response.headers["Content-Range"]
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise OSError("range")
                    out.seek(start)
                    for chunk in response.iter_content(4 << 20):
                        out.write(chunk)
                    if out.tell() != end + 1:
                        raise OSError("short read")
                    return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(part, range(0, size, step)))


def capture(key: str, root: Path, settings: dict[str, Any]) -> dict[str, Any]:
    import requests
    from safetensors import safe_open
    from transformers import AutoConfig, PreTrainedTokenizerFast

    spec = json.loads(Path("/opt/study/models.json").read_text())[key]
    out = root / key
    out.mkdir(exist_ok=True, parents=True)
    if (out / "receipt.json").exists():
        raise FileExistsError(key)
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
    folder = out / "model"
    folder.mkdir(exist_ok=True)
    for name, sha in spec["hashes"].items():
        if name.endswith(".safetensors"):
            continue
        r = requests.get(url + name, timeout=90)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != sha:
            raise ValueError(name)
        (folder / name).write_bytes(r.content)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    cfg = AutoConfig.from_pretrained(
        str(folder), trust_remote_code=False, local_files_only=True
    )
    params = getattr(cfg, "rope_parameters", None)
    if params:
        cfg.rope_theta = params["rope_theta"]
    blocks: dict[str, torch.Tensor] = {}

    def fetch(name: str, path: Path) -> None:
        download(url + name, path)
        if key in ("3_base", "7_base"):
            import shutil

            shutil.copyfile(path, folder / name)
        elif not key.startswith("large"):
            with safe_open(path, framework="pt") as f:
                for i in range(cfg.num_hidden_layers - 2, cfg.num_hidden_layers):
                    k = f"model.layers.{i}.self_attn.o_proj.weight"
                    if k in set(f.keys()):
                        blocks[k] = f.get_tensor(k).clone()
        print(key, name, flush=True)

    labels = [tok.encode(s, add_special_tokens=False) for s in (" A", " B")]
    if list(map(len, labels)) != [1, 1]:
        raise ValueError("token alignment")
    prompts = [s for group in banks().values() for s in group]
    rows = [tok.encode(s, add_special_tokens=False) for s in prompts + CANARIES]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(r) for r in rows], batch_first=True
    )
    n = len(prompts)
    positions = [(i, len(r) - 1) for i, r in enumerate(rows[:n])]
    truth = [labels[0][0]] * n
    for i in (n, n + 1):
        positions.extend((i, j) for j in range(len(rows[i]) - 1))
        truth.extend(rows[i][1:])
    stream = SingleLayerSafetensorsShardStreamer(cfg, folder, spec["hashes"], fetch)
    read = stream.run(
        ids,
        torch.tensor(positions),
        torch.tensor(labels).flatten(),
        torch.tensor(truth),
    )
    cut = n + len(rows[n]) - 1
    # The streamed log partition and individual dot products use separate
    # reductions. Enforce log(p) <= 0 only within FP32 rounding tolerance.
    maximum = float(read.truth_logp[n:].max())
    if not torch.isfinite(read.truth_logp[n:]).all() or maximum > 1e-3:
        raise ValueError(("Invalid log probability", maximum))
    canary = read.truth_logp.clamp_max(0)
    gate = mink_canary_quarantine_gate(
        canary[n:cut].tolist(),
        canary[cut:].tolist(),
        settings["mink_fraction"],
        settings["mink_threshold"],
    )
    peak = torch.cuda.memory_stats()["active_bytes.all.peak"]
    if peak >= 2500000000:
        raise MemoryError(peak)
    if key[0].isdigit() and not key.endswith("base") and len(blocks) != 2:
        raise ValueError(key)
    torch.save(blocks, out / "blocks.pt")
    result = {
        "key": key,
        "revision": spec["revision"],
        "peak_bytes": peak,
        "labels": labels,
        "logp": read.label_logp[:n].tolist(),
        "gap": gate.gap,
        "maximum_canary_logp": maximum,
        "quarantine": gate.quarantine,
        "blocks_sha256": digest(out / "blocks.pt"),
        "panel_sha256": hashlib.sha256(
            json.dumps(prompts + CANARIES).encode()
        ).hexdigest(),
    }
    (out / "receipt.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False) + "\n"
    )
    return result
