"""Collect only open observations. Stream each model once per panel."""

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal
from runtime import APP, MOUNT, ROOT, VOL, mounted

if TYPE_CHECKING:
    from runtime import TokenizerLoader


def metadata(i: int) -> tuple[Any, Any, dict[str, Any], dict[str, str], Path]:
    from transformers import AutoConfig, AutoTokenizer

    model = json.loads(Path("/study/models.json").read_text())[i]
    info = json.loads(Path("/study/metadata.json").read_text())[i]
    rev = model["revision"]
    folder = ROOT / "metadata" / rev
    assert info["revision"] == rev and len(rev) == 40
    for filename, digest in info["metadata"].items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("cache mismatch")
    load_tokenizer: TokenizerLoader = AutoTokenizer.from_pretrained
    tok = load_tokenizer(folder, local_files_only=True, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    for text, label in zip((" A", " B"), info["labels"], strict=True):
        assert (
            len(label) == 1
            and tok.encode(text, add_special_tokens=False) == label
            and tok.decode(label) == text
        )
    return tok, cfg, info, model, folder


def observe(
    i: int, probes: list[Any], passages: list[str], control: bool
) -> dict[str, Any]:
    import requests
    import torch
    from behavioral_algebra.frontier_scale_cones import (
        SingleLayerSafetensorsShardStreamer,
    )
    from panel import encode

    tok, cfg, info, model, folder = metadata(i)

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

    stream = SingleLayerSafetensorsShardStreamer(cfg, folder, info["weights"], fetch)
    inputs = encode(tok, probes)
    if control:
        filler = encode(tok, probes, True)
        assert list(map(len, filler)) == list(map(len, inputs))
        inputs += filler
    labels = torch.tensor(info["labels"]).flatten()
    positions = [(j, len(p) - 1) for j, p in enumerate(inputs)]
    truth = [int(labels[p.correct]) for p in probes] * (1 + int(control))
    n = len(truth)
    for passage in passages:
        tokens = tok.encode(passage, add_special_tokens=False)
        positions.extend((len(inputs), j) for j in range(len(tokens) - 1))
        inputs.append(tokens)
        truth.extend(tokens[1:])
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p) for p in inputs], batch_first=True
    )
    result = stream.run(ids, torch.tensor(positions), labels, torch.tensor(truth))
    record = {"logp": result.label_logp[:n], "rows": result.label_rows}
    if passages or i in (2, 4):
        record.update(
            hidden=result.hidden,
            prose=result.label_logp[n:],
            truth=result.truth_logp[n:],
            indices=torch.tensor(truth[n:]),
            labels=labels,
        )
    return record


def collect(i: int) -> dict[str, Any]:
    import torch
    from panel import forms, prose

    VOL.reload()
    start = time.monotonic()
    cpu = time.process_time()
    torch.cuda.reset_peak_memory_stats()
    receiver = i in (2, 4)
    panel = forms(0, 16)
    if receiver:
        panel += forms(16, 8)
    data = observe(
        i,
        panel,
        prose("fit") + prose("validation") if receiver else [],
        i in (8, 9, 10, 11),
    )
    torch.cuda.synchronize()
    receipt = {
        "index": i,
        "gpu": torch.cuda.get_device_name(),
        "peak_active_bytes": torch.cuda.memory_stats()["active_bytes.all.peak"],
        "gpu_seconds": time.monotonic() - start,
        "cpu_seconds": time.process_time() - cpu,
    }
    target = ROOT / "open" / f"{i}.pt"
    target.parent.mkdir(exist_ok=True)
    torch.save(data, target)
    receipt["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    VOL.commit()
    return receipt


if __name__ == "__main__":
    import sys

    VOL.hydrate()
    worker = APP.function(
        image=mounted(),
        volumes=MOUNT,
        gpu="L4",
        memory=32768,
        cpu=4,
        timeout=3000,
        retries=0,
        serialized=True,
    )(collect)
    with modal.enable_output(), APP.run():
        for value in sys.argv[1:]:
            index = int(value)
            row = worker.remote(index)
            print(row, flush=True)
            Path(f"results/capture_{index}.json").write_text(
                json.dumps(row, sort_keys=True) + "\n"
            )
            if row["peak_active_bytes"] >= 4000000000:
                raise RuntimeError("active memory limit exceeded")
