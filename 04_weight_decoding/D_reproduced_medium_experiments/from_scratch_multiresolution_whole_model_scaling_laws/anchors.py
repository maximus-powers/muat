"""Pin the Fit weight targets used to train the decoder, separate from retrieval."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from metrics import Row, check

ANCHORS = (6, 45, 48, 49)


def fetch(i: int) -> Row:
    from huggingface_hub import hf_hub_download

    job = json.loads(Path("/hyper/jobs.json").read_bytes())[i]
    key = job["repo"].replace("/", "__")
    pin = json.loads((Path("/atlas/pins") / (key + ".json")).read_bytes())
    check(pin["revision"] == job["revision"] and job["split"] == "fit", "Fit anchor")
    dest = Path("/study/teachers") / str(i)
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ["tokenizer.json", *pin["files"]]:
        path = dest / name
        if not path.exists():
            hf_hub_download(job["repo"], name, revision=job["revision"], local_dir=dest)
        with path.open("rb") as handle:
            files[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        if name != "tokenizer.json":
            check(files[name] == pin["shards"][name], "Fit tensor identity")
        print(i, name, files[name], flush=True)
    return dict(job, files=files)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        jobs = list(pool.map(fetch, ANCHORS))
    Path("/study/teachers/sources.json").write_text(json.dumps(jobs, sort_keys=True))
