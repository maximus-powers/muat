"""Resolve and validate the public pilot checkpoints before registration."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("/pilot/input")
MODELS = {
    "vision": "facebook/dinov2-base",
    "audio": "openai/whisper-small",
    "text": "BAAI/bge-large-en-v1.5",
    "tiny": "HuggingFaceTB/SmolLM2-135M",
    "base": "mistralai/Mistral-7B-Instruct-v0.2",
    "olmoe": "allenai/OLMoE-1B-7B-0924",
    "qwen": "Qwen/Qwen1.5-MoE-A2.7B",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url):
    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
            )
        ),
    )
    r = session.get(url, stream=True, timeout=160)
    if not r.ok:
        raise ValueError((url, r.status_code))
    return r


def stage(key, repo, rev="main", data=False):
    api = "datasets" if data else "models"
    meta = get(
        f"https://huggingface.co/api/{api}/{repo}/revision/{rev}?blobs=true"
    ).json()
    dest = ROOT / key
    dest.mkdir(exist_ok=True, parents=True)
    info = {"repo": repo, "revision": meta["sha"], "files": {}}
    start = time.monotonic()
    for entry in meta["siblings"]:
        name = entry["rfilename"]
        if data:
            if not name.startswith(("data/train-", "data/test-")) or not name.endswith(
                ".parquet"
            ):
                continue
        elif "/" in name or not (
            name.endswith((".json", ".model", ".safetensors", ".txt", ".jinja"))
            and not name.startswith("consolidated")
        ):
            continue
        path = dest / Path(name).name
        url = (
            "https://huggingface.co/"
            + ("datasets/" if data else "")
            + repo
            + "/resolve/"
            + meta["sha"]
            + "/"
            + name
        )
        if not path.exists() or path.stat().st_size != entry["size"]:
            print(key, name, entry["size"], flush=True)
            with get(url) as response, path.open("wb") as f:
                for block in response.iter_content(4 << 20):
                    f.write(block)
        digest = sha(path)
        if (
            entry["size"] != path.stat().st_size
            or entry.get("lfs", {}).get("sha256", digest) != digest
        ):
            raise ValueError(path)
        info["files"][path.name] = digest
    if not data:
        assert list(dest.glob("*.safetensors")), repo
    info["cpu_stage_seconds"] = time.monotonic() - start
    (ROOT / (key + ".json")).write_text(json.dumps(info))


def adapters():
    split = next(Path("../..").glob("03*/D*/text*/spl*/lots_of_loras_490.json"))
    for task in ("lol_379", "lol_400"):
        spec = json.loads(split.read_text())["adapters"][task]
        stage(task, spec["repo_id"], spec["hf_commit_sha"])
        file = ROOT / task / "adapter_config.json"
        cfg = json.loads(file.read_text())
        assert (
            sha(file) == spec["adapter_config_sha256"]
            and cfg["base_model_name_or_path"] == MODELS["base"]
            and cfg["peft_type"] == "LORA"
        )
        stage(task + "_data", spec["dataset_id"], data=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        jobs = [
            pool.submit(adapters),
            *(pool.submit(stage, k, v) for k, v in MODELS.items()),
        ]
        for job in jobs:
            job.result()
