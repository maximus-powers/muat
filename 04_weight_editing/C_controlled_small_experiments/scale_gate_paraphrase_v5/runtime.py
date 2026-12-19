"""Serial, CPU-only checkpoint loading and paired tokenizer audits."""

import fcntl
import gc
import os
import shutil
import sys
import time
import urllib.request
from contextlib import contextmanager

import dev_inputs
from design import CACHE, MODELS, PREFIXES, PRIOR, STATE, digest, sha

sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR))
# The historical fitter imports panel names at module load. Give it only the
# development subset, even when the caller later supplies its own rows.
sys.modules["panels"] = dev_inputs
import protocol_v3 as prior

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "6"
for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE"):
    os.environ[name] = str(CACHE)
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_ENABLE_PARALLEL_LOADING="false",
)

from hill_protocol import target_id, windows


@contextmanager
def lock(name: str):
    with (STATE / name).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def initialize():
    import torch

    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    torch.manual_seed(119)
    assert torch.get_num_threads() == 6


def space(minimum: float):
    free = shutil.disk_usage("/Users/max").free / 2**30
    if free < minimum:
        raise RuntimeError(f"Free space {free:.3f} GiB below {minimum} GiB")
    return free


def fetch(repo: str, revision: str, filename: str):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    path = CACHE / filename
    for attempt in range(4):
        space(30)
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                path.open("wb") as out,
            ):
                while chunk := response.read(4 * 2**20):
                    space(28.01)
                    out.write(chunk)
                if response.headers.get("Content-Length") and out.tell() != int(
                    response.headers["Content-Length"]
                ):
                    raise OSError("Incomplete download")
            return sha(path)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def load(repo: str, revision: str, *, weights: bool):
    with lock("hf_weight_cache.lock"):
        space(30)
        CACHE.mkdir(exist_ok=False)
        try:
            from transformers import AutoTokenizer

            files = [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ]
            if weights:
                files.append("model.safetensors")
            hashes = {name: fetch(repo, revision, name) for name in files}
            tok = AutoTokenizer.from_pretrained(
                CACHE, local_files_only=True, trust_remote_code=False, use_fast=True
            )
            lm = None
            if weights:
                from models import LM

                # LM uses AutoModelForCausalLM, local SafeTensors, float32 and no remote code.
                lm = LM(CACHE)
                lm.tok = tok.backend_tokenizer
                # Materialize file-backed tensors before deleting scratch.
                import torch

                with torch.no_grad():
                    for p in lm.model.parameters():
                        assert p.device.type == "cpu" and p.dtype == torch.float32
                        p.data = p.detach().clone()
            return tok, lm, hashes
        finally:
            shutil.rmtree(CACHE)
            assert not CACHE.exists()
            print(repo, "scratch evicted, free GiB", space(32.5), flush=True)


def token_audit(small, large, rows, anchors, controls, corpus):
    def signature(tok):
        return {
            "vocabulary": tok.get_vocab(),
            "special": tok.special_tokens_map,
            "special_ids": tok.all_special_ids,
            "special_tokens": tok.all_special_tokens,
            "added": {i: repr(v) for i, v in tok.added_tokens_decoder.items()},
        }

    left, right = signature(small), signature(large)
    if left != right:
        raise ValueError(
            f"Tokenizer mismatch: {[key for key in left if left[key] != right[key]]}"
        )

    def encode(tok):
        def ids(text):
            return tok.encode(text, add_special_tokens=False)

        records = []
        for row in rows:
            original, *paras = row.prompts()
            for prompt in [p + original for p in PREFIXES] + paras:
                enc = tok.backend_tokenizer.encode(prompt, add_special_tokens=False)
                end = prompt.index(row.subject) + len(row.subject)
                site = next(i for i, (a, b) in enumerate(enc.offsets) if a < b == end)
                assert enc.ids == ids(prompt) and site < len(enc.ids) - 1
                records.append((enc.ids, site, target_id(ids, prompt, row.target)))
        return {
            "prompts": records,
            "anchors": list(map(ids, anchors)),
            "controls": list(map(ids, controls)),
            "covariance": list(map(ids, corpus)),
            "prefixes": list(map(ids, PREFIXES)),
        }

    a, b = encode(small), encode(large)
    if a != b:
        raise ValueError("Paired token IDs, subject sites or labels differ")
    return {
        "exact": True,
        "vocabulary_size": len(left["vocabulary"]),
        "signature_sha256": digest(left),
        "panel_ids_sha256": digest(a),
        "subjects": len(rows),
        "prefixes": len(PREFIXES),
        "prompts_with_sites_and_targets": len(a["prompts"]),
        "anchors": len(anchors),
        "controls": len(controls),
        "windows": len(corpus),
        "tokens": sum(map(len, a["covariance"])),
        "subject_sites": [v[1] for v in a["prompts"]],
        "targets": [v[2] for v in a["prompts"][::8]],
    }


def dev_audit(small, large):
    report = token_audit(
        small,
        large,
        dev_inputs.associations(True),
        dev_inputs.anchors(True),
        prior.control_prompts(prior.DEV_UNEDITED_CONTROLS),
        windows(),
    )
    assert (
        report["subjects"],
        report["anchors"],
        report["controls"],
        report["windows"],
        report["tokens"],
    ) == (12, 32, 16, 1024, 11520)
    return report


def run_models(callback, repos):
    import torch

    for repo in repos:
        cfg = MODELS[repo]
        small, _, small_hash = load(
            cfg["baseline"], cfg["small_revision"], weights=False
        )
        large, lm, large_hash = load(repo, cfg["revision"], weights=True)
        try:
            assert len(lm.layers) == cfg["depth"]
            audit = dev_audit(small, large)
            info = {
                "parameters": sum(p.numel() for p in lm.model.parameters()),
                "tokenizer": audit,
                "small_sha256": small_hash,
                "sha256": large_hash,
            }
            with torch.no_grad():
                callback(repo, lm, small, large, info)
        finally:
            del lm, small, large
            gc.collect()
