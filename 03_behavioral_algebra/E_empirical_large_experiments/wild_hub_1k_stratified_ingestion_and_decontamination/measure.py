"""Open inference and controlled exposure on ephemeral, SHA-verified tensors."""

from __future__ import annotations

import hashlib
import itertools
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
import torch
from behavioral_algebra.wild_hub_ingestor import (
    BenchmarkContaminationQuarantine,
    CachedBaseLoRAHotSwapper,
    Row,
    micro_gate,
    url,
)
from panel import panel, vault
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent


def prefetch(row: Row, root: Path) -> Path:
    path = root / str(row["revision"])
    path.mkdir()
    files = (
        [row["file"]]
        if "base" in row
        else ["config.json", "tokenizer.json", row["file"]]
    )
    for f in files:
        limit = (
            row["size"]
            if f == row["file"]
            else (32_000_000 if f == "tokenizer.json" else 65536)
        )
        sha = hashlib.sha256()
        with (
            requests.get(url(row, f), stream=True, timeout=45) as response,
            (path / f).open("wb") as out,
        ):
            response.raise_for_status()
            for block in response.iter_content(2**20):
                if out.tell() + len(block) > limit:
                    raise ValueError("oversized")
                sha.update(block)
                out.write(block)
        if f == row["file"] and sha.hexdigest() != row["sha256"]:
            raise ValueError("bad_digest")
    return path


def batch(ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(map(len, ids))
    lengths = torch.tensor(list(map(len, ids)), device="cuda")
    return torch.tensor(
        [x + [0] * (width - len(x)) for x in ids], device="cuda"
    ), lengths


class Battery:
    def __init__(self, path: Path, seed: int):
        config = json.loads((path / "config.json").read_text())
        if (
            not 0 < config["hidden_size"] <= 4096
            or not 0 < config["num_hidden_layers"] <= 48
            or not 0 < config["vocab_size"] <= 160000
            or config.get("auto_map")
        ):
            raise ValueError("bounds")
        tok = PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"))  # type: ignore[no-untyped-call]
        prompts, answers = panel(seed)
        self.truth = torch.tensor(answers, device="cuda")
        # Move dangling space into the answer, verify identical token prefix on every path.
        paths = tok([p + c for p in prompts for c in "ABCD"], add_special_tokens=False)[
            "input_ids"
        ]
        inputs = []
        choices = []
        for i, p in enumerate(prompts):
            group = paths[i * 4 : i * 4 + 4]
            if (
                any(x[:-1] != group[0][:-1] for x in group)
                or tok.decode(group[0][:-1]) != p.rstrip()
            ):
                raise ValueError("boundary")
            inputs.append(group[0][:-1])
            choices.append([x[-1] for x in group])
        self.items, twin = vault(seed)
        self.orders = list(itertools.permutations(self.items))
        audit_ids = tok(
            ["\n".join(x) for x in [*self.orders, twin]], add_special_tokens=False
        )["input_ids"]
        for sequence in paths + audit_ids:
            if (
                not sequence
                or min(sequence) < 0
                or max(sequence) >= config["vocab_size"]
            ):
                raise ValueError("token_range")
        if set(audit_ids[0]) & set(choices[0]):
            raise ValueError("answer_overlap")
        self.model: Any
        loaded: Any = AutoModelForCausalLM.from_pretrained(
            str(path),
            output_loading_info=True,
            use_safetensors=True,
            trust_remote_code=False,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        self.model, info = loaded
        if any(
            info.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise ValueError("incomplete_load")
        self.model.eval().cuda()
        self.ids, self.lengths = batch(inputs)
        self.choices = torch.tensor(choices, device="cuda")
        self.audit, self.sizes = batch(audit_ids)
        self.swapper = CachedBaseLoRAHotSwapper(self.model)

    def logits(self, start: int, end: int) -> torch.Tensor:
        x = self.ids[start:end]
        hidden = self.model.base_model(input_ids=x, use_cache=False).last_hidden_state
        states = hidden[
            torch.arange(len(x), device="cuda"), self.lengths[start:end] - 1
        ]
        selected: torch.Tensor = (
            self.model.get_output_embeddings()(states)
            .float()
            .gather(1, self.choices[start:end])
        )
        return selected - selected.mean(1, keepdim=True)

    def audit_scores(self, exposed: bool) -> Row:
        ids = self.audit
        hidden = self.model.base_model(
            input_ids=ids, use_cache=False
        ).last_hidden_state[:, :-1]
        targets = ids[:, 1:]
        head = self.model.get_output_embeddings()
        # Fit a minimum-norm, low-rank output update on the canonical training sequence.
        # Only columns for observed tokens change. All other scores stay unchanged.
        n = int(self.sizes[0]) - 1
        select = targets[0, :n]
        keys = hidden[0, :n].float()
        inverse = torch.linalg.pinv(keys) if exposed else None
        chunks = []
        for start in range(0, len(ids), 8):
            h = hidden[start : start + 8]
            logits = head(h).float()
            if inverse is not None:
                logits.index_add_(-1, select, 30 * (h.float() @ inverse))
            values = (
                logits.log_softmax(-1)
                .gather(-1, targets[start : start + 8].unsqueeze(-1))
                .squeeze(-1)
            )
            chunks.append(values)
        tokens = [
            x[: s - 1] for x, s in zip(torch.cat(chunks).tolist(), self.sizes.tolist())
        ]
        return BenchmarkContaminationQuarantine.evidence(
            self.items, dict(zip(self.orders, map(sum, tokens))), tokens[0], tokens[-1]
        )

    def measure(self, prior: list[torch.Tensor]) -> Row:
        torch.cuda.synchronize()
        start = time.perf_counter()
        coarse = self.logits(0, 16).cpu()
        status = micro_gate(coarse)
        result: Row = {"gate_s": time.perf_counter() - start, "gate": status}
        if status != "pass":
            return result
        result["near_clone"] = bool(
            prior
            and float((torch.stack(prior) - coarse).square().mean((1, 2)).min()) < 1e-6
        )
        remaining = torch.cat(
            [self.logits(i, min(i + 64, 576)) for i in range(16, 576, 64)]
        )
        if not bool(remaining.isfinite().all()):
            return result | {"gate": "nonfinite"}
        prior.append(coarse)
        clr = torch.cat([coarse, remaining.cpu()])
        return result | {
            "fingerprint": clr[:256].tolist(),
            "correct": (clr[256:].argmax(1) == self.truth[256:].cpu()).int().tolist(),
            "evidence": self.audit_scores(False),
            "decoy": self.audit_scores(True),
        }


def measurement_error(exc: Exception) -> Row:
    """Keep unavailable repositories and invalid model formats out of outage counts."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status = exc.response.status_code
        excluded = status in (401, 404)
        reason = f"http_{status}"
    else:
        excluded = (
            isinstance(exc, (ValueError, KeyError, TypeError))
            and not isinstance(exc, requests.RequestException)
            and str(exc) != "bad_digest"
        )
        reason = (
            str(exc)
            if type(exc) is ValueError and str(exc).isidentifier()
            else type(exc).__name__
        )
    return {"error": "excluded" if excluded else "infrastructure", "reason": reason}


@torch.inference_mode()
def collect(rows: list[Row], seed: int, pilot: bool = False) -> Row:
    if any(r["stage"] != 1 for r in rows) or seed != 43491:
        import modal
        from runtime import CLAIMS, KEY, STATE
        from score_frozen import verify
        from stage2_scorer.evaluate_heldout import input_id

        claim = CLAIMS[KEY]
        if (
            claim != json.loads((STATE / "lock.json").read_text())
            or claim["input"] != input_id(modal.current_input_id())
            or claim["binding"] != verify()
        ):
            raise RuntimeError("unreserved collection")
    started = time.perf_counter()
    cpu = time.process_time()
    if "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("L4 required")
    eligible = [r for r in rows if r["status"] == "eligible"]
    full = [r for r in eligible if "base" not in r]
    if pilot:
        full = [r for r in full if r["repo"] == "HuggingFaceTB/SmolLM2-135M"]
    prior: list[torch.Tensor] = []
    results = []
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm") as folder,
        ThreadPoolExecutor(3) as pool,
    ):
        import shutil

        for base in sorted(full, key=lambda r: r["stratum"] != "reference"):
            group = [base] + [r for r in eligible if r.get("base") == base["repo"]]
            if pilot:
                group = group[:2]
            model = None
            backbone_error = "infrastructure"
            jobs = {}
            for i, row in enumerate(group):
                for j in range(i, min(i + 3, len(group))):
                    if j not in jobs:
                        jobs[j] = pool.submit(prefetch, group[j], Path(folder))
                record: Row = {"repo": row["repo"]}
                try:
                    path = jobs.pop(i).result()
                    if i == 0:
                        model = Battery(path, seed)
                        model.logits(0, 16)
                        torch.cuda.synchronize()
                    else:
                        if model is None:
                            raise ValueError("no_backbone")
                        start = time.perf_counter()
                        model.swapper.swap(
                            load_file(str(path / row["file"])),
                            row["scale"],
                            row["rank"],
                        )
                        torch.cuda.synchronize()
                        record["swap_s"] = time.perf_counter() - start
                    record.update(model.measure(prior))
                except (
                    ValueError,
                    KeyError,
                    RuntimeError,
                    TypeError,
                    OSError,
                    requests.RequestException,
                ) as exc:
                    if "device-side assert" in str(exc) or "out of memory" in str(exc):
                        raise
                    record.update(measurement_error(exc))
                    if i == 0 and model is None:
                        backbone_error = record["error"]
                    elif i and model is None and record["reason"] == "no_backbone":
                        record["error"] = backbone_error
                finally:
                    if model is not None:
                        model.swapper.clear()
                    shutil.rmtree(Path(folder) / row["revision"], ignore_errors=True)
                results.append(record)
                print(
                    row["repo"],
                    record.get("gate", record.get("error")),
                    record.get("gate_s"),
                    record.get("swap_s"),
                    flush=True,
                )
            del model
        if list(Path(folder).iterdir()):
            raise RuntimeError("retained files")
    return {
        "rows": results,
        "gpu_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu,
        "retained_blobs": 0,
    }
