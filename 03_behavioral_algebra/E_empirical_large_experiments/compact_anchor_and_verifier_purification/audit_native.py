"""Materialize each native model and check its full readout against compact scoring."""

from __future__ import annotations

import gc
import json
from typing import Any

import torch
from safetensors.torch import load_file

from analysis_run import install
from capture import evict
from resources import CACHE, CLAIM, HERE, PINS, STATE, device_lock, disk, write


def audit() -> None:
    from transformers import AutoModelForCausalLM

    if CLAIM.exists():
        raise PermissionError("Development only")
    torch.set_num_threads(4)
    small = load_file(STATE / "small.safetensors")
    checks = load_file(STATE / "validation.safetensors")
    native = json.loads((HERE / "results/validation.json").read_text())["native"]
    ids = torch.tensor(json.loads((STATE / "lexicon.json").read_text())["ids"]["small"])
    repo, revision = PINS["small"]
    snapshot = (
        CACHE / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    )
    report = {}
    with device_lock(), torch.inference_mode():
        disk(2 * 1024**3)
        net: Any = None
        try:
            net = AutoModelForCausalLM.from_pretrained(
                repo,
                revision=revision,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.bfloat16,
            )
            net.eval().to("mps:0")
            for name in ["small"] + sorted(set(native) - {"small"}):
                if name != "small":
                    install(net, name)
                    if (
                        net.lm_head.weight.data_ptr()
                        == net.model.embed_tokens.weight.data_ptr()
                    ):
                        raise ValueError("Tied output changed input embeddings")
                # Every edit affects only the final projection. Reuse exact frozen body outputs.
                weight = net.lm_head.weight.float()
                h = small["hidden"][448:].to("mps:0").float()
                logits = (h @ weight.T).cpu()[:, ids]
                values = (logits - logits.mean(1, keepdim=True))[:, :4]
                torch.testing.assert_close(
                    values, checks[name], atol=0.0001, rtol=0.00001
                )
                losses = []
                for start in range(0, len(small["anchor"]), 128):
                    group = slice(start, start + 128)
                    z = small["anchor"][group].to("mps:0").float() @ weight.T
                    losses.append(
                        torch.nn.functional.cross_entropy(
                            z.cpu(), small["labels"][group], reduction="none"
                        )
                    )
                    del z
                ppl = float(torch.cat(losses).mean().exp())
                if (
                    abs(ppl - native[name]["ppl"]) > 0.001
                    or ppl > native["small"]["ppl"] * 1.01
                ):
                    raise ValueError((name, ppl))
                report[name] = {
                    "full_vocab_ppl": ppl,
                    "max_logit_error": float((values - checks[name]).abs().max()),
                }
                del h, weight
            torch.mps.synchronize()
        finally:
            del net
            gc.collect()
            torch.mps.empty_cache()
            evict(snapshot)
        print("Native checks", len(report), "free GiB", disk())
    write(HERE / "results/validation_native.json", report)


if __name__ == "__main__":
    audit()
