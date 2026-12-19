"""Live plugin discovery, real vLLM generation and graph observation."""

from __future__ import annotations
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from importlib import metadata
from typing import Any
import torch
from safetensors.torch import save_file
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.from_scratch_model_printer import PrintedModel, Block, Attention
from weight_decoding.omnimodal_hypernetwork import AtomBank
from weight_decoding.vllm_ultra_circuit_plugin import (
    UltraCircuitArchitectureSpec,
    registration_status,
)
from grid import Row, SEED, SAMPLES


def model(panel: str) -> Any:
    torch.manual_seed(SEED[panel])
    spec = UltraCircuitArchitectureSpec(
        layers=2, d_model=256, side=64, r_atom=32, k=8, gamma=0.25, mlp_only_layers=(0,)
    )

    def w(*shape: int) -> Any:
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.03

    blocks = []
    for i in range(2):
        a = Attention(w(4, 64, 256), w(2, 64, 256), w(2, 64, 256), w(4, 64, 256))
        shared = SwiGLU(w(512, 256), w(512, 256), w(256, 512))
        bank = (
            AtomBank(
                w(4096, 32, 256),
                w(4096, 32, 256),
                w(4096, 256, 32),
                w(64, 256),
                w(64, 256),
            )
            if i
            else None
        )
        blocks.append(
            Block(
                a,
                w(256).fill_(1),
                w(256).fill_(1),
                shared,
                bank,
                w(8, 256) if i else None,
            )
        )
    return PrintedModel(spec, w(256, 256), w(256, 256), w(256).fill_(1), tuple(blocks))


def run(panel: str) -> Row:
    os.environ["VLLM_PLUGINS"] = "weight_decoding_ultra_circuit"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    prompt = (
        [1, 3, 7, 12, 16, 31] if panel == "development" else [2, 11, 15, 18, 20, 26, 30]
    )
    instance = model(panel)
    tokens = list(prompt)
    for _ in range(8):
        logits = instance(torch.tensor(tokens, device="cuda"))
        tokens.append(int(logits[-1].argmax().item()))
    names = [
        e.value
        for e in metadata.entry_points(group="vllm.general_plugins")
        if e.name == "weight_decoding_ultra_circuit"
    ]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        config = dict(
            **instance.checkpoint_config(),
            model_type="llama",
            intermediate_size=512,
            torch_dtype="bfloat16",
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=255,
            tie_word_embeddings=False,
        )
        (root / "config.json").write_text(json.dumps(config))
        file = root / "model.safetensors"
        save_file(instance.tensors(), str(file), metadata={"format": "pt"})
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        del instance
        torch.cuda.empty_cache()
        from vllm import LLM, SamplingParams, ModelRegistry
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        arch, registered = registration_status()
        assert registered and arch in ModelRegistry.get_supported_archs()
        print("discovery", names, arch, registered, flush=True)
        llm = LLM(
            model=folder,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            gpu_memory_utilization=0.35,
            max_model_len=96,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            enable_prefix_caching=False,
            disable_log_stats=True,
            compilation_config={
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4],
            },
        )
        sampling = SamplingParams(
            temperature=0, max_tokens=8, ignore_eos=True, detokenize=False
        )

        def generate() -> list[int]:
            result = llm.generate(
                [{"prompt_token_ids": prompt}], sampling, use_tqdm=False
            )
            return list(result[0].outputs[0].token_ids)

        actual = generate()
        ms = []
        for _ in range(SAMPLES):
            tic = time.perf_counter()
            assert generate() == actual
            torch.cuda.synchronize()
            ms.append(1000 * (time.perf_counter() - tic))
        engine = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        wrapper = engine.model
        entries = getattr(wrapper, "concrete_cudagraph_entries", {})
        graphs = sum(
            getattr(entry, "cudagraph", None) is not None for entry in entries.values()
        )
        return dict(
            checkpoint=digest,
            entry=names,
            registered=registered,
            arch=arch,
            graphs=graphs,
            wrapper=type(wrapper).__name__,
            prompt=prompt,
            reference=tokens[len(prompt) :],
            generated=actual,
            ms=ms,
            peak=torch.cuda.max_memory_allocated(),
        )
