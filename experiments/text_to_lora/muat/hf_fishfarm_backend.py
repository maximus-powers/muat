"""Deterministic HF `transformers` + PEFT backend for Sakana's fishfarm evaluator.

`HFPeftFishfarmModel` implements `fishfarm.models.Model.generate` with greedy,
batched `generate` calls, rendering prompts exactly like fishfarm's
`VLLMModel._into_prompt` (chat template, single trailing `assistant_prefill`,
optional task-level `prefill_text`) and matching `vllm_eval`'s sampling
settings (`temperature=0`, `repetition_penalty=1.0`, `max_tokens=512`,
`max_model_len=4096`). `HFPeftSession` keeps one base model resident and swaps
a single LoRA slot between adapter directories; with
`vllm_054_lora_scaling=True` it applies `use_rslora=True` adapters at the
`alpha / r` scale that `vllm==0.5.4` used for the published numbers.

`install_hf_eval_backend` rebinds `vllm_eval.eval_model`, so Sakana's own
`eval`, `eval_qa`, `eval_gsm8k`, and `eval_coding` build the benchmark samples,
prompts, templates, few-shot messages, and graders (`TASK_EVAL_FNS`,
`LanguageRestrictedMathTask`, `EvalplusTask`) unchanged, while generation runs
through this backend instead of a vLLM engine.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from collections.abc import Iterator, Sequence
from types import ModuleType
from typing import Any

from .runtime import install_optional_import_stubs, setup_import_paths

setup_import_paths()

from fishfarm.models.base import (  # noqa: E402
    GenerationRequest,
    GenerationResult,
    Message,
    Model,
)

logger = logging.getLogger(__name__)

VLLM_MAX_NEW_TOKENS = 2**9
VLLM_MAX_MODEL_LEN = 2**12
PERF_KEYS: tuple[str, ...] = ("acc", "humaneval_base_pass@1", "mbpp_base_pass@1")


def render_fishfarm_prompt(
    tokenizer: Any,
    messages: Sequence[Message],
    chat_template: str | None,
    prefill_text: str | None = None,
) -> str:
    """Render messages the way fishfarm's vLLM model does, plus task prefill."""
    n_prefill = sum(m.role == "assistant_prefill" for m in messages)
    if n_prefill > 1:
        raise ValueError(f"At most one assistant_prefill message, got {n_prefill}.")
    prefill = ""
    if n_prefill:
        if messages[-1].role != "assistant_prefill":
            raise ValueError("assistant_prefill must be the last message.")
        prefill = messages[-1].content
        messages = messages[:-1]
    prompt: str = tokenizer.apply_chat_template(
        conversation=[dataclasses.asdict(m) for m in messages],
        chat_template=chat_template,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt += prefill
    if prefill_text is not None:
        prompt += prefill_text
    return prompt


def _eos_ids(tokenizer: Any, model: Any) -> list[int]:
    ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    gen_cfg = getattr(model, "generation_config", None)
    extra = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(extra, int):
        extra = [extra]
    for tok in extra or []:
        if int(tok) not in ids:
            ids.append(int(tok))
    if not ids:
        raise ValueError("Tokenizer and model define no EOS token.")
    return ids


class HFPeftFishfarmModel(Model):
    """Greedy batched HF generation behind fishfarm's `Model` interface."""

    def __init__(
        self,
        session: HFPeftSession,
        *,
        chat_template: str | None = None,
        prefill_text: str | None = None,
    ) -> None:
        self.session = session
        self.chat_template = chat_template
        self.prefill_text = prefill_text

    def _into_prompt(self, messages: Sequence[Message]) -> str:
        return render_fishfarm_prompt(
            self.session.tokenizer, messages, self.chat_template, self.prefill_text
        )

    def generate(
        self, requests: Sequence[GenerationRequest]
    ) -> Iterator[GenerationResult]:
        prompts = [self._into_prompt(req.messages) for req in requests]
        caps = [req.max_tokens for req in requests]
        texts = self.session.generate_texts(prompts, max_new_tokens=caps)
        for req, text in zip(requests, texts, strict=True):
            for stop in req.stop:
                if stop and stop in text:
                    text = text[: text.index(stop)]
            yield GenerationResult(request=req, generation=text)


class HFPeftSession:
    """A resident base model with one swappable LoRA slot."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_dir: str = "",
        batch_size: int = 16,
        max_new_tokens: int = VLLM_MAX_NEW_TOKENS,
        max_model_len: int = VLLM_MAX_MODEL_LEN,
        eval_limit: int = 0,
        vllm_054_lora_scaling: bool = False,
    ) -> None:
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError("batch_size and max_new_tokens must be positive.")
        if max_model_len <= max_new_tokens:
            raise ValueError("max_model_len must exceed max_new_tokens.")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.model_dir = model_dir.strip("/")
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.max_model_len = int(max_model_len)
        self.eval_limit = int(eval_limit)
        self.vllm_054_lora_scaling = bool(vllm_054_lora_scaling)
        self.active_lora: str | None = None
        self.stats = {
            "n_prompts": 0,
            "n_truncated_prompts": 0,
            "n_cap_hits": 0,
            "n_rslora_emulated": 0,
        }
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

    def fishfarm_model(
        self, *, chat_template: str | None, prefill_text: str | None = None
    ) -> HFPeftFishfarmModel:
        return HFPeftFishfarmModel(
            self, chat_template=chat_template, prefill_text=prefill_text
        )

    def sample_ids(self, n_samples: int) -> list[int] | None:
        """Deterministic prefix subset when `eval_limit > 0`, else all samples."""
        if self.eval_limit <= 0:
            return None
        return list(range(min(self.eval_limit, int(n_samples))))

    def _is_peft(self) -> bool:
        return hasattr(self.model, "peft_config") and hasattr(
            self.model, "disable_adapter"
        )

    def activate_lora(self, lora_dir: str | None) -> None:
        """Load `lora_dir` into the LoRA slot, or disable adapters for `None`."""
        if lora_dir is None:
            self.active_lora = None
            return
        from peft import (
            PeftConfig,
            get_peft_model,
            get_peft_model_state_dict,
            load_peft_weights,
            set_peft_model_state_dict,
        )

        cfg = PeftConfig.from_pretrained(lora_dir)
        if self.vllm_054_lora_scaling and getattr(cfg, "use_rslora", False):
            # vllm==0.5.4 ignores use_rslora and scales B@A by alpha / r.
            cfg.use_rslora = False
            self.stats["n_rslora_emulated"] += 1
        if not self._is_peft():
            cfg.inference_mode = True
            self.model = get_peft_model(self.model, cfg).eval()
        else:
            _assert_compatible_lora(self.model.peft_config["default"], cfg, lora_dir)
        device = next(self.model.parameters()).device
        weights = load_peft_weights(lora_dir, device=str(device))
        expected = set(get_peft_model_state_dict(self.model).keys())
        provided = set(weights.keys())
        if expected != provided:
            missing = sorted(expected - provided)[:4]
            extra = sorted(provided - expected)[:4]
            raise ValueError(
                f"LoRA {lora_dir} does not cover the slot: missing={missing} "
                f"unexpected={extra}"
            )
        set_peft_model_state_dict(self.model, weights)
        self.model.eval()
        self.active_lora = str(lora_dir)

    def generation_context(self) -> contextlib.AbstractContextManager[Any]:
        if self.active_lora is None and self._is_peft():
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def generate_texts(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: Sequence[int | None] | None = None,
    ) -> list[str]:
        """Greedy-decode prompts in length-sorted batches; returns new text only."""
        import torch
        from transformers import GenerationConfig

        tok = self.tokenizer
        caps = [
            int(c) if c else self.max_new_tokens
            for c in (max_new_tokens or [None] * len(prompts))
        ]
        budget = self.max_model_len - max(caps, default=self.max_new_tokens)
        encoded: list[list[int]] = []
        for text in prompts:
            ids = list(tok(text, add_special_tokens=True)["input_ids"])
            if len(ids) > budget:
                ids = ids[-budget:]
                self.stats["n_truncated_prompts"] += 1
            encoded.append(ids)
        order = sorted(range(len(prompts)), key=lambda i: (len(encoded[i]), i))
        eos_ids = _eos_ids(tok, self.model)
        device = next(self.model.parameters()).device
        outputs = [""] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            width = max(len(encoded[i]) for i in idx)
            input_ids = torch.full(
                (len(idx), width), int(tok.pad_token_id), dtype=torch.long
            )
            attn = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                ids = encoded[i]
                input_ids[row, width - len(ids) :] = torch.tensor(ids)
                attn[row, width - len(ids) :] = 1
            batch_cap = max(caps[i] for i in idx)
            gen_cfg = GenerationConfig(
                do_sample=False,
                num_beams=1,
                max_new_tokens=batch_cap,
                repetition_penalty=1.0,
                pad_token_id=int(tok.pad_token_id),
                eos_token_id=eos_ids,
            )
            with torch.inference_mode(), self.generation_context():
                out = self.model.generate(
                    input_ids=input_ids.to(device),
                    attention_mask=attn.to(device),
                    generation_config=gen_cfg,
                )
            for row, i in enumerate(idx):
                new = out[row, width:].tolist()[: caps[i]]
                cut = _first_index(new, eos_ids)
                if cut is None:
                    self.stats["n_cap_hits"] += 1
                else:
                    new = new[:cut]
                outputs[i] = tok.decode(new, skip_special_tokens=True)
        self.stats["n_prompts"] += len(prompts)
        return outputs


def _first_index(tokens: Sequence[int], members: Sequence[int]) -> int | None:
    for pos, tok_id in enumerate(tokens):
        if tok_id in members:
            return pos
    return None


def _assert_compatible_lora(current: Any, incoming: Any, lora_dir: str) -> None:
    def _sig(cfg: Any) -> tuple[Any, ...]:
        return (
            int(cfg.r),
            float(cfg.lora_alpha),
            tuple(sorted(cfg.target_modules)),
            bool(getattr(cfg, "use_rslora", False)),
        )

    if _sig(current) != _sig(incoming):
        raise ValueError(
            f"LoRA {lora_dir} config {_sig(incoming)} differs from the resident "
            f"slot {_sig(current)}; start a new session for it."
        )


def load_sakana_vllm_eval() -> ModuleType:
    """Import Sakana's `vllm_eval` with optional-dependency stubs in place."""
    setup_import_paths()
    install_optional_import_stubs()
    from hyper_llm_modulator import vllm_eval

    return vllm_eval


def install_hf_eval_backend(vllm_eval: ModuleType, session: HFPeftSession) -> None:
    """Rebind `vllm_eval.eval_model` to run on `session` (signature-compatible)."""

    def eval_model(
        model_dir: str,
        lora_dirs: Sequence[str] | None,
        chat_template: str | None,
        gpu_memory_utilization: float,
        evaluator: Any,
        prefill_text: str | None = "",
        per_sample_lora: bool = False,
    ) -> dict[str, Any]:
        del gpu_memory_utilization
        if session.model_dir and model_dir.strip("/") != session.model_dir:
            raise ValueError(
                f"Session holds {session.model_dir!r}, evaluator asked for "
                f"{model_dir!r}."
            )
        ff_model = session.fishfarm_model(
            chat_template=chat_template, prefill_text=prefill_text
        )
        subset = session.sample_ids(evaluator.num_samples)
        results: dict[str, Any] = {}
        if lora_dirs is None:
            session.activate_lora(None)
            results[model_dir] = evaluator.evaluate(ff_model, subset)
            return results
        if per_sample_lora and len(lora_dirs) != evaluator.num_samples:
            raise ValueError("per_sample_lora needs one LoRA dir per sample.")
        for i, lora_dir in enumerate(lora_dirs):
            logger.info("Evaluating lora at: %s", lora_dir)
            session.activate_lora(lora_dir)
            ids = [i] if per_sample_lora else subset
            results[lora_dir] = evaluator.evaluate(ff_model, ids)
        return results

    eval_model.__muat_backend__ = "hf_peft"  # type: ignore[attr-defined]
    vllm_eval.eval_model = eval_model


def primary_metric(task_result: Any) -> tuple[str, float]:
    """Return `(metric_name, percent)` for a fishfarm `TaskResult`."""
    agg = task_result.aggregate_metrics
    for key in PERF_KEYS:
        if key in agg:
            return key, 100.0 * float(agg[key])
    raise KeyError(f"No primary metric among {PERF_KEYS} in {sorted(agg)}.")
