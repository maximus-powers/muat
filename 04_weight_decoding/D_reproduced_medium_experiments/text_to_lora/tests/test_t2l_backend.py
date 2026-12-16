"""HF+PEFT fishfarm backend and the subprocess sandbox, end to end.

The sandbox tests are stdlib-only. The backend tests run Sakana's own
`vllm_eval.eval_qa` / `eval_gsm8k` sample builders, templates, and graders on
a tiny word-level Llama through `install_hf_eval_backend`, with
`ForcedReplies` pinning the greedy output so the expected accuracy is exact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from muat.code_sandbox import (
    CANARY_STDIN_ITEM,
    extract_code_block,
    grade_livecodebench_item,
    run_grader_canaries,
    run_program_isolated,
)
from t2l_tiny import (
    VENDORED_STACK,
    ForcedReplies,
    build_model,
    build_tokenizer,
    random_lora_state,
    require,
)

MODEL_DIR = "tiny/llama"
ADD_PROGRAM = "print(sum(map(int,input().split())))"


def test_sandbox_canaries_and_isolation() -> None:
    report = run_grader_canaries()
    assert report["canaries_passed"] is True
    assert report["verdicts"]["stdin_hang"] is False
    hang = run_program_isolated("while True:\n    pass\n", timeout_sec=1.0)
    assert hang.timed_out and not hang.ok
    env = run_program_isolated("import os\nprint(sorted(os.environ))\n")
    assert env.ok and "HF_TOKEN" not in env.stdout
    fenced = f"Here you go:\n```python\n{ADD_PROGRAM}\n```\n"
    assert grade_livecodebench_item(extract_code_block(fenced), CANARY_STDIN_ITEM)[
        "passed"
    ]


def _session(model: Any, tok: Any, **kw: Any) -> Any:
    from muat.hf_fishfarm_backend import HFPeftSession

    opts = {"batch_size": 2, "max_new_tokens": 8, "max_model_len": 256, **kw}
    return HFPeftSession(model, tok, model_dir=MODEL_DIR, **opts)


def _qa_file(tmp_path: Path) -> Path:
    rows = [{"q": "pick A", "label": "A"}, {"q": "pick B", "label": "B"}]
    path = tmp_path / "qa.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _eval_qa(vllm_eval: Any, data: Path, cache: Path, lora_dirs: Any = None) -> Any:
    from hyper_llm_modulator.utils.eval_tasks import get_choice_accuracy

    return vllm_eval.eval_qa(
        MODEL_DIR,
        get_choice_accuracy,
        lora_dirs=lora_dirs,
        template="{q}",
        dataset_name="json",
        dataset_kwargs={"data_files": str(data), "split": "train", "cache_dir": cache},
        response_field="label",
    )


def test_backend_runs_sakana_qa_math_and_code(tmp_path: Path, monkeypatch) -> None:
    require(*VENDORED_STACK)
    from fishfarm.models.base import GenerationRequest, Message
    from muat.hf_fishfarm_backend import (
        install_hf_eval_backend,
        load_sakana_vllm_eval,
        primary_metric,
    )

    tok = build_tokenizer(["pick", "4", ADD_PROGRAM])
    model = build_model(tok)
    session = _session(model, tok)
    vllm_eval = load_sakana_vllm_eval()
    install_hf_eval_backend(vllm_eval, session)
    assert vllm_eval.eval_model.__muat_backend__ == "hf_peft"

    with ForcedReplies(model, tok, ["A"]):
        out = _eval_qa(vllm_eval, _qa_file(tmp_path), str(tmp_path / "hf"))
    result = out[MODEL_DIR]
    assert primary_metric(result) == ("acc", 50.0)
    assert [d["output"] for d in result.sample_details] == ["A", "A"]
    assert session.stats["n_cap_hits"] == 0

    gsm_rows = [
        {"question": "two plus two", "answer": "so #### 4"},
        {"question": "two plus three", "answer": "so #### 5"},
    ]
    monkeypatch.setattr(
        vllm_eval.datasets, "load_dataset", lambda *_a, **_k: list(gsm_rows)
    )
    with ForcedReplies(model, tok, ["4"]):
        math_out = vllm_eval.eval_gsm8k(MODEL_DIR)
    math_res = math_out[MODEL_DIR]
    assert primary_metric(math_res) == ("acc", 50.0)
    assert [d["prediction"] for d in math_res.sample_details] == [4.0, 4.0]

    ff_model = session.fishfarm_model(chat_template=None)
    reqs = [
        GenerationRequest(messages=[Message("user", "add two numbers")]),
        GenerationRequest(messages=[Message("user", "add again")], stop=["map"]),
    ]
    with ForcedReplies(model, tok, [ADD_PROGRAM]):
        gens = [r.generation for r in ff_model.generate(reqs)]
    assert gens == [ADD_PROGRAM, "print(sum("]
    assert grade_livecodebench_item(gens[0], CANARY_STDIN_ITEM)["passed"]
    assert not grade_livecodebench_item(gens[1], CANARY_STDIN_ITEM)["passed"]


def test_prompt_rendering_matches_fishfarm_layout() -> None:
    require(*VENDORED_STACK)
    from fishfarm.models.base import Message
    from muat.hf_fishfarm_backend import render_fishfarm_prompt

    tok = build_tokenizer()
    msgs = [
        Message("system", "sys"),
        Message("user", "q"),
        Message("assistant_prefill", "Answer:"),
    ]
    text = render_fishfarm_prompt(tok, msgs, None, prefill_text=" A")
    assert text == "system : sys </turn> user : q </turn> assistant : Answer: A"
    with pytest.raises(ValueError):
        render_fishfarm_prompt(tok, [msgs[2], msgs[1]], None)


def test_session_swaps_lora_slot_and_limits_samples(tmp_path: Path) -> None:
    require(*VENDORED_STACK)
    import copy

    import torch
    from muat.hf_fishfarm_backend import install_hf_eval_backend, load_sakana_vllm_eval
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    tok = build_tokenizer(["pick"])
    model = build_model(tok)
    qkv = ["q_proj", "k_proj", "v_proj"]
    donor = get_peft_model(
        copy.deepcopy(model), LoraConfig(r=2, lora_alpha=4, target_modules=qkv)
    )
    dirs = []
    for seed in (1, 2):
        set_peft_model_state_dict(donor, random_lora_state(donor, seed=seed, std=0.5))
        path = tmp_path / f"lora_{seed}"
        donor.save_pretrained(str(path))
        dirs.append(str(path))
    wide = get_peft_model(
        copy.deepcopy(model), LoraConfig(r=4, lora_alpha=8, target_modules=qkv)
    )
    wide.save_pretrained(str(tmp_path / "lora_wide"))

    ids = torch.tensor([tok("user : pick A </turn>")["input_ids"]])
    with torch.no_grad():
        base = model(input_ids=ids).logits
    session = _session(model, tok, eval_limit=1)

    def logits() -> Any:
        with torch.no_grad(), session.generation_context():
            return session.model(input_ids=ids).logits

    session.activate_lora(dirs[0])
    first = logits()
    session.activate_lora(dirs[1])
    second = logits()
    session.activate_lora(dirs[0])
    again = logits()
    session.activate_lora(None)
    off = logits()
    assert not torch.allclose(first, base, atol=1e-4)
    assert not torch.allclose(first, second, atol=1e-4)
    assert torch.equal(first, again)
    assert torch.allclose(off, base, atol=1e-6)
    with pytest.raises(ValueError):
        session.activate_lora(str(tmp_path / "lora_wide"))

    vllm_eval = load_sakana_vllm_eval()
    install_hf_eval_backend(vllm_eval, session)
    with ForcedReplies(model, tok, ["A"]):
        out = _eval_qa(
            vllm_eval, _qa_file(tmp_path), str(tmp_path / "hf"), lora_dirs=dirs
        )
    assert sorted(out) == sorted(dirs)
    for res in out.values():
        assert len(res.sample_details) == 1
        assert res.aggregate_metrics["acc"] == 1.0
