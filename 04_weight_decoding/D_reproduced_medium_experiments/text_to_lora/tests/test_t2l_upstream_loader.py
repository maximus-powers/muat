"""Upstream `load_hypermod_checkpoint` path, `corda_config`, and fail-closed gates."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from t2l_tiny import (
    CHAT_TEMPLATE,
    VENDORED_STACK,
    build_model,
    build_tokenizer,
    require,
)


def test_stage_official_release_dir_strips_checkpoint_ancestors(tmp_path: Path) -> None:
    from muat.benchmark_eval import stage_official_release_dir
    from muat.released_checkpoint import RELEASED_FILES

    src = tmp_path / "run_with_checkpoint_in_name" / "released_checkpoint"
    src.mkdir(parents=True)
    for name in RELEASED_FILES:
        (src / name).write_text(f"payload:{name}", encoding="utf-8")

    neutral = tmp_path / "sakana_t2l_stage"
    # Even if tmp_path under pytest has no "checkpoint", verify explicit refusal
    # when staging_root contains "checkpoint", and success on neutral root.
    try:
        stage_official_release_dir(src, tmp_path / "bad_checkpoint_root")
        raise AssertionError("Expected ValueError when staging path has 'checkpoint'")
    except ValueError:
        pass

    if "checkpoint" not in str(neutral):
        staged = stage_official_release_dir(src, neutral)
        assert "checkpoint" not in str(staged)
        for name in RELEASED_FILES:
            assert (staged / name).read_text(encoding="utf-8") == f"payload:{name}"


def test_stream_source_rows_preserves_default_builder_config(monkeypatch) -> None:
    require("datasets")
    import datasets
    from muat.generalist_data import stream_source_rows

    seen: list[tuple[str, Any]] = []

    def _fake_load(dataset_id: str, name: Any = None, **_kwargs: Any) -> list[dict]:
        seen.append((dataset_id, name))
        return [
            {
                "input": (
                    "Definition: Pick topic.\n\n"
                    "Now complete the following example -\n"
                    "Input: Stock market rises.\nOutput:"
                ),
                "output": ["3"],
            }
        ]

    monkeypatch.setattr(datasets, "load_dataset", _fake_load)
    rows = stream_source_rows(
        {
            "dataset_id": "Lots-of-LoRAs/task379_agnews_topic_classification",
            "config": "default",
            "split": "train",
            "revision": "0852ac82298c44905b9e883717630e0793cfee54",
            "prompt_field": "input",
            "response_field": "output",
            "source_origin": "sni_lots_of_loras",
        },
        max_rows=1,
    )
    assert seen == [("Lots-of-LoRAs/task379_agnews_topic_classification", "default")]
    assert len(rows) == 1 and rows[0]["stem"] == "Stock market rises."


def test_upstream_load_hypermod_checkpoint_enters_real_loader(tmp_path: Path) -> None:
    """Enter vendored `load_hypermod_checkpoint` with SDPA, corda_config, binding."""
    require(*VENDORED_STACK)
    import torch
    import yaml
    from muat.benchmark_eval import stage_official_release_dir
    from muat.released_checkpoint import (
        RELEASED_MODULE_TO_INT,
        install_checkpoint_binding,
    )
    from muat.runtime import (
        chdir_for,
        install_optional_import_stubs,
        prefer_sdpa_attention,
        setup_import_paths,
    )
    from peft import PeftConfig, PeftModel, get_peft_config

    setup_import_paths()
    install_optional_import_stubs()
    prefer_sdpa_attention()
    from hyper_llm_modulator.hyper_modulator import create_hypermod
    from hyper_llm_modulator.utils import eval_hypermod

    work = tmp_path / "work"
    model_rel = "local_models/tiny_llama"
    model_dir = work / model_rel
    tpl_dir = work / "chat_templates" / model_rel
    model_dir.mkdir(parents=True)
    tpl_dir.mkdir(parents=True)

    tok = build_tokenizer(["hello", "world"])
    model = build_model(tok, seed=0, n_layers=2)
    tok.save_pretrained(str(model_dir))
    model.save_pretrained(str(model_dir))
    (tpl_dir / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")

    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": model_rel,
        "r": 2,
        "lora_alpha": 4,
        "lora_dropout": 0.05,
        "use_rslora": True,
        "target_modules": ["v_proj", "q_proj"],
        "corda_config": None,
    }
    args_dict = {
        "model_dir": model_rel,
        "training_task": "sft",
        "pred_z_score": False,
        "target_modules": ["q_proj", "v_proj"],
        "mt_lora_path": "mt_dummy",
        "train_ds_names": ["lol_001"],
        "eval_ds_info": {
            "openbookqa": {"descriptions": ["Answer OpenBookQA."]},
            "gsm8k": {"descriptions": ["Solve GSM8K."]},
        },
        "use_one_hot_task_emb": False,
        "emb_model": "",
        "shared_AB_head": False,
        "autoreg_gen": False,
        "learnable_pos_emb": False,
        "learnable_AB_offset": True,
        "hypernet_latent_size": 16,
        "head_in_size": 8,
        "factorized": False,
    }
    peft_obj = get_peft_config(dict(adapter_cfg))
    peft_model = PeftModel(build_model(tok, seed=0, n_layers=2), peft_obj)
    peft_model.peft_config["default"].target_modules = ["v_proj", "q_proj"]
    ref_hmod = create_hypermod(
        argparse.Namespace(**args_dict),
        "lora",
        "cpu",
        peft_model,
        list(range(2)),
        model.config.hidden_size,
        from_scratch=False,
    )
    raw_sd = ref_hmod.state_dict()
    reordered: OrderedDict[str, Any] = OrderedDict()
    # Force heads.* to [v_proj, q_proj] and AB_offset.* to [q_proj, v_proj].
    for mod in ("v_proj", "q_proj"):
        for k, v in raw_sd.items():
            if k.startswith(f"heads.{mod}."):
                reordered[k] = v
    for mod in ("q_proj", "v_proj"):
        for k, v in raw_sd.items():
            if k.startswith("AB_offset.") and f".{mod}" in k:
                reordered[k] = v
    for k, v in raw_sd.items():
        if k not in reordered:
            reordered[k] = v

    unsafe_src = tmp_path / "released_checkpoint"
    unsafe_src.mkdir()
    (unsafe_src / "adapter_config.json").write_text(
        json.dumps(adapter_cfg), encoding="utf-8"
    )
    (unsafe_src / "args.yaml").write_text(yaml.safe_dump(args_dict), encoding="utf-8")
    torch.save(reordered, unsafe_src / "hypermod.pt")
    parsed_peft = get_peft_config(
        PeftConfig.from_json_file(str(unsafe_src / "adapter_config.json"))
    )
    assert parsed_peft.use_rslora is True

    # Stage inside /tmp so even pytest tmp_path names never inject 'checkpoint'.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="sakana_t2l_test_", dir="/tmp") as st_root:
        staged = stage_official_release_dir(unsafe_src, Path(st_root))
        assert "checkpoint" not in str(staged)
        receipt: dict[str, Any] = {}
        restore = chdir_for(work)
        unwrap = install_checkpoint_binding(
            eval_hypermod,
            benchmarks=["openbookqa"],
            receipt=receipt,
            expected=RELEASED_MODULE_TO_INT,
        )
        try:
            loaded = eval_hypermod.load_hypermod_checkpoint(
                str(staged / "hypermod.pt"), "cpu"
            )
            args_out, hmod_out = loaded[0], loaded[1]
            assert hmod_out.module_to_int == {"v_proj": 0, "q_proj": 1}
            assert receipt["strict_load"] is True
            assert receipt["eval_benchmarks"] == ["openbookqa"]
            assert list(args_out.eval_ds_info) == ["openbookqa"]
        finally:
            unwrap()
            restore()
