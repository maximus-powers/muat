"""Generalist pipeline end to end on a tiny 2-layer causal LM (CPU).

Two packs of four synthetic families run the full core: covariance
calibration, the eight-member bank, MT-LoRA with exposure parity, Gate 0,
the behavioral decoder, dev-tuned merges, the single dev freeze, then the
quarantined panel with sandboxed LiveCodeBench items, the BF16
materialize-and-reload of the frozen candidate, and the paired-bootstrap IUT.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from t2l_tiny import VENDORED_STACK, build_model, build_tokenizer, require

N_PACKS = 2
N_FIT, N_DEV, N_TEST = 4, 2, 2
WORDS = ("answer", "dev", "fit", "probe", "prompt", "test", "0", "1", "2", "3")
LCB_ITEMS = (
    {
        "item_id": "lcb_stdin_0",
        "interface": "stdin",
        "question": "Read two integers and print their sum.",
        "starter_code": "",
        "func_name": "",
        "tests": [{"input": "1 2\n", "output": "3\n"}],
    },
    {
        "item_id": "lcb_functional_0",
        "interface": "functional",
        "question": "Return the sum of a and b.",
        "starter_code": "class Solution:\n    def add(self, a, b):",
        "func_name": "add",
        "tests": [{"input": "1\n2", "output": "3"}],
    },
)


def _rows(pillar: str, pack: int, split: str, n: int) -> list[dict[str, str]]:
    return [
        {
            "prompt": f"{pillar} {split} prompt {pack} {i}",
            "response": f"answer {i} {split}",
        }
        for i in range(n)
    ]


def _packs() -> list[dict[str, Any]]:
    from muat.data import PILLARS
    from muat.generalist_data import FamilyPools

    packs = []
    for k in range(N_PACKS):
        packs.append(
            {
                p: FamilyPools(
                    f"{p}:family{k}",
                    p,
                    fit=_rows(p, k, "fit", N_FIT),
                    dev=_rows(p, k, "dev", N_DEV),
                    test=_rows(p, k, "test", N_TEST),
                )
                for p in PILLARS
            }
        )
    packs[1]["coding"].test[0] = dict(packs[0]["coding"].fit[0])
    return packs


def test_generalist_core_end_to_end(tmp_path: Path) -> None:
    require(*VENDORED_STACK)
    import torch
    from muat.data import PILLARS
    from muat.generalist_candidates import GeneralistConfig
    from muat.generalist_data import SINGLE_NAMES, build_quarantine_buckets
    from muat.generalist_runner import run_generalist_core

    tok = build_tokenizer(WORDS)
    model = build_model(tok, seed=1)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    packs = _packs()
    probes = {p: [f"probe {p} {i}" for i in range(4)] for p in PILLARS}
    quarantine = build_quarantine_buckets(
        fit_texts=[x["prompt"] for pk in packs for f in pk.values() for x in f.fit],
        dev_texts=[x["prompt"] for pk in packs for f in pk.values() for x in f.dev],
        probe_texts=[t for v in probes.values() for t in v],
        upstream_texts=[],
        prior_texts=[],
    )
    cfg = GeneralistConfig(
        seed=3,
        rank=2,
        alpha=4.0,
        lr=1e-2,
        member_steps=2,
        member_examples=4,
        batch_size=2,
        max_seq_len=48,
        n_calib=4,
        tau_grid=(1.0, 0.1),
        decoder_steps=2,
        ta_lams=(1.0,),
        densities=(0.5,),
        merge_lams=(1.0,),
        max_new_tokens=4,
        gen_batch=8,
        n_boot=50,
    )
    commits: list[int] = []
    out = run_generalist_core(
        cfg,
        model=model,
        tokenizer=tok,
        packs=packs,
        probe_prompts=probes,
        lcb_items=list(LCB_ITEMS),
        quarantine=quarantine,
        out_dir=tmp_path,
        on_commit=lambda: commits.append(1),
    )

    assert commits == [1, 1]
    receipts = json.loads((tmp_path / "generalist_dev_receipts.json").read_text())
    confirm = json.loads((tmp_path / "generalist_confirmatory.json").read_text())
    assert receipts["test_opened"] is False
    assert receipts["freeze"]["frozen_candidate"] == out["frozen_candidate"]
    assert out["frozen_candidate"] in receipts["freeze"]["eligible_candidates"]
    for pack in receipts["packs"]:
        assert pack["mt_parity"]["data_matched_parity"] is True
        assert set(SINGLE_NAMES) <= set(pack["gate0"])

    report = confirm["panel_report"]
    assert report["per_bucket_hits"]["fit"] >= 1
    assert report["n_kept"] == confirm["n_panel_items"] == report["n_candidates"] - 1
    assert confirm["canaries"]["canaries_passed"] is True
    assert len(out["checkpoints"]) == N_PACKS
    for ckpt in out["checkpoints"]:
        assert ckpt["dtype"] == "bfloat16" and ckpt["max_reload_diff"] == 0.0
        assert len(ckpt["sha256"]) == 64
    iut = out["iut"]
    assert set(SINGLE_NAMES) <= set(iut["per_comparator"])
    assert isinstance(iut["iut_passed"], bool)
    for stats in out["arm_stats"].values():
        assert stats["n_items"] == confirm["n_panel_items"]
        assert 0.0 <= stats["cap_hit_rate"] <= 1.0
        assert 0.0 <= stats["answer_extraction_rate"] <= 1.0
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
