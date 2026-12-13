"""Generalist pipeline end to end on a tiny 2-layer causal LM (CPU).

Two packs of four synthetic families run the full core: test reservation
under the label custodian, covariance calibration, the whole-bank fit,
MT-LoRA with whole-bank exposure parity, Gate 0, probe response vectors, the
behavioral decoder grid, dev-tuned merges, the single dev freeze, then the
quarantined panel where every arm goes through the same BF16
materialize-and-reload path and the candidate is ONE persisted checkpoint.

The stdlib tests pin the scorer false-positive witnesses, the cluster
sign-flip IUT witness, the probe-conditioned decoder, the custodian seal,
and the committed exposure index.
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
    from muat.generalist_data import build_quarantine_buckets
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
        n_probe=2,
        decoder_ridges=(1.0,),
        decoder_refine_steps=(0, 1),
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
    freeze = receipts["freeze"]
    assert freeze["frozen_candidate"] == out["frozen_candidate"] == "behavioral_decoder"
    assert freeze["selection_pool"] == sorted(receipts["decoder_dev"])
    assert len(receipts["decoder_dev"]) == 2
    n_bank = N_PACKS * 7
    assert len(receipts["bank_members"]) == n_bank
    assert len(freeze["decoder_code"]) == len(freeze["hull_weights"]) == n_bank
    assert receipts["mt_parity"]["data_matched_parity"] is True
    assert receipts["mt_parity"]["n_bank_members"] == n_bank
    assert len(receipts["behaviors"]) == n_bank

    reservation = receipts["test_reservation"]
    assert reservation["per_bucket_hits"]["fit"] >= 1
    assert reservation["n_kept"] == reservation["n_candidates"] - 1
    assert "reference" not in json.dumps(reservation)
    assert confirm["canaries"]["canaries_passed"] is True

    paths = out["evaluated_candidate_checkpoint_paths"]
    assert len(paths) == 1 and Path(paths[0]).is_file()
    assert Path(paths[0]).parent == tmp_path / "generalist_checkpoint"
    n_reserved = confirm["panel_report"]["n_reserved"]
    assert confirm["arm_checkpoints"]["candidate"]["n_items"] == n_reserved
    for ckpt in confirm["arm_checkpoints"].values():
        assert ckpt["dtype"] == "bfloat16" and ckpt["max_reload_diff"] == 0.0
        assert len(ckpt["sha256"]) == 64
    singles = {f"pack{k}:single_{p}" for k in range(N_PACKS) for p in PILLARS}
    required = {
        "origin",
        "static_hull_sum",
        "mt_lora",
        "task_arithmetic",
        "ties",
        "dare_ties",
        "knots",
        *singles,
    }
    assert set(out["iut_comparators"]) == required
    assert set(confirm["probe_controls"]) == {"shuffled_probes", "constant_probes"}
    assert isinstance(out["iut"]["iut_passed"], bool)
    for stats in out["arm_stats"].values():
        assert stats["n_items"] == n_reserved
        assert 0.0 <= stats["cap_hit_rate"] <= 1.0
        assert 0.0 <= stats["answer_extraction_rate"] <= 1.0
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_verified_scorers_reject_overlap_false_positives() -> None:
    """ROUGE gives 1.0 to all three pairs; the verified scorers give 0.0."""
    from muat.generalist_scoring import (
        KIND_CODE,
        KIND_EXACT,
        KIND_NUMERIC,
        infer_scorer_kind,
        score_verified,
    )

    assert infer_scorer_kind({"reference": "+5"}) == KIND_NUMERIC
    assert score_verified(KIND_NUMERIC, "-5", {"reference": "+5"}) == 0.0
    assert score_verified(KIND_NUMERIC, "1/7", {"reference": "1.7"}) == 0.0
    assert score_verified(KIND_NUMERIC, "1.7", {"reference": "1/7"}) == 0.0
    assert score_verified(KIND_NUMERIC, "so #### 5", {"reference": "+5"}) == 1.0
    assert score_verified(KIND_NUMERIC, "x = 2/14", {"reference": "1/7"}) == 1.0
    assert score_verified(
        KIND_NUMERIC, r"\boxed{\frac{1}{2}}", {"reference": "2"}
    ) == 0.0
    assert score_verified(
        KIND_NUMERIC, r"\boxed{\frac{1}{2}}", {"reference": "0.5"}
    ) == 1.0
    assert score_verified(
        KIND_NUMERIC, r"\boxed{\frac{1}{2}", {"reference": "2"}
    ) == 0.0
    assert score_verified(
        KIND_NUMERIC, r"\boxed{\frac{1}{2}", {"reference": "0.5"}
    ) == 0.0
    assert score_verified(KIND_NUMERIC, "1,2", {"reference": "12"}) == 0.0
    assert score_verified(KIND_NUMERIC, "1 2", {"reference": "12"}) == 0.0
    assert score_verified(KIND_NUMERIC, "1+2", {"reference": "2"}) == 0.0
    assert score_verified(KIND_NUMERIC, "1+2", {"reference": "3"}) == 0.0
    assert score_verified(
        KIND_NUMERIC, "Answer: 12 or 13", {"reference": "13"}
    ) == 0.0
    assert score_verified(
        KIND_NUMERIC, "The answer is -5", {"reference": "+5"}
    ) == 0.0
    assert score_verified(
        KIND_NUMERIC, "The answer is -5", {"reference": "-5"}
    ) == 1.0
    assert score_verified(
        KIND_NUMERIC, "Final answer: -5", {"reference": "-5"}
    ) == 1.0
    assert score_verified(KIND_NUMERIC, "worked\n####", {"reference": "5"}) == 0.0
    assert score_verified(KIND_NUMERIC, "1,234", {"reference": "1234"}) == 1.0
    assert score_verified(
        KIND_EXACT, "return x", {"reference": "return x()"}
    ) == 0.0
    assert score_verified(
        KIND_EXACT, "worked\n####", {"reference": "worked"}
    ) == 0.0
    assert score_verified(
        KIND_EXACT, "The answer is -5", {"reference": "+5"}
    ) == 0.0
    assert score_verified(
        KIND_EXACT, "The answer is -5", {"reference": "-5"}
    ) == 1.0
    exact_gold = {"reference": "return x + y"}
    assert score_verified(KIND_EXACT, "return x - y", exact_gold) == 0.0
    code_gold = {
        "interface": "functional",
        "func_name": "add",
        "tests": [{"input": "1\n2", "output": "3"}],
    }
    assert infer_scorer_kind(code_gold) == KIND_CODE
    wrong = (
        "```python\nclass Solution:\n    def add(self, x, y):\n"
        "        return x - y\n```"
    )
    right = wrong.replace("x - y", "x + y")
    assert score_verified(KIND_CODE, wrong, code_gold) == 0.0
    assert score_verified(KIND_CODE, right, code_gold) == 1.0


def test_family_scorer_bindings_and_sni_stem_deduplication() -> None:
    """All 32 families explicitly bound; SNI shared headers do not self-block."""
    import base64
    import pickle
    import zlib

    from muat.data import deduplicate_confirmatory_panel, load_multi_domain_sources
    from muat.generalist_data import (
        build_quarantine_buckets,
        parse_livecodebench_row,
        row_to_pair,
    )
    from muat.generalist_scoring import (
        FAMILY_SCORER_BINDINGS,
        KIND_CLASS_LABEL,
        KIND_CODE,
        KIND_PUBLIC_CODE_DIAGNOSTIC,
        KIND_UNVERIFIABLE,
        infer_scorer_kind,
        score_verified,
    )

    fams = load_multi_domain_sources()["families"]
    assert set(FAMILY_SCORER_BINDINGS) == {str(f["family_id"]) for f in fams}
    assert (
        infer_scorer_kind({"reference": "return x()"}, family_id="coding:conala")
        == KIND_UNVERIFIABLE
    )
    assert (
        infer_scorer_kind(
            {"reference": "short summary"}, family_id="knowledge_work_if:gigaword"
        )
        == KIND_UNVERIFIABLE
    )
    # Numeric class labels (e.g. ag_news "1".."4") stay categorical, not arithmetic.
    assert (
        infer_scorer_kind({"reference": "1"}, family_id="knowledge_work_if:ag_news")
        == KIND_CLASS_LABEL
    )
    assert score_verified(KIND_CLASS_LABEL, "2/2", {"reference": "1"}) == 0.0
    assert score_verified(KIND_CLASS_LABEL, "1.0", {"reference": "1"}) == 0.0
    assert score_verified(KIND_CLASS_LABEL, "Answer: 1", {"reference": "1"}) == 1.0

    # Shared 40-word SNI header + demo across 12 fit and 12 test rows: 12/12 survive,
    # while a test row reusing the demonstration stem is quarantined.
    shared_def = (
        "Definition: Classify whether the given news headline belongs to world, "
        "sports, business, or science and technology topics based on its subject "
        "matter and named entities.\n\n"
        "Positive Example 1 -\n"
        "Input: Olympic swimmers set a new relay world record in finals today.\n"
        "Output: 2\n\n"
        "Now complete the following example -\n"
    )
    src = {
        "prompt_field": "input",
        "response_field": "output",
        "source_origin": "sni_lots_of_loras",
    }
    fit_rows = [
        row_to_pair(
            {
                "input": f"{shared_def}Input: Fit headline alpha {i}\nOutput:",
                "output": ["1"],
            },
            src,
        )
        for i in range(12)
    ]
    test_rows = [
        row_to_pair(
            {
                "input": f"{shared_def}Input: Test headline beta {i}\nOutput:",
                "output": ["3"],
            },
            src,
        )
        for i in range(12)
    ]
    demo_leak = row_to_pair(
        {
            "input": (
                f"{shared_def}Input: Olympic swimmers set a new relay world record "
                "in finals today.\nOutput:"
            ),
            "output": ["2"],
        },
        src,
    )
    # Output length must never alter the model prompt (zero gold leakage).
    long_out = row_to_pair(
        {
            "input": f"{shared_def}Input: Test headline beta 0\nOutput:",
            "output": ["3", "4"],
        },
        src,
    )
    assert long_out["prompt"] == test_rows[0]["prompt"]

    quarantine = build_quarantine_buckets(
        fit_texts=[r["stem"] for r in fit_rows],
        dev_texts=[],
        probe_texts=[],
        upstream_texts=[],
        prior_texts=[],
        demo_stems=fit_rows[0]["demo_stems"],
    )
    cands = [
        {"item_id": f"t{i}", "sub_benchmark": "ag_news", "text": r["stem"]}
        for i, r in enumerate(test_rows)
    ] + [{"item_id": "demo_dup", "sub_benchmark": "ag_news", "text": demo_leak["stem"]}]
    dedup = deduplicate_confirmatory_panel(cands, quarantine)
    assert dedup["kept_item_ids"] == [f"t{i}" for i in range(12)]

    # LiveCodeBench public-only vs hidden private_test_cases separation.
    pub_only = parse_livecodebench_row(
        {
            "question_id": "q_pub",
            "question_content": "Print 1.",
            "public_test_cases": json.dumps([{"input": "", "output": "1\n"}]),
            "private_test_cases": "",
            "metadata": "{}",
        }
    )
    assert pub_only is not None and pub_only["has_private_tests"] is False
    assert infer_scorer_kind(pub_only) == KIND_PUBLIC_CODE_DIAGNOSTIC

    priv_blob = base64.b64encode(
        zlib.compress(pickle.dumps(json.dumps([{"input": "2\n", "output": "4\n"}])))
    ).decode("ascii")
    with_priv = parse_livecodebench_row(
        {
            "question_id": "q_priv",
            "question_content": "Double n.",
            "public_test_cases": json.dumps([{"input": "1\n", "output": "2\n"}]),
            "private_test_cases": priv_blob,
            "metadata": "{}",
        }
    )
    assert with_priv is not None and with_priv["has_private_tests"] is True
    assert with_priv["n_private_tests"] == 1 and len(with_priv["tests"]) == 2
    assert infer_scorer_kind(with_priv) == KIND_CODE


PILLARS_FIXED = ("coding", "science_math", "general_knowledge", "knowledge_work_if")


def _witness_items() -> list:
    """Wins in the first five clusters of one pillar, exact ties everywhere else."""
    from muat.generalist_stats import ScoredItem

    items = []
    for p_idx, pillar in enumerate(PILLARS_FIXED):
        for c in range(8):
            for i in range(24):
                tie = float(i % 2)
                win = p_idx == 0 and c < 5
                scores = {"cand": tie, "comp": tie}
                if win:
                    scores = {"cand": 1.0, "comp": 0.0}
                items.append(
                    ScoredItem(f"{pillar}:c{c}:i{i}", pillar, f"{pillar}:c{c}", scores)
                )
    return items


def test_cluster_sign_flip_iut_rejects_five_cluster_witness() -> None:
    """4 pillars x 8 clusters x 24 items, wins only in 5 clusters: p = 1/32."""
    from muat.generalist_stats import (
        confirmatory_iut,
        exact_binomial_discordance_pvalue,
    )

    iut = confirmatory_iut(
        _witness_items(), "cand", ["comp"], required=["comp"], alpha=0.01, n_boot=50
    )
    row = iut["per_comparator"]["comp"]
    assert row["p_cluster_sign_flip"] == 1.0 / 32.0
    assert row["n_informative_clusters"] == 5
    assert row["p_item_discordance"] == 0.5**120
    assert row["p_one_sided"] == 1.0 / 32.0
    assert iut["iut_passed"] is False
    assert exact_binomial_discordance_pvalue(0, 0) == 1.0
    assert exact_binomial_discordance_pvalue(3, 1) == 5.0 / 16.0


def test_equal_pillar_macro_is_not_micro() -> None:
    from muat.generalist_stats import equal_pillar_macro

    scores = {p: [1.0] for p in PILLARS_FIXED[:3]}
    scores["knowledge_work_if"] = [0.0] * 9
    assert equal_pillar_macro(scores) == 0.75


def test_decoder_maps_probe_behavior_to_weight_update() -> None:
    from muat.behavioral_decoder import (
        PROBE_CONTROL_CONSTANT,
        PROBE_CONTROL_SHUFFLED,
        combine,
        control_behaviors,
        ridge_combination,
        route_target_behavior,
    )

    bank = [
        [1.0, 0.0, 0.2, 0.1],
        [0.0, 1.0, 0.1, 0.3],
        [0.3, 0.2, 1.0, 0.0],
        [0.1, 0.4, 0.0, 1.0],
        [0.5, 0.5, 0.5, 0.5],
    ]
    updates = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    blocks = {"a": [0, 1], "b": [2, 3]}
    target = route_target_behavior(bank, blocks, {"a": 0, "b": 3})
    assert target == [1.0, 0.0, 0.0, 1.0]
    code = ridge_combination(bank, target, ridge=0.1)
    moved = ridge_combination(bank, [1.0, 0.0, 0.5, 1.0], ridge=0.1)
    assert abs(sum(code) - 1.0) < 1e-9
    assert combine(code, updates) != combine(moved, updates)
    shuffled = ridge_combination(
        control_behaviors(bank, PROBE_CONTROL_SHUFFLED, seed=0), target, ridge=0.1
    )
    assert max(abs(a - b) for a, b in zip(code, shuffled, strict=True)) > 1e-6
    constant = ridge_combination(
        control_behaviors(bank, PROBE_CONTROL_CONSTANT, seed=0), target, ridge=0.1
    )
    assert all(abs(c - 0.2) < 1e-12 for c in constant)


def test_custodian_seals_gold_until_freeze(tmp_path: Path) -> None:
    from muat.generalist_custodian import (
        LabelCustodian,
        SealedLabelError,
        load_opened_ledger,
        record_opened_items,
    )

    row = {
        "item_id": "fam:test0",
        "pillar": "science_math",
        "cluster_id": "fam",
        "sub_benchmark": "fam",
        "prompt": "2 + 3 = ?",
        "gold": {"reference": "5"},
    }
    cust = LabelCustodian([row])
    assert cust.sealed and cust.reservation[0]["scorer_kind"] == "numeric_exact"
    assert "gold" not in cust.reservation[0]
    try:
        cust.gold("fam:test0")
        raise AssertionError("gold must stay sealed before the dev freeze")
    except SealedLabelError:
        pass
    cust.unseal("a" * 64)
    assert cust.gold("fam:test0") == {"reference": "5"}
    record_opened_items(tmp_path, cust.reservation, run_label="a" * 64)
    assert load_opened_ledger(tmp_path)["item_ids"] == ["fam:test0"]


def test_exposure_index_is_committed_and_required(tmp_path: Path) -> None:
    from muat.generalist_custodian import exposed_livecodebench_ids, load_exposure_index

    index = load_exposure_index()
    assert index["n_items"] == 640
    assert len(exposed_livecodebench_ids(index)) == 64
    try:
        load_exposure_index(tmp_path / "missing.json")
        raise AssertionError("a missing exposure index must fail closed")
    except FileNotFoundError:
        pass
