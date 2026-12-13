"""Panel reservation, answer extraction and the code judge (stdlib only)."""

from __future__ import annotations

from llm_weight_decoding import eval_benchmarks as ev


def test_panel_has_ten_benchmarks_with_tiered_caps() -> None:
    assert len(ev.PANEL) == 10 and len(ev.PANEL_BY_NAME) == 10
    assert {b.max_new_tokens for b in ev.PANEL} == ev.CAP_TIERS


def test_exposed_ids_are_canonicalised_from_nested_documents() -> None:
    doc = {"arms": {"x": {"item_ids": ["MATH-500-64:test/a.json", "GSM8K-64:7"]},
                    "y": [{"item_ids": ["LiveCodeBench-PublicIO-64:1873_A"]}]}}
    assert ev.collect_exposed_ids(doc) == {
        "math500:test/a.json", "gsm8k:7", "livecodebench:1873_A"}


def test_reserve_panel_dedups_and_records_digests_only() -> None:
    items = {"gsm8k": [
        {"item_id": f"gsm8k:{i}", "prompt": f"question {i}", "answer": "1"}
        for i in range(20)
    ]}
    res = ev.reserve_panel(items, n_per_benchmark=5, exposed_ids={"gsm8k:0", "gsm8k:1"})
    ids = [r["item_id"] for r in res["manifest"]["gsm8k"]]
    assert len(ids) == 5 and not {"gsm8k:0", "gsm8k:1"} & set(ids)
    assert set(res["manifest"]["gsm8k"][0]) == {"item_id", "prompt_sha256"}
    again = ev.reserve_panel(
        items, n_per_benchmark=5, exposed_ids={"gsm8k:0", "gsm8k:1"}
    )
    assert again["manifest_sha256"] == res["manifest_sha256"]
    assert res["removed_as_exposed"]["gsm8k"] == 2


def test_answer_extraction() -> None:
    assert ev.extract_boxed("so \\boxed{\\frac{1}{2}} done") == "\\frac{1}{2}"
    assert ev.extract_number("steps... #### 1,234") == 1234.0
    assert ev.extract_number("no digits here") is None
    assert ev.extract_choice("I think the answer is (C).", 4) == "C"
    assert ev.normalize_math("\\dfrac{1}{2}") == ev.normalize_math("\\frac{1}{2}")
    assert "def f" in ev.extract_code("```python\ndef f():\n    return 1\n```")


def test_lcb_canaries_on_both_interfaces() -> None:
    assert ev.verify_lcb_canaries()["all_ok"]


def test_functional_interface_without_solution_class() -> None:
    item = {"metadata": {"func_name": "twice"},
            "public_test_cases": [
                {"testtype": "functional", "input": "4", "output": "8"}]}
    assert ev.grade_livecodebench("def twice(x):\n    return 2 * x\n", item)["passed"]
    assert not ev.grade_livecodebench("def twice(x):\n    return x\n", item)["passed"]


def test_assert_style_grading() -> None:
    test_code = "def check(f):\n    assert f(2) == 4\n"
    assert ev.grade_assert("def sq(x):\n    return x * x\n", test_code, "sq")
    assert not ev.grade_assert("def sq(x):\n    return x + 1\n", test_code + "\n", "sq")


def test_runaway_program_times_out() -> None:
    rc, _ = ev.run_python("while True:\n    pass\n", timeout=1.0)
    assert rc != 0


def test_scoring_and_rates() -> None:
    gsm = ev.PANEL_BY_NAME["gsm8k"]
    arc = ev.PANEL_BY_NAME["arc_challenge"]
    rows = [
        {"benchmark": "gsm8k", **ev.score_completion(gsm, {"answer": "12"},
                                                     "so \\boxed{12}", hit_cap=False)},
        {"benchmark": "gsm8k", **ev.score_completion(gsm, {"answer": "12"},
                                                     "I am not sure", hit_cap=True)},
        {"benchmark": "arc_challenge", **ev.score_completion(
            arc, {"answer": "B", "n_options": 4}, "The answer is (B)", hit_cap=False)},
    ]
    summ = ev.summarize(rows)
    assert summ["gsm8k"]["accuracy"] == 0.5
    assert summ["gsm8k"]["cap_hit_rate"] == 0.5
    assert summ["gsm8k"]["answer_extraction_rate"] == 0.5
    assert summ["arc_challenge"]["accuracy"] == 1.0


def test_non_numeric_theoremqa_answers() -> None:
    spec = ev.PANEL_BY_NAME["theoremqa"]
    assert ev.score_completion(spec, {"answer": "True"}, "Final: \\boxed{True}",
                               hit_cap=False)["score"] == 1.0


def test_ifeval_requires_a_checker() -> None:
    spec = ev.PANEL_BY_NAME["ifeval"]
    try:
        ev.score_completion(spec, {"prompt": "x"}, "y", hit_cap=False)
    except ValueError:
        pass
    else:
        raise AssertionError("IFEval scored without a checker")
