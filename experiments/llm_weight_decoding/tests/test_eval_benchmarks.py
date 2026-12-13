"""Panel reservation, answer extraction and the code judge (stdlib only)."""

from __future__ import annotations

from llm_weight_decoding import eval_benchmarks as ev


def test_panel_has_ten_benchmarks_with_tiered_caps() -> None:
    assert len(ev.PANEL) == 10 and len(ev.PANEL_BY_NAME) == 10
    assert {b.max_new_tokens for b in ev.PANEL} == ev.CAP_TIERS


def test_exposed_ids_are_canonicalised_from_nested_documents() -> None:
    doc = {"arms": {"x": {"item_ids": ["MATH-500-64:test/a.json", "GSM8K-64:7"]},
                    "y": [{"item_ids": ["LiveCodeBench-PublicIO-64:1873_A"]}],
                    "z": {"per_item_results": [["TheoremQA-64:theoremqa_007", 1.0]]}}}
    assert ev.collect_exposed_ids(doc) == {
        "math500:test/a.json", "gsm8k:7", "livecodebench:1873_A", "theoremqa:7"}


def test_legacy_id_formats_normalize() -> None:
    cases = {
        "TheoremQA-64:theoremqa_000": "theoremqa:0",
        "BBH-64:0": "bbh:boolean_expressions:0",
        "BBH-64:40": "bbh:logical_deduction_three_objects:8",
        "MBPP-TestList-64:012": "mbpp:12",
        "Mbpp/12": "mbpp:12",
        "mbpp:12": "mbpp:12",
        "HumanEval-OfficialCheck-64:HumanEval/3": "humaneval:HumanEval/3",
        "IFEval-64:1000": "ifeval:1000",
        "MMLU-Pro-64:70": "mmlu_pro:70",
        "ARC-Challenge-64:Mercury_7": "arc_challenge:Mercury_7",
    }
    for raw, want in cases.items():
        assert ev.canonical_item_id(raw) == want, raw


def test_committed_exposure_manifest_loads(tmp_path=None) -> None:
    hist = ev.load_exposed_history()
    assert hist["n_items"] == 640
    by = {}
    for i in hist["ids"]:
        by[i.split(":", 1)[0]] = by.get(i.split(":", 1)[0], 0) + 1
    assert by == dict.fromkeys(ev.PANEL_BY_NAME, 64)
    assert hist["configs"]["bbh"] == set(ev.LEGACY_BBH_CONFIGS)
    seen = {f"humaneval:HumanEval/{k}" for k in range(164)} & hist["ids"]
    assert seen == {f"humaneval:HumanEval/{k}" for k in range(64)}
    assert 164 - len(seen) >= 64 + 32  # fresh HumanEval test + dev fit unexposed


def test_exposure_manifest_refuses_missing_or_empty() -> None:
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "none.json"
        empty = Path(tmp) / "empty.json"
        empty.write_text(json.dumps({"raw_item_ids": [], "canonical_item_ids": []}))
        for path, exc in ((missing, FileNotFoundError), (empty, ValueError)):
            try:
                ev.load_exposed_history(path)
            except exc:
                pass
            else:
                raise AssertionError(f"{path.name} accepted")


def test_exposed_stems_block_rewrapped_duplicates() -> None:
    items = {"gsm8k": [
        {"item_id": "gsm8k:0", "prompt": "Q zero?", "stem": "Q zero?"},
        {"item_id": "gsm8k:7", "prompt": "Wrapped:\n\nq ZERO", "stem": "q ZERO"},
        *[{"item_id": f"gsm8k:{i}", "prompt": f"question {i}", "stem": f"q{i}"}
          for i in range(10, 20)],
    ], "bbh": [
        {"item_id": f"bbh:{c}:{i}", "prompt": f"{c} {i}"}
        for c in ("boolean_expressions", "navigate") for i in range(4)
    ]}
    stems = ev.exposed_stem_digests(items, {"gsm8k:0"},
                                    {"bbh": ["boolean_expressions"]})
    assert len(stems) == 5
    res = ev.reserve_panel(items, n_per_benchmark=4, exposed_ids={"gsm8k:0"},
                           replication_digests=stems)
    ids = {i["item_id"] for v in res["items"].values() for i in v}
    assert "gsm8k:7" not in ids and "gsm8k:0" not in ids
    assert {i for i in ids if i.startswith("bbh")} == {
        f"bbh:navigate:{i}" for i in range(4)}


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
    assert ev.extract_gsm8k("steps... #### 1,234") == 1234
    assert ev.extract_gsm8k("no digits here") is None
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


def _score(name: str, item: dict, text: str) -> bool:
    spec = ev.PANEL_BY_NAME[name]
    return ev.score_completion(spec, item, text, hit_cap=False)["score"] == 1.0


def test_five_reproduced_false_positives_are_rejected() -> None:
    assert not _score("gsm8k", {"answer": "100"}, "So the total is 99.")
    assert not _score("math500", {"answer": "2"}, "Thus \\boxed{1/2}.")
    assert not _score("theoremqa", {"answer": "3"}, "Answer: 13")
    assert not _score("math500", {"answer": "3"}, "\\boxed{13}")
    assert not _score("bbh", {"answer": "3"}, "Answer: 13")
    assert not _score("bbh", {"answer": "Yes"}, "Answer: yesterday")
    assert not _score("bbh", {"answer": "(B)"}, "the answer is bogus")
    arc = {"answer": "B", "n_options": 4}
    assert not _score("arc_challenge", arc, "the answer is bogus")


def test_genuine_formatted_answers_are_accepted() -> None:
    assert _score("gsm8k", {"answer": "100"}, "work... #### 100")
    assert _score("gsm8k", {"answer": "1000"}, "The final answer is $1,000.")
    assert _score("gsm8k", {"answer": "18"}, "so \\boxed{18}")
    assert _score("gsm8k", {"answer": "5"}, "she has 3 then 5")
    assert _score("math500", {"answer": "\\frac{1}{2}"}, "\\boxed{\\dfrac12}")
    assert _score("math500", {"answer": "0.5"}, "\\boxed{\\frac{1}{2}}")
    assert _score("math500", {"answer": "x^2+1"}, "Final Answer: x^2 + 1")
    assert _score("theoremqa", {"answer": "3.2e-05"}, "\\boxed{3.2 \\times 10^{-5}}")
    assert _score("theoremqa", {"answer": "[1, 2]"}, "Answer: [1, 2.0]")
    assert not _score("theoremqa", {"answer": "0.0137"}, "\\boxed{0.01369}")
    assert _score("theoremqa", {"answer": "(c)"}, "Answer: (c)")
    assert _score("bbh", {"answer": "(B)"}, "Reasoning...\nAnswer: (B)")
    assert _score("bbh", {"answer": "No"}, "Answer: no.")
    assert _score("bbh", {"answer": "invalid"}, "Final answer: invalid")
    assert not _score("bbh", {"answer": "valid"}, "Final answer: invalid")
    assert _score("bbh", {"answer": "] ) >"}, "Answer: ] ) >")
    arc = {"answer": "B", "n_options": 4}
    assert _score("arc_challenge", arc, "The answer is (B).")


def test_mbpp_prompt_hides_scored_assertions() -> None:
    from llm_weight_decoding.panel_data import mbpp_item

    row = {"task_id": 11, "prompt": "Write a function to add two numbers.",
           "test_imports": ["import math"],
           "test_list": ["assert add(1, 2) == 3", "assert add(2, 2) == 4",
                         "assert add(0, 0) == 0"],
           "challenge_test_list": ["assert add(-1, 1) == 0"]}
    item = mbpp_item(row)
    hidden = row["test_list"][1:] + row["challenge_test_list"]
    assert item["item_id"] == "mbpp:11" and item["n_hidden_tests"] == 3
    assert row["test_list"][0] in item["prompt"]
    assert not any(t in item["prompt"] for t in hidden)
    assert row["test_list"][0] not in item["test_code"]
    assert all(t in item["test_code"] for t in hidden)
    assert mbpp_item({**row, "test_list": row["test_list"][:2],
                      "challenge_test_list": []}) is None


def test_four_pillar_and_ten_benchmark_aggregates_differ() -> None:
    scores = {"humaneval:1": 1.0, "humaneval:2": 1.0, "gsm8k:1": 0.0,
              "mmlu_pro:1": 1.0, "ifeval:1": 0.0, "bbh:x:1": 0.0}
    agg = ev.aggregate_scores(scores)
    assert agg["ten_benchmark_item_mean"] == 0.5
    assert agg["four_pillar_macro_mean"] == (1.0 + 0.0 + 1.0 + 0.0) / 4
    assert ev.aggregate_scores({"gsm8k:1": 1.0})["four_pillar_macro_mean"] is None


def test_comma_grouping_and_strict_theoremqa_booleans() -> None:
    assert not _score("math500", {"answer": "12"}, r"\boxed{1,2}")
    assert not _score("math500", {"answer": "1234"}, r"\boxed{1, 234}")
    assert _score("math500", {"answer": "1234"}, r"\boxed{1,234}")
    assert _score("math500", {"answer": "1,234,567"}, r"\boxed{1234567}")
    assert not _score("theoremqa", {"answer": "False"}, r"\boxed{valid}")
    assert not _score("theoremqa", {"answer": "True"}, r"\boxed{valid}")
    assert not _score("theoremqa", {"answer": "False"}, r"\boxed{invalid}")
    assert not _score("theoremqa", {"answer": "False"}, r"\boxed{True and False}")
    assert _score("theoremqa", {"answer": "False"}, r"\boxed{False}")
    assert _score("theoremqa", {"answer": "False"}, r"\boxed{no}")
    assert _score("theoremqa", {"answer": "True"}, r"\boxed{yes}")


def test_theoremqa_loader_skips_encoded_pictures_without_pillow() -> None:
    import sys
    import types
    from llm_weight_decoding import panel_data

    class FakeDataset(list):
        column_names = ("Question", "Answer", "Picture")

        def __init__(self, rows, decoded=True):
            super().__init__(rows)
            self._decoded = decoded

        def __iter__(self):
            if self._decoded:
                raise ImportError("To support decoding images, please install 'Pillow'")
            return super().__iter__()

        def cast_column(self, col, feature):
            assert col == "Picture" and getattr(feature, "decode", True) is False
            return FakeDataset(list.__iter__(self), decoded=False)

    rows = [
        {"Question": "Q0?", "Answer": "42",
         "Picture": {"bytes": None, "path": None}},
        {"Question": "Q1?", "Answer": "7",
         "Picture": {"bytes": b"PNG", "path": "x.png"}},
        {"Question": "Q2?", "Answer": "9", "Picture": None},
    ]
    fake_mod = types.SimpleNamespace(
        load_dataset=lambda *a, **kw: FakeDataset(rows),
        Image=lambda decode=True: types.SimpleNamespace(decode=decode),
    )
    prev = sys.modules.get("datasets")
    sys.modules["datasets"] = fake_mod
    try:
        got = panel_data.load_benchmark("theoremqa")
    finally:
        if prev is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = prev
    assert [r["item_id"] for r in got] == ["theoremqa:0", "theoremqa:2"]
