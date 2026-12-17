import json
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

import pytest
from weight_decoding import realistic_harness_contract as contract


def checkpoint(path: Path) -> Path:
    path.mkdir()
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def test_generation_contract(tmp_path: Path) -> None:
    model = checkpoint(tmp_path / "stock")

    def plan(
        chat: bool,
        shots: int,
        tokens: int,
        template: bool | None = None,
        stops: tuple[str, ...] = (),
        scoring: str = "upstream",
    ) -> tuple[str, ...]:
        return contract.lm_eval(
            model,
            "gsm8k_cot",
            is_chat_or_instruct=chat,
            num_fewshot=shots,
            max_gen_toks=tokens,
            apply_chat_template=template,
            stop_strings=stops,
            scoring=scoring,
        ).cli_argv

    base = plan(False, 8, 1024)
    assert "--apply_chat_template" not in base
    assert base[base.index("--num_fewshot") + 1] == "8"
    assert "max_gen_toks=1024" in base
    chat = plan(True, 0, 1536)
    assert "--apply_chat_template" in chat and "until=[]" in chat
    for args in [
        (False, 0, 1),
        (False, 0, 1024),
        (False, 8, 1023),
        (False, 3, 1024),
        (True, 0, 1535),
    ]:
        with pytest.raises(ValueError):
            plan(*args)
    with pytest.raises(ValueError):
        plan(True, 0, 1536, False)
    with pytest.raises(ValueError):
        plan(True, 0, 1536, stops=("\n\n",))
    for scoring in ("digit", "character", "first_token"):
        with pytest.raises(ValueError):
            plan(False, 8, 1024, scoring=scoring)


def test_upstream_commands(tmp_path: Path) -> None:
    path = checkpoint(tmp_path / "model")
    for backend in ("vllm", "accelerate"):
        for task in ("math_500", "aime24", "aime25", "gpqa:diamond", "zebralogic"):
            assert contract.lighteval(
                path, task, backend=backend, is_chat_or_instruct=True
            ).cli_argv == (
                "lighteval",
                backend,
                f"model_name={path},override_chat_template=True",
                task,
            )
    for dataset in ("humaneval", "mbpp"):
        argv = contract.evalplus(path, dataset).cli_argv
        assert argv[1:7] == (
            "-m",
            "evalplus.evaluate",
            "--dataset",
            dataset,
            "--model",
            str(path),
        )
    bcb = contract.bigcodebench(path, is_chat_or_instruct=True).cli_argv
    assert bcb[2:7] == (
        "bigcodebench.evaluate",
        "--split",
        "instruct",
        "--subset",
        "hard",
    )
    live = contract.livecodebench(
        path, model_name="Qwen/Qwen2.5-7B-Instruct", release_version="release_v5"
    ).cli_argv
    assert live[2] == "lcb_runner.runner.main" and "--evaluate" in live
    assert live[live.index("--local_model_path") + 1] == str(path)
    with pytest.raises(ValueError):
        contract.evalplus(path, "custom")
    with pytest.raises(ValueError):
        contract.evalplus(tmp_path, "mbpp")
    with pytest.raises(ValueError):
        contract.lighteval(path, "custom", backend="vllm", is_chat_or_instruct=False)


@pytest.mark.parametrize(
    "method",
    ["ties", "dare_ties", "della", "model_stock", "task_arithmetic", "linear", "slerp"],
)
def test_merge_and_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    models = [checkpoint(tmp_path / name) for name in ("a", "b")]
    config = tmp_path / "merge.yaml"
    plan = contract.mergekit_yaml(
        method,
        models,
        base_model=checkpoint(tmp_path / "stock"),
        config=config,
        output=tmp_path / "out",
    )
    spec = json.loads(config.read_bytes())
    assert spec["merge_method"] == method and len(spec["models"]) == 2
    assert plan.yaml_sha256 == sha256(config.read_bytes()).hexdigest()

    def run(
        argv: tuple[str, ...], *, check: bool, stdout: BinaryIO, stderr: int
    ) -> None:
        assert argv == ("mergekit-yaml", str(config), str(tmp_path / "out"))
        assert check and stderr == subprocess.STDOUT
        stdout.write(b"output")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(contract, "version", lambda name: "1.0")
    receipt = plan.run(tmp_path / "raw")
    assert receipt.upstream_package == "mergekit" and receipt.upstream_version == "1.0"
    assert receipt.cli_argv == plan.cli_argv and receipt.yaml_sha256 == plan.yaml_sha256
    assert receipt.raw_output_sha256 == sha256(b"output").hexdigest()
    config.write_bytes(b"{}")
    with pytest.raises(RuntimeError):
        plan.run(tmp_path / "other")


def test_stock_floor() -> None:
    guard = contract.assert_published_stock_sanity_floor
    guard({"math": 0.25}, {"math": 0.25})
    for scores in (
        {},
        {"math": 0.0},
        {"math": float("nan")},
        {"math": 0.24},
        {"other": 0.99},
    ):
        with pytest.raises(RuntimeError):
            guard(scores, {"math": 0.25})
