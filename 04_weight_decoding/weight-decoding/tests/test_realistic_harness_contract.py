import json
import os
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


def _option(plan: contract.Invocation, key: str) -> str:
    return plan.cli_argv[plan.cli_argv.index(key) + 1]


def _code_plan(
    name: str, path: Path, root: Path, chat: bool = True, tokens: int = 1536
) -> contract.Invocation:
    if name == "evalplus":
        return contract.evalplus(
            path,
            "humaneval",
            output_root=root,
            is_chat_or_instruct=chat,
            max_new_tokens=tokens,
        )
    if name == "livecodebench":
        return contract.livecodebench(
            path,
            model_name="Qwen/Qwen2.5-7B-Instruct",
            release_version="release_v5",
            output_root=root,
            is_chat_or_instruct=chat,
            max_new_tokens=tokens,
        )
    assert name == "bigcodebench"
    return contract.bigcodebench(
        path, is_chat_or_instruct=chat, max_new_tokens=tokens, output_root=root
    )


@pytest.mark.parametrize("chat,floor", [(True, 1536), (False, 1024)])
def test_upstream_commands(tmp_path: Path, chat: bool, floor: int) -> None:
    path = checkpoint(tmp_path / "model")
    shots = 0 if chat else 3
    for backend in ("vllm", "accelerate"):
        for task in ("math_500", "aime24", "aime25", "gpqa:diamond"):
            spec = f"lighteval|{task}|{shots}|0"
            argv = contract.lighteval(
                path,
                spec,
                backend=backend,
                is_chat_or_instruct=chat,
                max_new_tokens=floor,
            ).cli_argv
            assert argv == (
                "lighteval",
                backend,
                (
                    f"model_name={path},override_chat_template={chat},"
                    f"generation_parameters={{max_new_tokens:{floor}}}"
                ),
                f"{task}|{shots}",
            )
            with pytest.raises(ValueError, match="budget"):
                contract.lighteval(
                    path,
                    spec,
                    backend=backend,
                    is_chat_or_instruct=chat,
                    max_new_tokens=floor - 1,
                )
    root = tmp_path / "out"
    for name in ("evalplus", "livecodebench", "bigcodebench"):
        with pytest.raises(ValueError, match="budget"):
            _code_plan(name, path, root, chat, floor - 1)
        plan = _code_plan(name, path, root, chat, floor)
        live = name == "livecodebench"
        assert _option(plan, "--max_tokens" if live else "--max_new_tokens") == str(
            floor
        )
        assert _option(plan, "--local_model_path" if live else "--model") == str(path)
        if name == "bigcodebench":
            assert _option(plan, "--split") == ("instruct" if chat else "complete")
            assert _option(plan, "--subset") == "hard"
        elif live:
            assert "--evaluate" in plan.cli_argv
            assert _option(plan, "--release_version") == "release_v5"
        else:
            assert _option(plan, "--dataset") == "humaneval"


def test_task_guards(tmp_path: Path) -> None:
    path = checkpoint(tmp_path / "model")
    for task in (
        "math_500",
        "main|math_500|0|0",
        "main|math_500|-1|0",
        "main|math_500|1",
        "main|math_500|1|1",
        "main|unknown|1|0",
    ):
        with pytest.raises(ValueError):
            contract.lighteval(
                path,
                task,
                backend="vllm",
                is_chat_or_instruct=False,
                max_new_tokens=1024,
            )
    zebra = "custom|zebralogic|0|0"
    with pytest.raises(ValueError, match="leaderboard_musr.*ZeroEval"):
        contract.lighteval(
            path, zebra, backend="vllm", is_chat_or_instruct=True, max_new_tokens=1536
        )
    plugin = tmp_path / "tasks.py"
    plugin.write_text("TASKS_TABLE = [zebralogic]\n")
    plan = contract.lighteval(
        path,
        zebra,
        backend="vllm",
        is_chat_or_instruct=True,
        max_new_tokens=1536,
        custom_tasks=plugin,
    )
    assert _option(plan, "--custom-tasks") == str(plugin)
    for model, dataset in [(path, "custom"), (tmp_path, "mbpp")]:
        with pytest.raises(ValueError):
            contract.evalplus(
                model,
                dataset,
                output_root=tmp_path / "out",
                is_chat_or_instruct=True,
                max_new_tokens=1536,
            )


@pytest.mark.parametrize("name", ["evalplus", "livecodebench", "bigcodebench"])
def test_isolated_outputs(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "results"
    root.mkdir()
    plans = []
    for run in ("runA", "runB"):
        (tmp_path / run).mkdir()
        model = checkpoint(tmp_path / run / "checkpoint")
        (model / "model.safetensors").write_bytes(run.encode())
        plans.append(_code_plan(name, model, root))
    key = "--custom_output_path" if name == "livecodebench" else "--root"
    assert _option(plans[0], key) != _option(plans[1], key)
    if name == "livecodebench":
        assert _option(plans[0], "--model_repr") != _option(plans[1], "--model_repr")
    (root / "stale_eval_results.json").write_text("{}")
    with pytest.raises(ValueError, match="empty"):
        _code_plan(name, model, root)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("stale run"))
    with pytest.raises(ValueError, match="empty"):
        plans[0].run(tmp_path / "log")


@pytest.mark.parametrize("name", ["evalplus", "livecodebench", "bigcodebench"])
def test_fresh_evaluation_receipt(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _code_plan(name, checkpoint(tmp_path / "model"), tmp_path / "results")
    data = b'{"score": 0.75}\n'

    def run(
        argv: tuple[str, ...], *, check: bool, stdout: BinaryIO, stderr: int
    ) -> None:
        assert argv == plan.cli_argv and check and stderr == subprocess.STDOUT
        live = name == "livecodebench"
        root = Path(_option(plan, "--custom_output_path" if live else "--root"))
        assert root.is_dir() and not any(root.iterdir())
        if name == "bigcodebench":
            assert argv[2] == "bigcodebench.evaluate"
            target = root / "generation.jsonl"
            if "--resume=False" in argv:
                target.unlink()  # BigCodeBench 0.2.5 removes a nonexistent file.
            target.touch()
            (root / "generation_pass_at_k.json").write_text("{}")
        if live:
            root = root / "output" / _option(plan, "--model_repr")
            root.mkdir(parents=True)
            (root / "generation_eval_all.json").write_text("[]")
        elif name == "evalplus":
            root = root / "humaneval"
            root.mkdir()
        (
            root / ("generation_eval.json" if live else "generation_eval_results.json")
        ).write_bytes(data)
        stdout.write(b"log")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(contract, "version", lambda _: "test")
    receipt = plan.run(tmp_path / "log")
    assert receipt.raw_output_sha256 == sha256(b"log").hexdigest()
    assert receipt.artifact_path and receipt.artifact_path.read_bytes() == data
    assert receipt.artifact_sha256 == sha256(data).hexdigest()
    with pytest.raises(ValueError, match="empty"):
        plan.run(tmp_path / "second")


@pytest.mark.parametrize("name", ["evalplus", "livecodebench"])
def test_adapter_subprocess(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the real adapter against small upstream modules with strict parsers."""
    model = checkpoint(tmp_path / "model")
    plan = _code_plan(name, model, tmp_path / "results", tokens=2048)
    assert plan.output_root is not None

    def module(filename: str, source: str) -> None:
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.parent / "__init__.py").touch()
        path.write_text(source)

    if name == "evalplus":
        module("evalplus/provider/vllm.py", "VllmDecoder = dict\n")
        module(
            "evalplus/evaluate.py",
            """
import argparse
from pathlib import Path
from evalplus.provider.vllm import VllmDecoder

def main():
    parser = argparse.ArgumentParser()
    for key in ("root", "model", "dataset", "backend"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    assert args.greedy and args.backend == "vllm"
    assert VllmDecoder()["max_new_tokens"] == 2048
    (Path(args.root) / "run_eval_results.json").write_text('{"ok": true}')
""",
        )
    else:
        module(
            "lcb_runner/lm_styles.py",
            "from types import SimpleNamespace\n"
            "LanguageModelStore = {'Qwen/Qwen2.5-7B-Instruct': SimpleNamespace(model_repr='stock')}\n",
        )
        module(
            "lcb_runner/runner/main.py",
            """
import argparse
from pathlib import Path
from lcb_runner.lm_styles import LanguageModelStore

def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "local_model_path", "scenario", "release_version", "max_tokens"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    assert args.evaluate and args.max_tokens == "2048"
    output = Path("output") / LanguageModelStore[args.model].model_repr
    output.mkdir(parents=True)
    (output / "run_eval.json").write_text('{"ok": true}')
""",
        )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join([str(tmp_path), str(Path(contract.__file__).parents[1])]),
    )
    monkeypatch.setattr(contract, "version", lambda _: "test")
    receipt = plan.run(tmp_path / "log")
    assert receipt.artifact_sha256 == sha256(b'{"ok": true}').hexdigest()
    if name == "livecodebench":
        assert receipt.artifact_path == (
            plan.output_root
            / "output"
            / _option(plan, "--model_repr")
            / "run_eval.json"
        )


@pytest.mark.parametrize("count", [0, 2])
def test_requires_one_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    plan = _code_plan("evalplus", checkpoint(tmp_path / "stock"), tmp_path / "results")

    def run(*args: object, **kwargs: object) -> None:
        assert plan.output_root is not None
        for i in range(count):
            (plan.output_root / f"{i}_eval_results.json").write_text('{"score": 1}')

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(contract, "version", lambda _: "test")
    with pytest.raises(RuntimeError, match="exactly one"):
        plan.run(tmp_path / "log")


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


@pytest.mark.parametrize("task", ["leaderboard_musr", "musr"])
def test_base_musr(tmp_path: Path, task: str) -> None:
    model = checkpoint(tmp_path / "model")
    for shots in (3, 5):
        plan = contract.lm_eval(
            model, task, is_chat_or_instruct=False, num_fewshot=shots, max_gen_toks=1024
        )
        assert _option(plan, "--num_fewshot") == str(shots)
    with pytest.raises(ValueError):
        contract.lm_eval(
            model, task, is_chat_or_instruct=False, num_fewshot=2, max_gen_toks=1024
        )


def test_livecodebench_provenance(tmp_path: Path) -> None:
    def identity(
        path: Path, digest: str | None = None, revision: str | None = None
    ) -> str:
        plan = contract.livecodebench(
            path,
            model_name="org/model",
            release_version="release_v5",
            output_root=tmp_path / "results",
            is_chat_or_instruct=False,
            max_new_tokens=1024,
            checkpoint_sha256=digest,
            revision=revision,
        )
        return _option(plan, "--model_repr")

    model = checkpoint(tmp_path / "model")
    before = identity(model)
    (model / "log.txt").write_text("ignored")
    assert identity(model) == before
    (model / "model.safetensors").write_bytes(b"replacement")
    assert identity(model) != before
    with pytest.raises(ValueError, match="mismatch"):
        identity(model, "0" * 64)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="checkpoint"):
        identity(empty)

    remote = Path("org/model")
    for digest, revision in [(None, None), ("z" * 64, None), (None, "main")]:
        with pytest.raises(ValueError):
            identity(remote, digest, revision)
    assert identity(remote, "a" * 64) != identity(remote, "b" * 64)
    assert identity(remote, revision="a" * 40) != identity(remote, revision="b" * 40)
    assert identity(remote, revision="a" * 64) == identity(remote, "a" * 64)
