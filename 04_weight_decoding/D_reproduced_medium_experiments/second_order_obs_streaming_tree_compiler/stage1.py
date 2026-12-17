"""Repeat the open comparison from the bound, read-only checkpoint inventory."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from score_frozen import BINDING, ROOT, SOURCE, Row, read, require, sha, verify
from stage2_cli import COMMON, configure


def grade(inputs: dict[str, bytes], handles: Path) -> Row:
    """Grade generated code without network, secrets or writable volumes."""
    import modal
    from weight_decoding.detached_modal_runner import run_detached

    evaluator = import_module("code_evaluation")
    runtime = import_module("runtime")
    app = modal.App("muat-evalplus-open")
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        for filename in ("tasks.jsonl", "samples.jsonl"):
            (directory / filename).write_bytes(inputs[filename])
        image = (
            runtime.base_image()
            .add_local_file(COMMON / "code_evaluation.py", "/root/code_evaluation.py")
            .add_local_dir(directory, remote_path="/input")
        )
        fn = app.function(
            image=image,
            cpu=4.0,
            memory=8192,
            timeout=1500,
            retries=0,
            max_containers=1,
            single_use_containers=True,
            block_network=True,
            serialized=True,
        )(evaluator.grade)
        result: Row = run_detached(app, fn, handles / (str(uuid4()) + ".json"))
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def measurements(result: Row, handles: Path) -> tuple[Row, Row]:
    source = read(SOURCE)
    require(result["preflight"] == {"claims": 0, "locks": 0, "outputs": 0}, "Custody")
    dev = {
        "export": {**source["export"], "source_call": source["fc_id"]},
        "study": ROOT.name,
        "checkpoints": source["checkpoints"],
        **{k: result[k] for k in ("arms", "fc_id", "seconds")},
    }
    code: Row = {}
    for arm, item in result["code"].items():
        generation = {
            "arm": arm,
            "study": ROOT.name,
            "fc_id": dev["fc_id"],
            "source_call": source["fc_id"],
            "checkpoints": {
                p.split("/", 1)[1]: h
                for p, h in source["checkpoints"].items()
                if p.startswith(arm + "/")
            },
            "record": {
                "files": item["files"],
                "max_new_tokens": 1536,
                "style": "instruct",
            },
        }
        code[arm] = {"generation": generation, "grade": grade(item["inputs"], handles)}
    return dev, {"humaneval": code, "math_500": {}}


if __name__ == "__main__":
    configure()
    verify()
    runtime = import_module("runtime")
    result = runtime.launch("refresh", sha(BINDING), "")
    handles = Path.home() / ".local_agent_state" / ROOT.name
    print(json.dumps(measurements(result, handles), sort_keys=True))
