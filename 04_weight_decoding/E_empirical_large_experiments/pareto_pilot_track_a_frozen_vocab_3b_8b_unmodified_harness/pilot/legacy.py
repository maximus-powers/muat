"""Recover the question fields of both historical evaluation panels."""

from typing import Any

OPEN = range(16)
RESERVED = range(100, 164)
BLUEPRINT = (*range(4), *range(100, 132))


def previous(prompts: dict[str, list[str]]) -> dict[str, list[str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    revisions = {
        "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
        "allenai/sciq": "2c94ad3e1aafab77146f384e23536f97a4849815",
        "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
        "hails/bigbench": "2915f06cecbbad3d7e28c096ad682ab277aee984",
    }
    revisions = {
        **revisions,
        "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
        "allenai/winogrande": "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "allenai/openbookqa": "388097ea7776314e93a529163e0fea805b8a6454",
        "CM/codexglue_code2text_python": "7bccd264f93b53bd85b20ca84891f987d78245b4",
    }

    def rows(repo: str, file: str, cols: list[str]) -> list[dict[str, Any]]:
        path = hf_hub_download(
            repo, file, revision=revisions[repo], repo_type="dataset"
        )
        return list(pq.read_table(path, columns=cols).to_pylist())

    out = {}
    for repo, folder, split, fields, indices in [
        ("cais/mmlu", "elementary_mathematics", "test", ["question", "choices"], OPEN),
        ("allenai/ai2_arc", "ARC-Challenge", "test", ["question", "choices"], OPEN),
        ("allenai/sciq", "data", "test", ["support", "question"], OPEN),
        ("allenai/winogrande", "winogrande_xl", "validation", ["sentence"], RESERVED),
        ("allenai/openbookqa", "main", "test", ["question_stem", "choices"], RESERVED),
        ("google-research-datasets/mbpp", "full", "test", ["text"], BLUEPRINT),
        ("openai/gsm8k", "main", "test", ["question"], BLUEPRINT),
        (
            "allenai/ai2_arc",
            "ARC-Challenge",
            "validation",
            ["question", "choices"],
            BLUEPRINT,
        ),
    ]:
        data = rows(repo, f"{folder}/{split}-00000-of-00001.parquet", fields)
        out[repo + "/" + split] = [
            "\n".join(str(data[i][field]) for field in fields) for i in indices
        ]
    for name, suffix in [
        ("navigate", "f0c5d483742ca9bf"),
        ("code_line_description", "e1d8b0a1d218e532"),
    ]:
        data = rows(
            "hails/bigbench",
            f"{name}_zero_shot/default-00000-of-00001-{suffix}.parquet",
            ["inputs", "multiple_choice_targets"],
        )
        out[name] = [r["inputs"] for r in data if r["multiple_choice_targets"]][:16]
    data = rows(
        "CM/codexglue_code2text_python",
        "data/test-00000-of-00001-7c2039c19bf071ef.parquet",
        ["code_tokens"],
    )
    out["code2text_python"] = [
        " ".join(" ".join(data[i]["code_tokens"]).split()) for i in RESERVED
    ]
    for task, ids in [
        ("ifeval", (*range(4), *RESERVED)),
        ("minerva_math", RESERVED),
        ("math_500", BLUEPRINT),
        ("mmlu_pro", BLUEPRINT),
    ]:
        out[task] = [prompts[task][i] for i in ids]
    return out
