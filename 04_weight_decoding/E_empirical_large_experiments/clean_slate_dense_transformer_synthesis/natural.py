"""Human-written source partitions. Execute references and compare literal answers."""

import ast
import hashlib
import json
import re
import sqlite3
from typing import Any

from benchmark import require_claim

SOURCES = {
    "Python": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "full",
    ),
    "Math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main"),
    "SQL": (
        "tjaffri/wikisql-generate",
        "046d8fc9888f50e0f545455d4d60b68488a68249",
        "data",
    ),
    "Prose": (
        "Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-2-raw-v1",
    ),
}
FOREIGN = "EleutherAI/pythia-160m"
REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"


def problem(kind: str, row: dict[str, Any]) -> tuple[str, str]:
    if kind == "Python":
        left, right = row["test_list"][0].removeprefix("assert ").split("==")
        answer = ast.literal_eval(right.strip())
        if type(answer) not in (int, bool):
            raise ValueError
        return row["text"] + "\nWhat does " + left.strip() + " return?", str(answer)
    if kind == "Math":
        text = row["answer"]
        operations = re.findall(r"<<([0-9 +*/.()-]+)=([0-9.-]+)>>", text)
        if not operations:
            raise ValueError
        for expr, result in operations:
            if "**" in expr or "//" in expr or len(expr) > 80:
                raise ValueError
            if abs(float(eval(expr, {"__builtins__": {}})) - float(result)) > 1e-8:
                raise ValueError
        answer = int(text.split("#### ")[1].replace(",", ""))
        if float(operations[-1][1]) != answer:
            raise ValueError
        return str(row["question"]), str(answer)
    name = row["table_info"].split(chr(34))[1]
    table = (
        row["table_info"]
        .split(f"3 rows from {name} table:\n")[1]
        .split("*/")[0]
        .strip()
    )
    head, *values = [line.split("\t") for line in table.splitlines()]
    query = row["sql_cmd"].replace(chr(34) + name + chr(34), chr(34) + "L" + chr(34))
    if (
        not re.fullmatch(
            r"""SELECT [\w" ()*]+ FROM "L" WHERE [\w" .]+ = '[^']+'""", query
        )
        or len(values) != 3
        or any(len(v) != len(head) for v in values)
    ):
        raise ValueError
    db = sqlite3.connect(":memory:")
    try:
        cols = ",".join('"' + h.replace('"', '""') + '"' for h in head)
        db.execute("CREATE TABLE L(" + cols + ")")
        db.executemany(
            "INSERT INTO L VALUES (" + ",".join("?" for _ in head) + ")", values
        )
        result_rows = db.execute(query).fetchall()
    finally:
        db.close()
    if len(result_rows) != 1 or not result_rows[0][0]:
        raise ValueError
    return "Table L\n" + table + "\n" + row["input"] + "\n" + query, str(
        result_rows[0][0]
    )


def panel(confirmed: bool = False) -> tuple[list[str], list[str], list[str]]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]
    from huggingface_hub import hf_hub_download

    if confirmed:
        require_claim()
    prompts = []
    answers = []
    passages = []
    for kind, (repo, rev, folder) in SOURCES.items():
        split = "test" if confirmed else ("train" if kind == "Math" else "validation")
        suffix = (
            ("-9e15c299039e02cf" if confirmed else "-4889531f9d9ce83c")
            if kind == "SQL"
            else ""
        )
        file = hf_hub_download(
            repo,
            f"{folder}/{split}-00000-of-00001{suffix}.parquet",
            repo_type="dataset",
            revision=rev,
        )
        count = 0
        for row in next(pq.ParquetFile(file).iter_batches(batch_size=2048)).to_pylist():
            if kind == "Prose":
                text = row["text"].strip()
                if not 250 <= len(text) <= 550 or text in passages:
                    continue
                passages.append(text)
            else:
                try:
                    q, a = problem(kind, row)
                except (
                    IndexError,
                    ValueError,
                    SyntaxError,
                    ArithmeticError,
                    sqlite3.Error,
                    TypeError,
                ):
                    continue
                q += "\nGive only the result.\nAnswer:"
                if len(q) > 650 or q in prompts:
                    continue
                prompts.append(q)
                answers.append(a)
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(kind)
    return prompts, answers, passages


def hashes(tk: Any, lines: list[str]) -> list[str]:
    return [
        hashlib.sha256(json.dumps(row).encode()).hexdigest()
        for row in tk(lines, add_special_tokens=False)["input_ids"]
    ]


def solved(kind: int, generated: str, answer: str) -> int:
    line = generated.strip().split("\n")[0]
    if kind == 0:
        try:
            value = ast.literal_eval(line)
            expected = ast.literal_eval(answer)
            return int(type(value) is type(expected) and value == expected)
        except (ValueError, SyntaxError):
            return 0
    return int(line == answer)
