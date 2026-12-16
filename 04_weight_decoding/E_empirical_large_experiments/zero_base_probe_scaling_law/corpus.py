"""Fixed length byte queries and deterministic split commitments."""

import ast
import hashlib
import json
import random
import sysconfig
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

V = 512
T = 32
TASKS = ("dyck", "modular", "copy", "sql", "prose")
OPTIONS = (b")]>}", b"0123", b"abcd", b"0123")
BUDGETS = (64, 256, 1024, 4096, 16384, 65536)
MODES = (
    "four_choice_scalar",
    "random_natural_dense_top64",
    "active_disagreement_prefix_tree",
)
SCALES = {1: (160, 3), 10: (320, 8), 35: (512, 11)}


class Batch(NamedTuple):
    x: Tensor
    y: Tensor
    kind: Tensor


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


STATE = Path("/vol/refinement_state/zero_base_probe_scaling_law")


def require_claim() -> None:
    root = Path(__file__).resolve().parent
    claim = STATE / "stage2.claim"
    receipt = root / "results/unseal_start_receipt.json"
    if (
        not claim.is_file()
        or not receipt.is_file()
        or claim.read_bytes() != receipt.read_bytes()
    ):
        raise PermissionError("confirmation sealed")
    info = json.loads(claim.read_text())
    if not info["approval"].strip() or info["binding"] != sha(
        (root / "stage2_scorer/scorer_binding.json").read_bytes()
    ):
        raise PermissionError("confirmation binding")


def passages(part: int) -> list[bytes]:
    if part not in (0, 1, 2, 3):
        require_claim()
    root = Path(sysconfig.get_path("stdlib"))
    out = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if (
            rel.parts[0] in ("site-packages", "test", "ensurepip")
            or int(sha(str(rel).encode())[:8], 16) % 5 != part
        ):
            continue
        tree = ast.parse(path.read_bytes(), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                doc = ast.get_docstring(node)
                if doc and len(doc) > T:
                    out.append(" ".join(doc.split()).encode())
    return out


def circuit(i: int, r: random.Random) -> tuple[bytes, int]:
    a, b, c, d = r.choices(range(4), k=4)
    digits = "".join(map(str, (a, b, c, d)))
    if i == 0:
        left = "([<{"
        right = ")]>}"
        return (
            "Dyck " + left[a] + left[b] + left[c] + right[c] + right[b]
        ).encode(), ord(right[a])
    if i == 1:
        return f"({a}+{b})%4=".encode(), 48 + (a + b) % 4
    if i == 2:
        s = "".join("abcd"[int(j)] for j in digits)
        return f"copy {s}:{s[:2]}".encode(), ord(s[2])
    return f"SELECT v FROM {a}{b}{c} WHERE k={d % 3}:".encode(), 48 + int(digits[d % 3])


def build(part: int, size: int, seen: set[bytes]) -> Batch:
    r = random.Random(7100 + part)
    rows = []
    docs = passages(part)
    r.shuffle(docs)
    for doc in docs:
        starts = list(range(len(doc) - T))
        r.shuffle(starts)
        for j in starts:
            x = doc[j : j + T]
            if x in seen:
                continue
            seen.add(x)
            rows.append((x, doc[j + T], 4))
            if len(rows) == size // 2:
                break
        if len(rows) == size // 2:
            break
    if len(rows) != size // 2:
        raise ValueError((part, len(rows)))
    for j in range(size // 2):
        i = j % 4
        tail, y = circuit(i, r)
        x = r.randbytes(T).hex().encode()[: T - len(tail)] + tail
        while x in seen:
            x = r.randbytes(T).hex().encode()[: T - len(tail)] + tail
        seen.add(x)
        rows.append((x, y, i))
    r.shuffle(rows)
    return Batch(
        torch.frombuffer(bytearray(b"".join(p[0] for p in rows)), dtype=torch.uint8)
        .reshape(size, T)
        .long(),
        torch.tensor([p[1] for p in rows]),
        torch.tensor([p[2] for p in rows]),
    )


def build_hashed_split_spec(batches: dict[str, Tensor]) -> dict[str, str]:
    seen: set[bytes] = set()
    result = {}
    for name, x in batches.items():
        keys = [hashlib.sha256(bytes(row)).digest() for row in x.tolist()]
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError("duplicate query")
        seen.update(keys)
        result[name] = sha(b"".join(keys))
    return result
