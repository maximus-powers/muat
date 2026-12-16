"""Independent interpreters only for the open calibration splits."""

import ast
from fractions import Fraction
from itertools import product
import re
import sqlite3
from typing import Any
from panel import Item


def arithmetic(node: ast.AST, x: int, n: int = 0) -> Fraction:
    if isinstance(node, ast.Name) and node.id in ("x", "n"):
        return Fraction(x if node.id == "x" else n)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -arithmetic(node.operand, x, n)
    if isinstance(node, ast.BinOp):
        a, b = arithmetic(node.left, x, n), arithmetic(node.right, x, n)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Mod):
            return a % b
    raise ValueError("unsupported expression")


def execute(text: str) -> int:
    if text.startswith("SQLite: "):
        sql = text.removeprefix("SQLite: ")
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA query_only=ON")
            [(result,)] = db.execute(sql).fetchall()
            return int(result)
    if text.startswith("Boolean SAT: "):
        formula = text.split(": ")[1].split(".")[0]
        literals = re.findall(r"(!?)([pq])[0-9]+", formula)
        if len(literals) != 2:
            raise ValueError(formula)
        # Probe and fit grammar has positive identities, double negations
        # and conjunction with True. Enumerate all four assignments.
        if formula.replace("!(!(", "").count("!") != sum(
            bool(mark) for mark, _ in literals
        ):
            raise ValueError(formula)
        [assignment_value] = [
            2 * p + q
            for p, q in product((0, 1), repeat=2)
            if all({"p": p, "q": q}[letter] != bool(mark) for mark, letter in literals)
        ]
        return assignment_value
    if text.startswith("Python: "):
        xs, ns, command = text.split(": ")[1].split("; ")
        x, n = int(xs[2:]), int(ns[2:])
        # Fixed emitted programs only. No generated or arbitrary code is evaluated.
        programs = {
            "print((sum((n,x)))%4)": lambda: sum((n, x)) % 4,
            "print(([0,x][1]+n)%4)": lambda: ([0, x][1] + n) % 4,
            "print((x+abs(n))%4)": lambda: (x + abs(n)) % 4,
            "print((n-(-x))%4)": lambda: (n - (-x)) % 4,
            "print((max(x,-1)+n)%4)": lambda: (max(x, -1) + n) % 4,
            "print((x+int(str(n)))%4)": lambda: (x + int(str(n))) % 4,
        }
        return programs[command]()
    if text.startswith("Exact fraction: "):
        assignment, expr = text.split(": ")[1].split(". Compute ")
        value = arithmetic(
            ast.parse(expr.removesuffix(" modulo 4."), mode="eval").body,
            int(assignment[2:]),
        )
        if value.denominator != 1:
            raise ValueError("nonintegral")
        return int(value) % 4
    raise ValueError(text)


def verified(items: list[Item]) -> list[dict[str, Any]]:
    if any(r.split not in ("probe", "fit") for r in items):
        raise ValueError("verification restricted to probe and fit")
    table = []
    for r in items:
        if not r.query.first:
            continue
        x = execute(r.query.first)
        follow = r.query.follow(x)
        y = execute(follow)
        if (x, y) != (r.intermediate, r.answer):
            raise ValueError(r.family)
        table.append(
            dict(
                split=r.split,
                family=r.family,
                prompt=r.query.text,
                first=r.query.first,
                second=follow,
                intermediate=x,
                answer=y,
                first_target=[int(j == x) for j in range(4)],
                target=[int(j == y) for j in range(4)],
            )
        )
    return table
