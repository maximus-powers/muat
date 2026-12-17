"""Frozen comparison rules for behavioral edits and architecture compilation."""

from __future__ import annotations

import ast
import math
import random
import re
import textwrap
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from typing import ClassVar, Protocol

import torch
from torch import Tensor


class DecodingParadigm(str, Enum):
    """Each member names the intervention followed by its required control."""

    # GHN-3 in SliceGPT RMSNorm and Iwasawa-QR coordinates vs Git Re-Basin.
    CANONICAL_GRAPH_HYPERNETWORK = "canonical_graph_hypernetwork"
    # NFN/GMN with H_{l-1}(P_fit) and O(d)-invariant M x M Grams vs weights alone.
    WIRE_CONDITIONED_EQUIVARIANT = "wire_conditioned_equivariant"
    # P-Diff/CFM with live F_{P_fit}(w_t) - z_star vs open-loop CFM/RPG.
    CLOSED_LOOP_FLOW_MATCHING = "closed_loop_flow_matching"
    # FuseLLM alignment and rematerialized SSM/MoE to dense KL with depth-quantile
    # hints vs terminal-only KL.
    FUNCTIONAL_META_KL_ORACLE = "functional_meta_kl_oracle"
    # Plan depth slices, size via HyperCloning/LLaMA-Pro, solve GPTQ/SparseGPT
    # blocks by Cholesky of X X^T + lambda I and project with the AlphaEdit
    # covariance null space. Compare first-order ridge and cold Net2Net.
    CURVATURE_STREAMING_BLOCK_SOLVER = "curvature_streaming_block_solver"


class CompilationSchedule(str, Enum):
    ONE_SHOT = "one_shot"  # S0 emits blocks in parallel.
    # S1 feeds actual student H_tilde_l(P_fit) into the next block and
    # compensates accumulated error. The control uses teacher forcing.
    CAUSAL_ERROR_STREAM = "causal_error_stream"
    PROCESS_VERIFIED_TREE = "process_verified_tree"  # S2 searches layer prefixes.


class TargetMode(str, Enum):
    IN_PLACE_EDIT = "in_place_edit"
    CUSTOM_ARCHITECTURE_COMPILE = "custom_architecture_compile"


EDIT_CONTROLS = ("Unedited Base", "Shared-Prior + Polish", "Shuffled-Delta + Polish")
COMPILE_TARGETS = ("Attention+SwiGLU", "SSM", "G_unseen")  # No teachers for G_unseen.
Weights = Mapping[str, Tensor]


class BehavioralDecoderProtocol(Protocol):
    paradigm: DecodingParadigm
    schedule: CompilationSchedule
    target_mode: TargetMode

    def edit(self, w_user: Weights, delta_z: Tensor) -> Weights: ...

    def compile(self, z_star: Tensor, g_custom: Mapping[str, object]) -> Weights: ...


@dataclass(frozen=True)
class TreeSearch:
    """Synthesize on P_fit. Prune only with P_select and G_cal."""

    beam_width: int = 4
    candidates_per_layer: int = 8
    synthesis_split: ClassVar[str] = "P_fit"
    scoring_splits: ClassVar[tuple[str, str]] = ("P_select", "G_cal")

    def __post_init__(self) -> None:
        if (
            type(self.beam_width) is not int
            or type(self.candidates_per_layer) is not int
            or self.beam_width not in (4, 8)
            or self.candidates_per_layer != 8
        ):
            raise ValueError("Expected a beam of 4 or 8 and 8 candidates per layer")

    @property
    def controls(self) -> dict[str, int]:
        """Counts of sequential sweeps and independent rollouts respectively."""
        return {
            "matched_flop_multi_sweep_s1": self.beam_width,
            "matched_flop_best_of_b_s1": self.beam_width,
        }

    def verify_inputs(
        self, synthesis: str, scoring: tuple[str, ...], g_cal_ratio: float
    ) -> None:
        if (
            synthesis != self.synthesis_split
            or set(scoring) != set(self.scoring_splits)
            or len(scoring) != 2
        ):
            raise ValueError(
                "Tree search requires P_fit synthesis and P_select plus G_cal scoring"
            )
        BakeoffSplitManifest.verify_search(g_cal_ratio)

    def wins(
        self, score: float, flops: int, controls: Mapping[str, tuple[float, int]]
    ) -> bool:
        """Higher is better. Each control supplies (score, measured FLOPs)."""
        if (
            controls.keys() != self.controls.keys()
            or type(flops) is not int
            or flops <= 0
            or not math.isfinite(score)
        ):
            raise ValueError("Expected both controls, finite score and positive FLOPs")
        if any(
            type(n) is not int or n != flops or not math.isfinite(s)
            for s, n in controls.values()
        ):
            raise ValueError("Invalid score or unmatched FLOPs")
        return all(score > s for s, _ in controls.values())


def _digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


_Scope = dict[str, dict[str, ast.arg]]


class _KeywordBindings(ast.NodeVisitor):
    """Track direct calls without guessing signatures for attribute lookups."""

    def __init__(self) -> None:
        self.local: _Scope = {}
        self.scopes = [self.local]
        self.calls: list[tuple[ast.Call, str | None, Sequence[_Scope]]] = []

    def normalize(self) -> None:
        # Closure variables can refer to siblings defined later. Resolve them
        # after traversal, when the parameter nodes have their canonical names.
        for call, name, scopes in self.calls:
            if name is None:
                assert isinstance(call.func, ast.Lambda)
                params = self._parameters(call.func.args)
            else:
                params = next((scope[name] for scope in scopes if name in scope), {})
            for keyword in call.keywords:
                if keyword.arg is not None and keyword.arg in params:
                    keyword.arg = params[keyword.arg].arg

    @staticmethod
    def _parameters(args: ast.arguments) -> dict[str, ast.arg]:
        return {arg.arg: arg for arg in (*args.args, *args.kwonlyargs)}

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Lambda):
                self.local[target.id] = self._parameters(node.value.args)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.keywords:
            name = node.func.id
            # Freeze the current binding for defaults and decorators, which
            # can run just before a definition rebinds the same name.
            current = {name: self.local[name]} if name in self.local else {}
            self.calls.append((node, name, [current, *reversed(self.scopes[:-1])]))
        elif isinstance(node.func, ast.Lambda):
            self.calls.append((node, None, ()))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self.local[node.id] = {}

    def _body(
        self, nodes: Sequence[ast.AST], scope: _Scope, *, is_class: bool = False
    ) -> None:
        previous, self.local = self.local, scope
        # Class attributes are visible in the class body, never as closure variables.
        self.scopes.append({} if is_class else scope)
        for child in nodes:
            self.visit(child)
        self.scopes.pop()
        self.local = previous

    def visit_FunctionDef(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
    ) -> None:
        args = node.args
        # Defaults, annotations and decorators run before the new name is bound.
        self.visit(args)
        if isinstance(node, ast.Lambda):
            body: Sequence[ast.AST] = [node.body]
        else:
            for decorator in node.decorator_list:
                self.visit(decorator)
            if node.returns:
                self.visit(node.returns)
            self.local[node.name] = self._parameters(args)
            body = node.body
        local: _Scope = {
            arg.arg: {}
            for arg in (
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                args.vararg,
                args.kwarg,
            )
            if arg is not None
        }
        self._body(body, local)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)
        self._body(node.body, {}, is_class=True)
        self.local[node.name] = {}

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.visit(node.iter)
        self.visit(node.target)
        for condition in node.ifs:
            self.visit(condition)

    def visit_ListComp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        first, *rest = node.generators
        self.visit(first.iter)
        values = (
            [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        )
        self._body([first.target, *first.ifs, *rest, *values], {})

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp


def _structural_hashes(text: str) -> frozenset[str]:
    """Parse code and simple symbolic notation without executing either."""
    snippets = [
        text,
        *re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.IGNORECASE | re.DOTALL),
    ]
    expressions = re.findall(r"\$([^$\n]+)\$", text)
    expressions.extend(re.findall(r"\\\((.+?)\\\)", text))
    expressions.extend(re.findall(r"\\\[(.+?)\\\]", text, re.DOTALL))
    if "\n" not in text.strip():
        # Rewriting "=" as mathematical equality would turn keyword calls
        # into comparisons and discard the API's keyword labels.
        try:
            parsed = ast.parse(text.strip())
        except SyntaxError:
            expressions.append(text)
        else:
            if not any(isinstance(node, ast.keyword) for node in ast.walk(parsed)):
                expressions.append(text)
    for expr in expressions:
        expr = expr.replace("^", "**").replace(r"\times", "*").replace(r"\cdot", "*")
        expr = re.sub(r"\*\*\{([^{}]+)\}", r"**(\1)", expr)
        expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", expr)
        snippets.append(re.sub(r"(?<![<>=!])=(?!=)", "==", expr))

    hashes: set[str] = set()
    for snippet in set(snippets):
        try:
            tree = ast.parse(
                textwrap.dedent(unicodedata.normalize("NFKC", snippet)).strip()
            )
        except (SyntaxError, ValueError):
            continue
        # Avoid treating unrelated single-word prompts as equivalent identifiers.
        if not any(
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.Lambda,
                    ast.Assign,
                    ast.BinOp,
                    ast.Call,
                    ast.Compare,
                ),
            )
            for node in ast.walk(tree)
        ):
            continue
        bindings = _KeywordBindings()
        bindings.visit(tree)
        names: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                node.id = names.setdefault(node.id, str(len(names)))
            elif isinstance(node, ast.arg):
                node.arg = names.setdefault(node.arg, str(len(names)))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                node.name = names.setdefault(node.name, str(len(names)))
        bindings.normalize()
        hashes.add(_digest(ast.dump(tree)))
    return frozenset(hashes)


@dataclass(frozen=True)
class SplitRecord:
    """Produce these fingerprints before sealing. Keep held-out text private."""

    item_id: str
    sha256: str
    normalized_sha256: str
    ngram8_hashes: frozenset[str]
    ngram13_hashes: frozenset[str]
    verbatim50_hashes: frozenset[str]
    structural_hashes: frozenset[str]

    @classmethod
    def from_text(cls, item_id: str, text: str) -> SplitRecord:
        normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if not normalized:
            raise ValueError("Empty split text")
        tokens = re.findall(r"[a-z0-9_]+", normalized)

        def shingles(size: int) -> frozenset[str]:
            return frozenset(
                _digest(" ".join(tokens[i : i + size]))
                for i in range(len(tokens) - size + 1)
            )

        windows = frozenset(
            _digest(normalized[i : i + 50]) for i in range(len(normalized) - 49)
        )
        return cls(
            item_id,
            _digest(text),
            _digest(normalized),
            shingles(8),
            shingles(13),
            windows,
            _structural_hashes(text),
        )


@dataclass(frozen=True)
class BakeoffSplitManifest:
    P_core: tuple[SplitRecord, ...]
    P_fit: tuple[SplitRecord, ...]
    P_select: tuple[SplitRecord, ...]
    G_cov: tuple[SplitRecord, ...]
    G_cal: tuple[SplitRecord, ...]
    G_heldout: tuple[SplitRecord, ...]
    X_heldout: tuple[SplitRecord, ...]
    search_ppl_cap: ClassVar[float] = 1.007
    retention_ppl_cap: ClassVar[float] = 1.010

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for bank in (
            self.P_core,
            self.P_fit,
            self.P_select,
            self.G_cov,
            self.G_cal,
            self.G_heldout,
            self.X_heldout,
        ):
            if not isinstance(bank, tuple) or not bank:
                raise ValueError("Expected seven frozen, nonempty splits")
            current: set[str] = set()
            for record in bank:
                channels = (
                    record.ngram8_hashes,
                    record.ngram13_hashes,
                    record.verbatim50_hashes,
                    record.structural_hashes,
                )
                if not record.item_id or not all(
                    isinstance(c, frozenset) for c in channels
                ):
                    raise ValueError("Missing ID or split fingerprints")
                current.add("id:" + record.item_id)
                for digest in (
                    record.sha256,
                    record.normalized_sha256,
                    *(value for channel in channels for value in channel),
                ):
                    if len(digest) != 64 or any(
                        c not in "0123456789abcdef" for c in digest
                    ):
                        raise ValueError("Invalid SHA-256")
                    current.add(digest)
            if not seen.isdisjoint(current):
                raise ValueError("Cross-split ID, text or structural overlap")
            seen.update(current)

    @classmethod
    def verify_search(cls, g_cal_ratio: float) -> None:
        if not 0 < g_cal_ratio <= cls.search_ppl_cap:
            raise ValueError("G_cal perplexity outside search budget")

    def verify_retention(self, g_heldout_ratio: float) -> None:
        if not 0 < g_heldout_ratio <= self.retention_ppl_cap:
            raise ValueError("G_heldout perplexity outside retention budget")


def verify_vram_budget(active_block_peak_bytes: int) -> None:
    if (
        type(active_block_peak_bytes) is not int
        or not 0 <= active_block_peak_bytes < 2_000_000_000
    ):
        raise ValueError("Active block peak must be below 2 GB")


def verify_subspace_rank_floor(
    p_fit: Sequence[object], t_probe: int, d_max: int
) -> int:
    """Enforce the sample floor independently of numeric basis completion."""
    if any(type(n) is not int or n < 1 for n in (t_probe, d_max)):
        raise ValueError("Expected positive token count and width")
    m_fit = len(p_fit) * t_probe
    if m_fit < d_max:
        raise ValueError("M_fit below d_max")
    return m_fit


def complete_probe_basis(waveforms: Tensor) -> Tensor:
    """Return d orthonormal columns, observed row space first, then its complement.

    Completion provides readout coordinates only. It adds no observed probes.
    """
    if (
        waveforms.ndim != 2
        or waveforms.dtype not in (torch.float32, torch.float64)
        or not waveforms.numel()
        or not torch.isfinite(waveforms).all()
    ):
        raise ValueError("Expected a finite nonempty M x d tensor")
    x = waveforms.detach().to(device="cpu", dtype=torch.float64)
    _, _, vh = torch.linalg.svd(x, full_matrices=x.size(0) < x.size(1))
    pivots = vh.gather(1, vh.abs().argmax(dim=1, keepdim=True))
    basis: Tensor = (vh * pivots.sign()).T.to(waveforms)
    return basis


def verify_zero_edit_identity(w_user: Tensor, edited: Tensor) -> None:
    """Check one corresponding pair of parameter tensors."""
    if (
        w_user.dtype not in (torch.float32, torch.float64)
        or edited.dtype != w_user.dtype
    ):
        raise ValueError("Expected matching FP32 or FP64 tensors")
    if edited.shape != w_user.shape or not edited.numel():
        raise ValueError("Mismatched or empty parameters")
    limit = 1e-6 if edited.dtype == torch.float32 else 1e-12
    if not (edited - w_user).abs().max().lt(limit).item():
        raise ValueError("Zero edit exceeds drift tolerance")


def exact_integer_paired_family_lower_bound(
    count_deltas: Sequence[int], draws: int = 10000, rank: int = 99, seed: int = 34881
) -> int:
    """Zero-based order statistic of paired sums. Pass only if strictly positive."""
    if not count_deltas or any(type(x) is not int for x in count_deltas):
        raise ValueError("Expected integer family count differences")
    if type(draws) is not int or type(rank) is not int or not 0 <= rank < draws:
        raise ValueError("Invalid bootstrap rank")
    rng = random.Random(seed)
    return sorted(
        sum(rng.choices(count_deltas, k=len(count_deltas))) for _ in range(draws)
    )[rank]


@dataclass(frozen=True)
class UniqueAssignmentReport:
    assignment: tuple[int, ...]
    cost: int
    min_global_gap: int
    block_gaps: tuple[int, ...]
    strict_row_preferences: int

    @property
    def unique_global(self) -> bool:
        return self.min_global_gap > 0

    @property
    def min_block_gap(self) -> int | None:
        return min(self.block_gaps, default=None)

    @property
    def unique_within_domain(self) -> bool:
        gap = self.min_block_gap
        return gap is not None and gap > 0


def _hungarian(cost: list[list[int]]) -> tuple[int, tuple[int, ...]]:
    """Shortest augmenting paths with integer potentials and ascending tie breaks."""
    n = len(cost)
    u, v, matched, previous = ([0] * (n + 1) for _ in range(4))
    for row in range(1, n + 1):
        matched[0] = row
        j = 0
        slack: dict[int, int] = {}
        used = set()
        while matched[j]:
            used.add(j)
            i = matched[j]
            for k, value in enumerate(cost[i - 1], 1):
                if k in used:
                    continue
                reduced = value - u[i] - v[k]
                if k not in slack or reduced < slack[k]:
                    slack[k] = reduced
                    previous[k] = j
            j = min(slack, key=slack.__getitem__)
            delta = slack.pop(j)
            for k in used:
                u[matched[k]] += delta
                v[k] -= delta
            for k in slack:
                slack[k] -= delta
        while j:
            matched[j] = matched[previous[j]]
            j = previous[j]
    assignment = [0] * n
    for j, i in enumerate(matched[1:]):
        assignment[i - 1] = j
    return -v[0], tuple(assignment)


def _assignment_gap(cost: list[list[int]]) -> tuple[int, tuple[int, ...], int]:
    best, assignment = _hungarian(cost)
    high = max(map(max, cost))
    # Any assignment containing this edge costs more than n * high.
    forbidden = high + len(cost) * (high - min(map(min, cost))) + 1
    alternatives = []
    for i, j in enumerate(assignment):
        original = cost[i][j]
        cost[i][j] = forbidden
        alternatives.append(_hungarian(cost)[0])
        cost[i][j] = original
    return best, assignment, min(alternatives) - best


def unique_integer_hungarian_gap(
    cost_matrix: Sequence[Sequence[float]],
    scale: int = 10**9,
    *,
    domain_ids: Sequence[int] | None = None,
) -> UniqueAssignmentReport:
    """Forbid each selected edge in turn, globally and inside diagonal blocks.

    The standard panel interleaves eight domains. Supply labels for other layouts.
    Singleton blocks have no alternative and are omitted.
    """
    n = len(cost_matrix)
    if (
        type(scale) is not int
        or scale <= 0
        or n < 2
        or any(len(row) != n for row in cost_matrix)
    ):
        raise ValueError(
            "Expected a square matrix of order >= 2 and positive integer scale"
        )
    if any(not math.isfinite(x) for row in cost_matrix for x in row):
        raise ValueError("Nonfinite assignment cost")
    cost = [[round(x * scale) for x in row] for row in cost_matrix]
    labels = tuple(i % 8 for i in range(n)) if domain_ids is None else tuple(domain_ids)
    if len(labels) != n:
        raise ValueError("Expected one domain label per row")
    best, assignment, gap = _assignment_gap(cost)
    gaps = []
    for label in dict.fromkeys(labels):
        indices = [i for i, x in enumerate(labels) if x == label]
        if len(indices) > 1:
            gaps.append(
                _assignment_gap([[cost[i][j] for j in indices] for i in indices])[2]
            )
    strict = sum(row[i] < min(row[:i] + row[i + 1 :]) for i, row in enumerate(cost))
    return UniqueAssignmentReport(assignment, best, gap, tuple(gaps), strict)
