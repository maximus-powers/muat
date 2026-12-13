"""Pluggable Model-Zoo Factory for Behavioral Tomography & Native Editing.

Implements the four interfaces specified in `milestones/MODEL_ZOOS.md`:
- `TaskSpec`: Domain inputs, target/protected regions, and behavioral distances.
- `ArchSpec`: Generic PyTorch `nn.Module` builders and gauge reparametrizations.
- `SignatureProtocol`: Hook-based `Obs_IO`, `Obs_1^ko`, `Obs_2^ko`, and `evalAttr`
  extraction on arbitrary PyTorch modules (no `SubjectModel` coupling).
- `ZooAuditGate`: Lineage-disjoint split checks, gauge-twin verification,
  4-role probe bank isolation (`P_enc`, `P_opt`, `P_val`, `P_audit_sealed`),
  and blinded evaluation views.
"""
from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.nn as nn

PROBE_ROLES = ("P_enc", "P_opt", "P_val", "P_audit_sealed")


def state_dict_sha256(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest of a module's parameters."""
    h = hashlib.sha256()
    with torch.no_grad():
        for name, tensor in sorted(model.state_dict().items()):
            arr = tensor.detach().cpu().contiguous().to(torch.float64)
            h.update(name.encode("utf-8"))
            h.update(arr.numpy().tobytes())
    return h.hexdigest()


def flatten_params(model: nn.Module) -> list[float]:
    """Flatten module parameters in deterministic key order."""
    out: list[float] = []
    with torch.no_grad():
        for _name, tensor in sorted(model.state_dict().items()):
            out.extend(
                float(x) for x in tensor.detach().cpu().reshape(-1).tolist()
            )
    return out


class TaskSpec(Protocol):
    """Protocol for behavioral families with target and protected domains."""

    task_id: str
    revision: str

    def probe_banks(self) -> dict[str, torch.Tensor]:
        """Return isolated 4-role probe tensors keyed by `PROBE_ROLES`."""

    def domain_grid(self) -> dict[str, torch.Tensor]:
        """Return full, target, and protected evaluation grids."""

    def ground_truth(
        self, z: tuple[float, ...], inputs: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate exact target specification at behavioral coordinate `z`."""


class ArchSpec(Protocol):
    """Protocol for building subject `nn.Module`s across weight gauges."""

    arch_id: str
    hook_layer: str

    def build_subject(
        self, z: tuple[float, ...], gauge: str = "canonical"
    ) -> nn.Module:
        """Instantiate a PyTorch module realizing coordinate `z` in `gauge`."""


class TwoRaySharedNet(nn.Module):
    """Fixed shared-parameter graph `h = x1 + b*x2, y = ReLU(a*h - 1)`."""

    def __init__(self, a: float, b: float) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.tensor(float(b), dtype=torch.float64))
        self.a = nn.Parameter(torch.tensor(float(a), dtype=torch.float64))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x64 = x.to(torch.float64)
        h = x64[:, 0] + self.b * x64[:, 1]
        return self.act(self.a * h - 1.0).unsqueeze(-1)


class CoupledTwoRayNet(nn.Module):
    """Identically coupled two-ray control `y = ReLU(a*(x1 + x2) - 1)`."""

    def __init__(self, a: float) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a), dtype=torch.float64))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x64 = x.to(torch.float64)
        return self.act(self.a * (x64[:, 0] + x64[:, 1]) - 1.0).unsqueeze(-1)


class BilinearDenseB1Net(nn.Module):
    """Fixed width-2 shallow ReLU network `B1` on `(vec(X), t) in R^5`."""

    def __init__(
        self,
        normals: torch.Tensor,
        out_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden = nn.Linear(5, 2, bias=False, dtype=torch.float64)
        self.channels = nn.ReLU()
        self.readout = nn.Linear(2, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.hidden.weight.copy_(normals.to(torch.float64))
            w_out = (
                torch.tensor([[0.5, 0.5]], dtype=torch.float64)
                if out_weights is None
                else out_weights.to(torch.float64).reshape(1, 2)
            )
            self.readout.weight.copy_(w_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.channels(self.hidden(x.to(torch.float64)))
        return self.readout(h)


class BilinearSeparableB2Net(nn.Module):
    """Separable row/column filter realization `B2` of the bilinear family."""

    def __init__(self, u: float, v: float, swap_slots: bool = False) -> None:
        super().__init__()
        self.row_filter = nn.Parameter(
            torch.tensor([1.0, float(u)], dtype=torch.float64)
        )
        self.col_filter = nn.Parameter(
            torch.tensor([1.0, float(v)], dtype=torch.float64)
        )
        t_signs = [-1.0, 1.0] if swap_slots else [1.0, -1.0]
        self.t_Coupling = nn.Parameter(
            torch.tensor(t_signs, dtype=torch.float64), requires_grad=False
        )
        self.channels = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x64 = x.to(torch.float64)
        mat = x64[:, :4].reshape(-1, 2, 2)
        t_val = x64[:, 4:5]
        l_val = torch.einsum(
            "i,bij,j->b", self.row_filter, mat, self.col_filter
        ).unsqueeze(-1)
        pre = torch.cat(
            [
                l_val + self.t_Coupling[0] * t_val,
                l_val + self.t_Coupling[1] * t_val,
            ],
            dim=-1,
        )
        h = self.channels(pre)
        return 0.5 * h.sum(dim=-1, keepdim=True)


class ExposedChannelCircuitNet(nn.Module):
    """Generic exposed-channel ReLU circuit for `Obs_IO / Obs_1^ko / Obs_2^ko`."""

    def __init__(
        self,
        slopes: list[float],
        biases: list[float],
        out_weights: list[float],
        aggregator: str = "sum",
    ) -> None:
        super().__init__()
        width = len(slopes)
        self.pre = nn.Linear(1, width, bias=True, dtype=torch.float64)
        self.channels = nn.ReLU()
        self.out_weights = nn.Parameter(
            torch.tensor(out_weights, dtype=torch.float64)
        )
        self.aggregator = aggregator
        with torch.no_grad():
            self.pre.weight.copy_(
                torch.tensor(slopes, dtype=torch.float64).reshape(width, 1)
            )
            self.pre.bias.copy_(torch.tensor(biases, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.channels(self.pre(x.to(torch.float64)))
        weighted = h * self.out_weights.unsqueeze(0)
        if self.aggregator == "sum":
            return weighted.sum(dim=-1, keepdim=True)
        if self.aggregator == "max2":
            return torch.maximum(weighted[:, 0], weighted[:, 1]).unsqueeze(-1)
        if self.aggregator == "max3":
            m12 = torch.maximum(weighted[:, 0], weighted[:, 1])
            return torch.maximum(m12, weighted[:, 2]).unsqueeze(-1)
        raise ValueError(f"Unsupported aggregator: {self.aggregator}")


class TwoRayTaskSpec:
    """Witness 1 task specification on `D1 U D2`."""

    task_id = "witness1_two_ray"
    revision = "1.0.0"

    def probe_banks(self) -> dict[str, torch.Tensor]:
        return {
            "P_enc": torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
            "P_opt": torch.tensor(
                [[0.75, 0.0], [0.95, 0.0], [0.0, 0.75], [0.0, 0.95]],
                dtype=torch.float64,
            ),
            "P_val": torch.tensor(
                [[0.60, 0.0], [0.85, 0.0], [0.0, 0.60], [0.0, 0.85]],
                dtype=torch.float64,
            ),
            "P_audit_sealed": torch.tensor(
                [
                    [0.55, 0.0],
                    [0.70, 0.0],
                    [0.90, 0.0],
                    [0.98, 0.0],
                    [0.0, 0.55],
                    [0.0, 0.70],
                    [0.0, 0.90],
                    [0.0, 0.98],
                ],
                dtype=torch.float64,
            ),
        }

    def domain_grid(self) -> dict[str, torch.Tensor]:
        s = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
        zeros = torch.zeros_like(s)
        d1 = torch.stack([s, zeros], dim=-1)
        d2 = torch.stack([zeros, s], dim=-1)
        return {"D1": d1, "D2": d2, "full": torch.cat([d1, d2], dim=0)}

    def ground_truth(
        self, z: tuple[float, ...], inputs: torch.Tensor
    ) -> torch.Tensor:
        u, v = float(z[0]), float(z[1])
        x64 = inputs.to(torch.float64)
        pre = (1.0 + u) * x64[:, 0] + (1.0 + v) * x64[:, 1] - 1.0
        return torch.relu(pre).unsqueeze(-1)


class BilinearWitnessTaskSpec:
    """Witness 2 interacting bilinear ReLU specification on `[-1,1]^5`."""

    task_id = "witness2_bilinear"
    revision = "1.0.0"

    def probe_banks(self) -> dict[str, torch.Tensor]:
        return {
            "P_enc": torch.tensor(
                [
                    [0.0, 0.0, 1.0, 0.0, 0.0],  # (E21, 0) -> u
                    [0.0, 1.0, 0.0, 0.0, 0.0],  # (E12, 0) -> v
                ],
                dtype=torch.float64,
            ),
            "P_opt": torch.tensor(
                [
                    [1.0, 0.0, 0.0, 1.0, 0.0],  # (E11+E22, 0)
                    [0.0, 0.0, 0.8, 0.0, 0.2],
                    [0.0, 0.8, 0.0, 0.0, -0.2],
                ],
                dtype=torch.float64,
            ),
            "P_val": torch.tensor(
                [
                    [0.5, 0.5, 0.5, 0.5, 0.25],
                    [0.5, -0.5, 0.5, -0.5, 0.5],
                    [0.0, 0.0, 0.0, 0.9, 0.0],
                ],
                dtype=torch.float64,
            ),
            "P_audit_sealed": torch.tensor(
                [
                    [1.0, 1.0, 1.0, 1.0, 0.0],
                    [1.0, -1.0, -1.0, 1.0, 0.4],
                    [0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.7, 0.9, 0.0, 0.0, 0.3],
                    [-0.4, 0.8, 0.0, 0.0, -0.6],
                ],
                dtype=torch.float64,
            ),
        }

    def domain_grid(self) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(20261209)
        rand_full = 2.0 * torch.rand((64, 5), generator=gen, dtype=torch.float64) - 1.0
        corners = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        prot = rand_full.clone()
        prot[:, 2] = 0.0
        prot[:, 3] = 0.0
        return {
            "full": torch.cat([corners, rand_full], dim=0),
            "protected": prot,
        }

    def ground_truth(
        self,
        z: tuple[float, ...],
        inputs: torch.Tensor,
        interaction_sign: float = 1.0,
    ) -> torch.Tensor:
        u, v = float(z[0]), float(z[1])
        x64 = inputs.to(torch.float64)
        l_val = (
            x64[:, 0]
            + v * x64[:, 1]
            + u * x64[:, 2]
            + interaction_sign * (u * v) * x64[:, 3]
        )
        t_val = x64[:, 4]
        out = 0.5 * (torch.relu(l_val + t_val) + torch.relu(l_val - t_val))
        return out.unsqueeze(-1)


class TwoRayArchSpec:
    """ArchSpec for Witness 1 fixed shared-parameter graph."""

    arch_id = "two_ray_shared_v1"
    hook_layer = "act"

    def build_subject(
        self, z: tuple[float, ...], gauge: str = "canonical"
    ) -> nn.Module:
        u, v = float(z[0]), float(z[1])
        _ = gauge
        a = 1.0 + u
        b = (1.0 + v) / (1.0 + u)
        return TwoRaySharedNet(a=a, b=b)


class BilinearDenseB1ArchSpec:
    """ArchSpec for Witness 2 dense width-2 ReLU graph (`S_2 x R_{>0}^2`)."""

    arch_id = "bilinear_dense_b1_v1"
    hook_layer = "channels"

    def build_subject(
        self, z: tuple[float, ...], gauge: str = "canonical"
    ) -> nn.Module:
        u, v = float(z[0]), float(z[1])
        n0 = [1.0, v, u, u * v, 1.0]
        n1 = [1.0, v, u, u * v, -1.0]
        normals = torch.tensor([n0, n1], dtype=torch.float64)
        out_w = torch.tensor([0.5, 0.5], dtype=torch.float64)
        if gauge == "s2_swap":
            normals = normals[[1, 0]]
        elif gauge == "pos_rescale_2x":
            scale = torch.tensor([2.0, 0.5], dtype=torch.float64)
            normals = normals * scale.unsqueeze(-1)
            out_w = out_w / scale
        elif gauge != "canonical":
            raise ValueError(f"Unknown gauge: {gauge}")
        return BilinearDenseB1Net(normals=normals, out_weights=out_w)


class BilinearSeparableB2ArchSpec:
    """ArchSpec for Witness 2 separable filter graph `B2`."""

    arch_id = "bilinear_sep_b2_v1"
    hook_layer = "channels"

    def build_subject(
        self, z: tuple[float, ...], gauge: str = "canonical"
    ) -> nn.Module:
        u, v = float(z[0]), float(z[1])
        return BilinearSeparableB2Net(
            u=u, v=v, swap_slots=(gauge == "s2_swap")
        )


@dataclass
class SignatureProtocol:
    """Generic PyTorch hook-based behavioral and knockout signature extractor."""

    protocol_id: str = "muat_sig_v1"
    include_order1_ko: bool = True
    include_order2_ko: bool = True
    include_eval_attr: bool = True

    def extract(
        self,
        model: nn.Module,
        probes: torch.Tensor,
        hook_layer: str | None = None,
    ) -> dict[str, Any]:
        """Extract `Obs_IO`, `Obs_1^ko`, `Obs_2^ko`, and `evalAttr` profiles."""
        model.eval()
        p64 = probes.to(torch.float64)
        with torch.no_grad():
            base_out = model(p64).detach().cpu()

        result: dict[str, Any] = {
            "protocol_id": self.protocol_id,
            "obs_io": [float(x) for x in base_out.reshape(-1).tolist()],
        }
        if not hook_layer:
            return result

        modules = dict(model.named_modules())
        if hook_layer not in modules:
            return result
        target_mod = modules[hook_layer]

        captured: list[torch.Tensor] = []

        def _capture_hook(
            _mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor
        ) -> None:
            captured.append(out.detach().cpu())

        h_cap = target_mod.register_forward_hook(_capture_hook)
        try:
            with torch.no_grad():
                _ = model(p64)
        finally:
            h_cap.remove()

        if not captured or captured[0].ndim < 2:
            return result

        chan_acts = captured[0]
        num_channels = int(chan_acts.shape[-1])
        result["exposed_width"] = num_channels

        if self.include_order1_ko:
            ko1_deltas: list[list[float]] = []
            for idx in range(num_channels):
                ko_out = self._run_with_masked_channels(
                    model, p64, target_mod, (idx,)
                )
                delta = (base_out - ko_out).reshape(-1).tolist()
                ko1_deltas.append([round(float(d), 10) for d in delta])
            # Unordered multiset representation (sorted tuples)
            ko1_sorted = sorted(ko1_deltas)
            result["obs_1_ko_unordered"] = ko1_sorted
            result["obs_1_ko_sq_sum"] = [
                round(
                    sum(ko1_sorted[c][m] ** 2 for c in range(num_channels)), 10
                )
                for m in range(p64.shape[0])
            ]

        if self.include_order2_ko and num_channels >= 2:
            ko2_deltas: list[list[float]] = []
            for i in range(num_channels):
                for j in range(i + 1, num_channels):
                    ko_out = self._run_with_masked_channels(
                        model, p64, target_mod, (i, j)
                    )
                    delta = (base_out - ko_out).reshape(-1).tolist()
                    ko2_deltas.append([round(float(d), 10) for d in delta])
            ko2_sorted = sorted(ko2_deltas)
            result["obs_2_ko_unordered"] = ko2_sorted

        if self.include_eval_attr and self.include_order1_ko:
            atoms: list[dict[str, Any]] = []
            for delta_vec in result["obs_1_ko_unordered"]:
                mass = sum(abs(v) for v in delta_vec)
                if mass > 1e-12:
                    direction = [round(v / mass, 10) for v in delta_vec]
                    atoms.append({"mass": round(mass, 10), "dir": direction})
            # Merge collinear positive atoms so positive splits share exact atoms
            merged: dict[tuple[float, ...], float] = {}
            for atom in atoms:
                key = tuple(atom["dir"])
                merged[key] = round(merged.get(key, 0.0) + atom["mass"], 10)
            result["eval_attr_atoms"] = [
                {"dir": list(k), "mass": v} for k, v in sorted(merged.items())
            ]

        return result

    @staticmethod
    def _run_with_masked_channels(
        model: nn.Module,
        probes: torch.Tensor,
        target_mod: nn.Module,
        indices: tuple[int, ...],
    ) -> torch.Tensor:
        def _mask_hook(
            _mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor
        ) -> torch.Tensor:
            masked = out.clone()
            for c_idx in indices:
                masked[..., c_idx] = 0.0
            return masked

        handle = target_mod.register_forward_hook(_mask_hook)
        try:
            with torch.no_grad():
                return model(probes).detach().cpu()
        finally:
            handle.remove()


@dataclass
class SubjectRecord:
    """Canonical manifest entry for a generated or fetched subject model."""

    subject_id: str
    zoo_tier: str
    split: str
    lineage_id: str
    task_id: str
    arch_id: str
    gauge_variant: str
    gauge_group_id: str
    control_z: list[float]
    checkpoint_sha256: str
    param_vector: list[float]
    probe_signatures: dict[str, dict[str, Any]]
    eval_summary: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def blind_view(
        self,
        salt: str = "muat_blind_v1",
        allowed_banks: tuple[str, ...] = ("P_enc",),
        allowed_fields: tuple[str, ...] = ("obs_io",),
    ) -> dict[str, Any]:
        """Return an opaque ID and strictly permitted observation fields only."""
        opaque_id = hashlib.sha256(
            f"{salt}:{self.subject_id}".encode()
        ).hexdigest()[:16]
        obs_out: dict[str, dict[str, Any]] = {}
        for bank in allowed_banks:
            if bank == "P_audit_sealed":
                raise ValueError(
                    "blind_view forbids exposing P_audit_sealed during dev/discovery"
                )
            raw_sig = self.probe_signatures.get(bank, {})
            obs_out[bank] = {
                k: v for k, v in raw_sig.items() if k in allowed_fields
            }
        return {
            "opaque_id": opaque_id,
            "split": self.split,
            "observations": obs_out,
        }


class ZooAuditGate:
    """Deterministic anti-leakage and gauge-consistency auditor for Model Zoos."""

    @staticmethod
    def verify_population(
        records: list[SubjectRecord],
        probe_banks_by_task: dict[str, dict[str, torch.Tensor]],
    ) -> dict[str, Any]:
        if not records:
            raise ValueError("Cannot audit an empty model-zoo population")

        # 1. Verify 4-role probe bank AND row-level isolation per task
        bank_hashes: dict[str, dict[str, str]] = {}
        for task_id, banks in probe_banks_by_task.items():
            seen_hashes: dict[str, str] = {}
            seen_rows: dict[tuple[float, ...], str] = {}
            bank_hashes[task_id] = {}
            for role in PROBE_ROLES:
                if role not in banks:
                    raise ValueError(f"Task {task_id} missing probe bank {role}")
                arr = banks[role].detach().cpu().contiguous().to(torch.float64)
                digest = hashlib.sha256(arr.numpy().tobytes()).hexdigest()
                if digest in seen_hashes:
                    raise ValueError(
                        f"Probe bank collision in {task_id}: {role} == "
                        f"{seen_hashes[digest]}"
                    )
                seen_hashes[digest] = role
                bank_hashes[task_id][role] = digest
                for r_idx in range(arr.shape[0]):
                    row_key = tuple(
                        round(float(v), 9) for v in arr[r_idx].reshape(-1).tolist()
                    )
                    if row_key in seen_rows:
                        raise ValueError(
                            f"Probe row overlap in {task_id}: row {row_key} "
                            f"shared between {seen_rows[row_key]} and {role}"
                        )
                    seen_rows[row_key] = role

        # 2. Verify lineage & checkpoint SHA disjointness across splits
        lineages_by_split: dict[str, set[str]] = {}
        shas_by_split: dict[str, set[str]] = {}
        for rec in records:
            lineages_by_split.setdefault(rec.split, set()).add(rec.lineage_id)
            shas_by_split.setdefault(rec.split, set()).add(
                rec.checkpoint_sha256
            )

        splits = sorted(lineages_by_split.keys())
        for i, s1 in enumerate(splits):
            for s2 in splits[i + 1 :]:
                overlap_lin = lineages_by_split[s1] & lineages_by_split[s2]
                if overlap_lin:
                    raise ValueError(
                        f"Lineage leakage between {s1} and {s2}: "
                        f"{sorted(overlap_lin)[:3]}"
                    )
                overlap_sha = shas_by_split[s1] & shas_by_split[s2]
                if overlap_sha:
                    raise ValueError(
                        f"Checkpoint hash leakage between {s1} and {s2}"
                    )

        # 3. Verify gauge-equivalent twins have distinct weights & identical Obs_IO
        gauge_groups: dict[str, list[SubjectRecord]] = {}
        for rec in records:
            gauge_groups.setdefault(rec.gauge_group_id, []).append(rec)

        verified_gauge_pairs = 0
        for gid, grp in gauge_groups.items():
            if len(grp) < 2:
                continue
            ref_io = grp[0].probe_signatures["P_enc"]["obs_io"]
            same_arch_shas: dict[str, set[str]] = {}
            for member in grp:
                io = member.probe_signatures["P_enc"]["obs_io"]
                max_diff = max(
                    abs(a - b) for a, b in zip(ref_io, io, strict=True)
                )
                if max_diff > 1e-7:
                    raise ValueError(
                        f"Gauge group {gid} differed on Obs_IO by {max_diff}"
                    )
                same_arch_shas.setdefault(member.arch_id, set()).add(
                    member.checkpoint_sha256
                )
            for arch_shas in same_arch_shas.values():
                if len(arch_shas) >= 2:
                    verified_gauge_pairs += 1

        return {
            "audit_passed": True,
            "total_subjects": len(records),
            "splits": {s: len(v) for s, v in lineages_by_split.items()},
            "verified_gauge_groups": verified_gauge_pairs,
            "bank_hashes": bank_hashes,
        }
