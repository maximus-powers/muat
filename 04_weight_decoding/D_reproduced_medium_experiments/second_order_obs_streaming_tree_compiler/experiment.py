"""Open synthesis and selection. Only the development entry point writes fits."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode
from weight_decoding import decoder_bakeoff_contract as contract
from weight_decoding.second_order_block_compiler import DepthPlanner, edit

from common import CONFIG, STATE, Record, check, load, read
from measure import Panel
from panel import banks_open
from receiver import observe, size

TREE = contract.TreeSearch()
CFG = read(CONFIG)
MODES = ("A", "B")
ARMS = CFG["arms"]


@dataclass
class Node:
    weights: list[Tensor]
    widths: list[int]
    score: float
    ratio: float
    history: list[Record]


def install(blocks: list[Any], cols: list[Tensor], weights: list[Tensor]) -> None:
    for b, c, w in zip(blocks, cols, weights, strict=True):
        b.mlp.down_proj.weight.index_copy_(1, c, w.to(b.mlp.down_proj.weight))


def columns(blocks: list[Any], custom: bool) -> list[Tensor]:
    result = []
    for block in blocks:
        n = block.mlp.down_proj.in_features
        k = 16 if custom else 0
        result.append(
            torch.cat(
                [torch.arange(CFG["channels"] - k), torch.arange(n - k, n)]
            ).cuda()
        )
    return result


class Compiler:
    def __init__(
        self,
        model: Any,
        tok: Any,
        fit: Panel,
        select: Panel,
        base_ppl: float,
        mode: str,
        cold: bool,
    ) -> None:
        self.model, self.fit, self.select, self.base = model, fit, select, base_ppl
        self.custom = mode == "B"
        self.blocks, self.bases = size(model, fit.batch, self.custom, cold, CFG["seed"])
        self.cols = columns(self.blocks, self.custom)
        self.initial = [
            b.mlp.down_proj.weight[:, c].float()
            for b, c in zip(self.blocks, self.cols, strict=True)
        ]
        self.ref = [
            observe(model, fit.batch, b, c)
            for b, c in zip(self.blocks, self.cols, strict=True)
        ]
        self.cov = [
            observe(model, fit.prose, b, c, True)[0]
            for b, c in zip(self.blocks, self.cols, strict=True)
        ]
        for w, (x, y), g in zip(self.initial, self.ref, self.cov, strict=True):
            check(edit(w, x, torch.zeros_like(y), g, y[0], damping=1) is w, "Zero edit")
        hidden = model.model(
            **fit.batch, use_cache=False, output_hidden_states=True
        ).hidden_states
        start = -4 if self.custom else -3
        states = torch.stack(
            [hidden[start][:, -1].float()]
            + [v @ b.T for (_, v), b in zip(self.ref, self.bases, strict=True)]
        )
        self.plan = DepthPlanner.fit(states)
        self.z0 = states[-1]
        head = model.lm_head.weight.float()
        choices = head[fit.ids]
        direction = torch.nn.functional.normalize(
            choices[fit.y] - choices.mean(0), dim=1
        )
        self.star = self.z0 + CFG["strength"] * direction * self.z0.norm(
            dim=1, keepdim=True
        )
        self.stop = head[tok.eos_token_id] * model.model.norm.weight.float()
        self.root = Node(
            self.initial, [16, 16] if self.custom else [0, 0], -1e9, 1.0, []
        )

    def step(self, parent: Node, i: int, arm: str, damping: float, width: int) -> Node:
        install(self.blocks, self.cols, parent.weights)
        w = parent.weights[i].clone()
        widths = parent.widths.copy()
        if self.custom and width == 8 and widths[i] == 16:
            w[:, 8:16] += w[:, -8:]
            w[:, -8:] = 0
            widths[i] = 8
        if arm in ("one_shot", "teacher_forced"):
            x, y = self.ref[i]
        else:
            x, y = observe(self.model, self.fit.batch, self.blocks[i], self.cols[i])
        x = x.clone()
        cov = self.cov[i].clone()
        if self.custom and widths[i] == 8:
            x[:, -8:] = 0
            cov[:, -8:] = 0
        offset = self.plan(self.z0, self.star, (i + 1) / 2) - self.z0
        if arm == "one_shot" and i:
            offset -= self.plan(self.z0, self.star, 0.5) - self.z0
        residual = self.ref[i][1] + offset @ self.bases[i] - y
        new = edit(
            w,
            x,
            residual,
            cov,
            self.stop @ self.bases[i],
            damping=damping,
            curvature=arm != "ridge_cold",
            protect=0 if arm in ("ridge_cold", "curvature") else CFG["protect"],
            penalty=0
            if arm in ("ridge_cold", "curvature", "null_space")
            else CFG["penalty"],
        )
        if self.custom and widths[i] == 8:
            new[:, -8:] = 0
        weights = parent.weights.copy()
        weights[i] = new
        install(self.blocks, self.cols, weights)
        logits, ppl = self.select.scores(self.model)
        score = -float(torch.nn.functional.cross_entropy(logits, self.select.y))
        ratio = ppl / self.base
        contract.verify_vram_budget(torch.cuda.max_memory_allocated())
        return Node(
            weights,
            widths,
            score,
            ratio,
            parent.history
            + [
                {
                    "layer": i,
                    "damping": damping,
                    "width": widths[i],
                    "ratio": ratio,
                    "score": score,
                }
            ],
        )

    def search(self, arm: str) -> tuple[Node, int, list[Record]]:
        grid = CFG["damping"]
        trace: list[Record] = []

        def propose(parent: Node, i: int, k: int) -> Node:
            child = self.step(
                parent,
                i,
                arm,
                grid[k % 4] * (2 if k >= 4 else 1),
                CFG["width"][k // 4] if self.custom else 0,
            )
            trace.append(child.history[-1])
            return child

        def rank(nodes: list[Node]) -> list[Node]:
            feasible = []
            for n in nodes:
                if 0 < n.ratio <= contract.BakeoffSplitManifest.search_ppl_cap:
                    TREE.verify_inputs("P_fit", ("P_select", "G_cal"), n.ratio)
                    feasible.append(n)
            check(bool(feasible), "No admissible candidate")
            return sorted(feasible, key=lambda n: -n.score)

        with FlopCounterMode(display=False) as counter:
            if arm == "process_verified_tree":
                beam = [self.root]
                for i in range(2):
                    children = [
                        propose(beam[k % len(beam)], i, k)
                        for k in range(TREE.candidates_per_layer)
                    ]
                    beam = rank(children)[: TREE.beam_width]
                winner = beam[0]
            elif arm in TREE.controls:
                multi = arm == "matched_flop_multi_sweep_s1"
                node = self.root
                final = []
                for j in range(4):
                    if not multi:
                        node = self.root
                    for i in range(2):
                        for sub in range(2):
                            node = propose(node, i, (j + sub) % 4 + 4 * ((j + i) % 2))
                    final.append(node)
                winner = node if multi else rank(final)[0]
            else:
                node = self.root
                for i in range(2):
                    node = propose(node, i, 1 + 4 * i)
                winner = node
        return winner, int(counter.get_total_flops()), trace


def restore(model: Any, fit: Panel, mode: str, arm: str) -> None:
    blocks, _ = size(model, fit.batch, mode == "B", arm == "ridge_cold", CFG["seed"])
    data = load_file(str(STATE / "open" / f"{mode}-{arm}.safetensors"))
    install(blocks, columns(blocks, mode == "B"), [data[str(i)] for i in range(2)])


@torch.inference_mode()
def develop() -> Record:
    check("L4" in torch.cuda.get_device_name(), "L4 required")
    model, tok = load()
    banks = banks_open()
    fit = Panel(tok, banks["P_fit"], banks["G_cov"])
    select = Panel(tok, banks["P_select"], banks["G_cal"])
    model.cuda()
    base = select.result(model, tok)
    result: Record = {"base": base, "device": torch.cuda.get_device_name(), "modes": {}}
    original = list(model.model.layers)
    depth = len(original)
    folder = STATE / "pending"
    folder.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        rows: Record = {}
        for arm in ARMS:
            if arm in ("ridge_cold", "curvature"):
                model.model.layers = torch.nn.ModuleList(
                    original[:-2] + copy.deepcopy(original[-2:])
                )
                model.config.num_hidden_layers = depth
                compiler = Compiler(
                    model, tok, fit, select, base["ppl"], mode, arm == "ridge_cold"
                )
            node, flops, trace = compiler.search(arm)
            install(compiler.blocks, compiler.cols, node.weights)
            row = select.result(model, tok)
            check(abs(row["ppl"] / base["ppl"] - node.ratio) < 1e-6, "Reinstall drift")
            rows[arm] = row | {
                "flops": flops,
                "score": node.score,
                "ratio": node.ratio,
                "widths": node.widths,
                "path": node.history,
                "trace": trace,
            }
            save_file(
                {str(i): w.contiguous().cpu() for i, w in enumerate(node.weights)},
                str(folder / f"{mode}-{arm}.safetensors"),
            )
            print(mode, arm, flops, sum(row["correct"]), node.ratio, flush=True)
            install(compiler.blocks, compiler.cols, compiler.initial)
        tree = rows["process_verified_tree"]
        rows["tree_wins"] = TREE.wins(
            tree["score"],
            tree["flops"],
            {key: (rows[key]["score"], rows[key]["flops"]) for key in TREE.controls},
        ) and all(
            rows[k]["ratio"] <= 1.007 for k in [*TREE.controls, "process_verified_tree"]
        )
        result["modes"][mode] = rows
    result["peak_bytes"] = torch.cuda.max_memory_allocated()
    contract.verify_vram_budget(result["peak_bytes"])
    return result
