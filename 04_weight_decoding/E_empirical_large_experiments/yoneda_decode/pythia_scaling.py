"""Full-parameter causal language model specialization and operator rank sweep."""

import copy
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .protocol import PYTHIA_REVISION, SEED, paired_family_assignments
from .reasoning import (
    PROBE_TRIPLES,
    RULES,
    TEST_TRIPLES,
    TRAIN_TRIPLES,
    Example,
    examples,
)
from .training import (
    Batch,
    Commit,
    Task,
    accuracy,
    evaluate,
    fit,
    predict,
    record,
    save_state,
    summarize,
    timed_decode,
)

MODEL = "EleutherAI/pythia-70m"


def tokenize(tokenizer, data: list[Example], device: str = "cuda") -> Batch:
    """Verify stable context boundaries and build causal attention masks."""
    sequences, spans, sizes = [], [], []
    for row in data:
        prefix = tokenizer.encode(row.prompt, add_special_tokens=False)
        for choice in row.choices:
            full = tokenizer.encode(row.prompt + choice, add_special_tokens=False)
            if full[: len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError("Unstable continuation boundary")
            answer = full[len(prefix) :]
            sequences.append(prefix + answer[:-1])
            spans.append([(len(prefix) - 1 + i, v) for i, v in enumerate(answer)])
            sizes.append(len(choice.encode("utf-8")))
    width = max(map(len, sequences))
    tokens = torch.zeros(len(sequences), width, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    positions = torch.zeros(len(spans), max(map(len, spans)), dtype=torch.long)
    labels = torch.full_like(positions, -100)
    for i, (sequence, span) in enumerate(zip(sequences, spans, strict=True)):
        tokens[i, : len(sequence)] = torch.tensor(sequence)
        mask[i, : len(sequence)] = 1
        for j, (pos, value) in enumerate(span):
            positions[i, j] = pos
            labels[i, j] = value
    return tuple(
        t.reshape(len(data), 4, -1).to(device)
        for t in (tokens, mask, positions, labels, torch.tensor(sizes))
    )


class ChoiceScorer(nn.Module):
    """Negative teacher-forced continuation NLL per UTF-8 byte, all vocabulary rows."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        tokens: Tensor,
        mask: Tensor,
        positions: Tensor,
        labels: Tensor,
        sizes: Tensor,
    ) -> Tensor:
        hidden = self.model.gpt_neox(
            tokens.flatten(0, 1),
            attention_mask=mask.flatten(0, 1),
            use_cache=False,
        )[0]
        rows = torch.arange(len(hidden), device=hidden.device)[:, None]
        selected = hidden[rows, positions.flatten(0, 1)]
        logits = self.model.embed_out(selected).float()
        nll = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), reduction="none"
        )
        return -(nll.view_as(labels).sum(-1) / sizes.squeeze(-1))


def specialize(
    base: nn.Module, batch: Batch, y: Tensor, probes: Batch, held: Batch, labels: Tensor
) -> dict:
    model = copy.deepcopy(base).train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, fused=True)
    losses = []
    for _ in range(8):
        for ix in torch.randperm(len(y), device=y.device).split(16):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*(t[ix] for t in batch))
                loss = F.cross_entropy(logits, y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
    model.eval()
    response = predict(model, {}, probes)
    score = predict(model, {}, held).argmax(1).eq(labels).float().mean()
    if not response.isfinite().all() or not torch.stack(losses).isfinite().all():
        raise ArithmeticError("Nonfinite language model specialization")
    return {
        "response": response.cpu(),
        "target": response.clone().cpu(),
        "accuracy": score.item(),
        "final_loss": losses[-1].item(),
    }


def cohort(
    base: nn.Module, tokenizer, root: Path, commit: Commit
) -> tuple[list[Task], Batch, dict]:
    probes = tokenize(tokenizer, examples(None))
    tasks, scores = [], {}
    for i, family in enumerate(RULES):
        torch.manual_seed(SEED + i)
        rows = examples(family)
        labels = torch.tensor([row.label for row in rows], device="cuda")
        held = tokenize(tokenizer, rows[320:])
        path = root / f"teacher_{i}.pt"
        if path.exists():
            row = torch.load(path, weights_only=True)
        else:
            row = specialize(
                base, tokenize(tokenizer, rows[:320]), labels[:320],
                probes, held, labels[320:],
            )
            save_state(path, row, commit)
        tasks.append(Task(
            row["response"].cuda(), row["target"].cuda(), held,
            labels[320:],
        ))
        scores[family] = {
            "accuracy": row["accuracy"], "loss": row["final_loss"],
            "split": "train" if i < 20 else "validation" if i < 26 else "test",
        }
    return tasks, probes, scores


def label_histograms() -> dict[str, dict[str, dict[str, int]]]:
    """Record actual label distributions on probe, fit, test and full-cube splits."""

    def counts(triples, rule) -> dict[str, int]:
        hist = Counter(rule(*t) for t in triples)
        return {str(c): int(hist.get(c, 0)) for c in range(4)}

    full_cube = PROBE_TRIPLES + TRAIN_TRIPLES + TEST_TRIPLES
    return {
        name: {
            "probe": counts(PROBE_TRIPLES, rule),
            "fit": counts(TRAIN_TRIPLES, rule),
            "test": counts(TEST_TRIPLES, rule),
            "full_cube": counts(full_cube, rule),
        }
        for name, rule in RULES.items()
    }


def run_pythia(root: Path, commit: Commit, stamp: str) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lm = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=PYTHIA_REVISION, trust_remote_code=False, use_safetensors=True
    )
    revision = PYTHIA_REVISION
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=PYTHIA_REVISION, trust_remote_code=False
    )
    assert lm.config.hidden_size == 512 and lm.config.num_hidden_layers == 6
    template = ChoiceScorer(lm).cuda().eval()
    tasks, probes, scores = cohort(template, tokenizer, root / stamp / revision, commit)
    train, validation, test = tasks[:20], tasks[20:26], tasks[26:]
    report = {
        "stamp": stamp,
        "revision": revision,
        "rank_comparison_scope": "descriptive_three_rank_ladder",
        "label_histograms": label_histograms(),
        "teachers": scores,
        "Base-Pythia-70M": mean(accuracy(template, {}, t) for t in test),
        "ranks": {},
    }
    for rank in (16, 64, 512):
        model, stats = fit(template, train, probes, rank, None)
        result = evaluate(model, template, train, test, stats, "Pythia-70M")
        result["whole_base_family_assignment"] = paired_family_assignments(
            result["assignment"]["matrix"]
        )
        result["Yoneda-CoupledVJP"] = result["assignment"]["matched"]
        result["validation_accuracy"] = mean(
            accuracy(template, timed_decode(model, t.response)[0], t)
            for t in validation
        )
        del model
        local, _ = fit(template, train, probes, rank, None, coupled=False)
        result["Uncoupled-Ablation"] = mean(
            accuracy(template, timed_decode(local, t.response)[0], t) for t in test
        )
        del local
        report["ranks"][str(rank)] = result
        record(root / "pythia_partial.json", report, commit)
    record(root / "pythia_metrics.json", report, commit)
    summarize(root, stamp, commit)
    return report
