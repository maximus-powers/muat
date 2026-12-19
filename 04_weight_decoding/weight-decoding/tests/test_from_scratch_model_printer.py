import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from weight_decoding import (
    AntiCopyLineageAuditor,
    ClosedLoopFromScratchModelPrinter,
    RoPEOptimalTransportSynthesizer,
    UltraCircuitArchitectureSpec,
)
from weight_decoding.from_scratch_model_printer import (
    PRINT_MODES,
    Attention,
    Donor,
    PrintedModel,
    ProbeBatch,
    project_heads,
)
from weight_decoding.omnimodal_hypernetwork import STRATA


def printer() -> ClosedLoopFromScratchModelPrinter:
    return ClosedLoopFromScratchModelPrinter(
        UltraCircuitArchitectureSpec(2, 8, 2, 3, 2, 0.3, (0,)), 16, 2, 1, 10
    )


def test_relative_phase() -> None:
    torch.manual_seed(8)
    solver = RoPEOptimalTransportSynthesizer()
    cfg = json.loads(
        (
            Path(__file__).parents[1] / "configs/from_scratch_model_printer.json"
        ).read_text()
    )
    assert tuple(cfg["modes"]) == PRINT_MODES
    for n in cfg["depths"]:
        assert [solver.depth_index(i, n, n) for i in range(n)] == list(range(n))
    a = Attention(*(torch.randn(n, 4, 16, dtype=torch.double) for n in (4, 2, 2, 4)))
    x = torch.randn(12, 16, dtype=torch.double)

    def logits(w: Attention) -> Tensor:
        q, k, _ = project_heads(x, w, torch.arange(12))
        return torch.einsum("thd,shd->hts", q, k.repeat_interleave(2, 1))

    moved = solver.transport(
        a, torch.tensor([1, 0]), torch.randn(2, 2, dtype=torch.double)
    )
    torch.testing.assert_close(
        logits(moved), logits(a)[[2, 3, 0, 1]], rtol=0, atol=1e-10
    )
    torch.testing.assert_close(solver.align(moved, a), a, rtol=0, atol=1e-10)
    perm = [0, 2, 1, 3]
    broken = a._replace(q=a.q[:, perm], k=a.k[:, perm])
    assert (logits(broken) - logits(a)).abs().max() > 1


def test_specialization_and_blind_print() -> None:
    torch.manual_seed(84)
    net = printer()
    zs = torch.eye(128)[:2]
    ids = torch.tensor([0, 1, 2])
    target = torch.tensor([4, 5])
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    for _ in range(50):
        scores = torch.stack([net(z)(ids)[-1] for z in zs])
        loss = torch.nn.functional.cross_entropy(scores, target)
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
        if loss.item() < 0.02:
            break
    assert [net(z)(ids)[-1].argmax().item() for z in zs] == [4, 5]
    left, right = (net(z, mode=PRINT_MODES[3], mean=zs.mean(0))(ids) for z in zs)
    assert torch.equal(left, right)
    blind = net(
        zs[0], mode=PRINT_MODES[4], species="ssm_recurrent", target_lineage="held"
    )
    assert blind(ids).shape == (3, 16) and blind.lineages == ()
    assert torch.equal(
        net(zs[0], mode=PRINT_MODES[2])(ids), net(zs[1], mode=PRINT_MODES[2])(ids)
    )
    torch.testing.assert_close(blind(ids)[:2], blind(ids[:2]))
    blocked = Donor("held", blind, 5, torch.eye(4), zs[0])
    for mode in (PRINT_MODES[0], PRINT_MODES[1], PRINT_MODES[4]):
        with pytest.raises(ValueError):
            net(
                zs[0],
                mode=mode,
                donors=[blocked],
                target_lineage="held",
                species="ssm_recurrent",
            )


def test_sweeps_and_audit() -> None:
    torch.manual_seed(512)
    net = printer()
    z = torch.randn(128)
    ids = torch.arange(10)
    donors = [
        Donor(str(i), printer()(torch.randn(128)), i, torch.eye(4), torch.randn(128))
        for i in range(2)
    ]

    def generate(except_for: str = "") -> PrintedModel:
        return net.forward(
            z,
            mode=PRINT_MODES[5],
            target_lineage="held",
            donors=[d for d in donors if d.lineage != except_for],
        )

    initial = generate()
    counter = []

    def probes(i: int) -> Iterator[ProbeBatch]:
        counter.append(i)
        for j, stratum in enumerate(STRATA):
            yield ProbeBatch(
                stratum,
                ids + j,
                torch.zeros(len(ids), 8) if i < 2 else torch.ones(len(ids)),
            )

    refined = net(
        z,
        mode=PRINT_MODES[1],
        donors=donors,
        target_lineage="held",
        probes=probes,
        sweeps=2,
        prune=[0],
    )
    assert counter == [0, 1, 2] * 2
    assert not refined.blocks[0].attention.o[0, 0].any()
    assert initial.blocks[1].atoms is not None and refined.blocks[1].atoms is not None
    assert not torch.equal(initial.blocks[1].atoms.gate, refined.blocks[1].atoms.gate)
    assert not torch.equal(initial.blocks[0].attention.o, refined.blocks[0].attention.o)
    assert not torch.equal(initial.unembedding[0], refined.unembedding[0])
    torch.testing.assert_close(initial.unembedding[1:], refined.unembedding[1:])
    naive = net(z, mode=PRINT_MODES[6], donors=donors, target_lineage="held")
    torch.testing.assert_close(
        naive.embedding, (donors[0].model.embedding + donors[1].model.embedding) / 2
    )
    auditor = AntiCopyLineageAuditor(1 - 1e-10)
    cert = auditor.certify(initial, donors, "held", [(8, 16, 64)], generate)
    credit = cert["attribution"]
    assert (
        isinstance(credit, dict)
        and set(credit) == {"0", "1"}
        and abs(sum(credit.values()) - 1) < 1e-10
    )
    assert cert["zero_base_trunk"] and len(str(cert["sha256"])) == 64
    for lineage, inventory in (("0", []), ("held", [(2, 8, 4)])):
        with pytest.raises(ValueError):
            auditor.certify(initial, donors, lineage, inventory, generate)
    with pytest.raises(ValueError, match="copied"):
        auditor.certify(
            replace(initial, embedding=donors[0].model.embedding),
            donors,
            "held",
            [],
            generate,
        )
    rotated = RoPEOptimalTransportSynthesizer().canonical(donors[0].model, initial)
    with pytest.raises(ValueError, match="copied"):
        auditor.certify(
            replace(initial, unembedding=rotated.unembedding),
            donors,
            "held",
            [],
            generate,
        )
