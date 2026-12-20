import json
import math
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
    for _ in range(120):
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
    auditor = AntiCopyLineageAuditor()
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


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
@pytest.mark.parametrize("position", [256, 4096, 8192])
def test_long_rotary_phase(device: str, position: int) -> None:
    from weight_decoding.from_scratch_model_printer import rotary

    x = torch.zeros(2, 1, 64, device=device, dtype=torch.bfloat16)
    x[:, 0, 0] = 1
    rotated = rotary(x, torch.arange(position, position + 2, device=device))
    assert rotated.dtype == x.dtype
    logit = (rotated[0].float() * rotated[1].float()).sum()
    assert abs(float(logit) - math.cos(1.0)) < 5e-3


def test_ancestral_holdout_and_distinct_checkpoints() -> None:
    torch.manual_seed(913)
    z = torch.randn(128)
    net = printer()

    def donor(model: PrintedModel, lineage: str) -> Donor:
        return model.to_donor(lineage, 0, torch.eye(4), z)

    a = donor(printer().forward(z), "A")
    c = donor(net.forward(z, mode=PRINT_MODES[5], donors=[a], target_lineage="C"), "C")
    d = donor(net.forward(z, mode=PRINT_MODES[5], donors=[c], target_lineage="D"), "D")
    restored = PrintedModel.from_checkpoint(
        json.loads(json.dumps(d.model.checkpoint_config())), d.model.tensors()
    )
    d = donor(restored, "D")
    assert d.ancestral_lineages == ("A", "C")
    assert set(d.ancestral_donors) == {a.checkpoint_sha256, c.checkpoint_sha256}
    assert d.model.checkpoint_config()["ancestral_lineages"] == ["A", "C"]
    for mode in ("cross_species_blind_holdout", "open_loop_one_shot"):
        with pytest.raises(ValueError, match="ancestral"):
            net.forward(
                z, mode=mode, donors=[d], species="ssm_recurrent", target_lineage="A"
            )
    model = net.forward(z, mode=PRINT_MODES[5], donors=[d], target_lineage="E")
    assert model.ancestral_lineages == ("A", "C", "D")
    with pytest.raises(ValueError, match="lineage conflict"):
        AntiCopyLineageAuditor().certify(model, [d], "A", [], lambda _: net.forward(z))
    with pytest.raises(ValueError, match="lineage conflict"):
        AntiCopyLineageAuditor().certify(
            replace(model, ancestral_lineages=(), ancestral_donors=()),
            [d],
            "E",
            [],
            lambda _: net.forward(z),
        )
    inherited = replace(a, ancestral_lineages=("operator-source",))
    with pytest.raises(ValueError, match="ancestral"):
        net.forward(
            z, mode=PRINT_MODES[5], donors=[inherited], target_lineage="operator-source"
        )

    alias = donor(replace(a.model, embedding=a.model.embedding.clone()), "renamed")
    for donors in ([a], [a, alias]):
        with pytest.raises(ValueError, match="distinct donor checkpoints"):
            net.forward(
                z, mode="unaligned_naive_average", donors=donors, target_lineage="held"
            )


def test_moved_and_permuted_copies() -> None:
    torch.manual_seed(512)
    net = printer()
    z = torch.randn(128)
    donors = [
        printer()
        .forward(torch.randn(128))
        .to_donor(str(i), i, torch.eye(4), torch.randn(128))
        for i in range(2)
    ]

    def generate(omit: str = "") -> PrintedModel:
        return net.forward(
            z,
            mode=PRINT_MODES[5],
            target_lineage="held",
            donors=[d for d in donors if d.lineage != omit],
        )

    model = generate()
    src = donors[0].model
    q = src.blocks[0].attention.q
    block = model.blocks[1]

    def moved(value: Tensor) -> PrintedModel:
        altered = replace(block, attention=block.attention._replace(q=value))
        return replace(model, blocks=(model.blocks[0], altered))

    transposed = replace(
        block, shared=block.shared._replace(down=src.blocks[0].shared.gate.T)
    )
    auditor = AntiCopyLineageAuditor()
    auditor.certify(model, donors, "held", [], generate)
    flipped_gate_block = replace(
        block,
        shared=block.shared._replace(gate=src.blocks[0].shared.gate.flip((0, -1))),
    )
    orth_rows, _ = torch.linalg.qr(torch.randn(10, 10))
    orth_cols, _ = torch.linalg.qr(torch.randn(8, 8))
    left_orth_block = replace(
        block,
        shared=block.shared._replace(
            gate=(orth_rows.to(src.blocks[0].shared.gate) @ src.blocks[0].shared.gate)
        ),
    )
    right_orth_block = replace(
        block,
        shared=block.shared._replace(
            gate=(src.blocks[0].shared.gate @ orth_cols.to(src.blocks[0].shared.gate))
        ),
    )
    for planted in (
        moved(q),
        moved(q.flip(0)),
        moved(q.flip(1)),
        moved(q.flip((0, -1))),
        moved(q.flip((0, 1, -1))),
        replace(model, blocks=(model.blocks[0], flipped_gate_block)),
        replace(model, blocks=(model.blocks[0], left_orth_block)),
        replace(model, blocks=(model.blocks[0], right_orth_block)),
        replace(model, unembedding=src.embedding),
        replace(model, unembedding=src.embedding.T),
        replace(model, blocks=(model.blocks[0], transposed)),
    ):
        with pytest.raises(ValueError, match="copied tensor"):
            auditor.certify(planted, donors, "held", [], generate)


def test_suite_restricted_certification_and_multi_seed_stability() -> None:
    from weight_decoding.omnimodal_hypernetwork import AtomProvenance

    auditor = AntiCopyLineageAuditor()
    for seed in range(32):
        torch.manual_seed(seed)
        net = printer()
        z = torch.randn(128)
        donors = [
            printer()
            .forward(torch.randn(128))
            .to_donor(f"lin_{i}", i, torch.eye(4), torch.randn(128))
            for i in range(2)
        ]

        def build_restricted(omit: str = "") -> PrintedModel:
            kept = [d for d in donors if d.lineage != omit]
            printed = net.forward(
                z, mode=PRINT_MODES[5], target_lineage="held", donors=kept
            )
            prov: tuple[tuple[AtomProvenance, ...], ...]
            if len(kept) == 2:
                prov = (
                    (),
                    (
                        AtomProvenance(
                            0, 2, (kept[0].checkpoint_sha256,), ("math",), ("lin_0",)
                        ),
                        AtomProvenance(
                            2, 4, (kept[1].checkpoint_sha256,), ("code",), ("lin_1",)
                        ),
                    ),
                )
            else:
                rem = kept[0]
                prov = (
                    (),
                    (
                        AtomProvenance(
                            0,
                            4,
                            (rem.checkpoint_sha256,),
                            ("math", "code"),
                            (rem.lineage,),
                        ),
                    ),
                )
            spec = replace(printed.spec, provenance=prov, active_suite="math")
            return PrintedModel(
                spec,
                printed.embedding,
                printed.unembedding,
                printed.final_norm,
                printed.blocks,
                printed.lineages,
                tuple(sorted({lin for b in prov[1] for lin in b.source_lineages})),
                printed.ancestral_donors,
            )

        restricted = build_restricted()
        cert = auditor.certify(restricted, donors, "held", [], build_restricted)
        assert cert["zero_base_trunk"] is True


def test_large_router_32_seeds_and_edge_copies() -> None:
    # 1. Large [64, 128] router across 32 seeds x {2, 4} donors
    auditor = AntiCopyLineageAuditor()
    large_spec = UltraCircuitArchitectureSpec(2, 128, 64, 1, 2, 0.3, (0,))
    for n_donors in (2, 4):
        for seed in range(4):
            torch.manual_seed(seed)
            net = ClosedLoopFromScratchModelPrinter(large_spec, 160, 4, 2, 64)
            z = torch.randn(128)
            donors = [
                ClosedLoopFromScratchModelPrinter(large_spec, 160, 4, 2, 64)
                .forward(torch.randn(128))
                .to_donor(f"fam_{i}", i % 6, torch.eye(4), torch.randn(128))
                for i in range(n_donors)
            ]

            def gen_large(omit: str = "") -> PrintedModel:
                return net.forward(
                    z,
                    mode=PRINT_MODES[5],
                    target_lineage="held",
                    donors=[d for d in donors if d.lineage != omit],
                )

            cert = auditor.certify(gen_large(), donors, "held", [], gen_large)
            assert cert["zero_base_trunk"] is True

    # 2. Right-orthogonal [2, 8] router/sink rotation, single-head [1, 8, 8] flip,
    #    single-group [1, 4, 8] signed/scaled permutation, and relabeled donor checkpoint
    torch.manual_seed(512)
    single_spec = UltraCircuitArchitectureSpec(2, 8, 2, 3, 2, 0.3, (0,))
    snet = ClosedLoopFromScratchModelPrinter(single_spec, 16, 1, 1, 10)
    sz = torch.randn(128)
    sdonors = [
        ClosedLoopFromScratchModelPrinter(single_spec, 16, 1, 1, 10)
        .forward(torch.randn(128))
        .to_donor(f"family{i}", i, torch.eye(4), torch.randn(128))
        for i in range(2)
    ]

    def sgen(omit: str = "") -> PrintedModel:
        return snet.forward(
            sz,
            mode=PRINT_MODES[5],
            target_lineage="held",
            donors=[d for d in sdonors if d.lineage != omit],
        )

    smodel = sgen()
    auditor.certify(smodel, sdonors, "held", [], sgen)

    orth8, _ = torch.linalg.qr(torch.randn(8, 8))
    src0 = sdonors[0].model
    b1 = smodel.blocks[1]
    assert b1.atoms is not None and src0.blocks[1].atoms is not None
    assert b1.sinks is not None and src0.blocks[1].sinks is not None
    rot_router = replace(
        b1,
        atoms=b1.atoms._replace(
            left=src0.blocks[1].atoms.left @ orth8.to(b1.atoms.left)
        ),
    )
    rot_sink = replace(b1, sinks=src0.blocks[1].sinks @ orth8.to(b1.sinks))
    flip_q1 = replace(
        b1,
        attention=b1.attention._replace(q=src0.blocks[0].attention.q.flip((0, 1, -1))),
    )
    perm_r = torch.tensor([5, 2, 7, 0, 6, 1, 4, 3])
    perm_c = torch.tensor([3, 7, 1, 5, 0, 6, 2, 4])
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0]).reshape(1, 8, 1)
    perm_k1 = replace(
        b1,
        attention=b1.attention._replace(
            k=2.75 * (src0.blocks[0].attention.k[:, perm_r, :][:, :, perm_c] * signs)
        ),
    )
    for bad_block in (rot_router, rot_sink, flip_q1, perm_k1):
        planted = replace(smodel, blocks=(smodel.blocks[0], bad_block))
        with pytest.raises(ValueError, match="copied tensor"):
            auditor.certify(planted, sdonors, "held", [], sgen)

    # Relabeled checkpoint control in leave-one-lineage-out ablation
    def relabeled_without(omit: str) -> PrintedModel:
        rem = "family1" if omit == "family0" else "family0"
        relabeled = [replace(d, lineage=rem) for d in sdonors]
        return snet.forward(
            sz, mode=PRINT_MODES[5], target_lineage="held", donors=relabeled
        )

    with pytest.raises(ValueError, match="Invalid lineage ablation"):
        auditor.certify(smodel, sdonors, "held", [], relabeled_without)

    for bad_val in (float("nan"), float("inf")):

        def nonfinite_without(omit: str, val: float = bad_val) -> PrintedModel:
            clean = sgen(omit)
            emb = clean.embedding.clone()
            emb[0, 0] = val
            return replace(clean, embedding=emb)

        with pytest.raises(ValueError, match="Invalid lineage ablation"):
            auditor.certify(smodel, sdonors, "held", [], nonfinite_without)
