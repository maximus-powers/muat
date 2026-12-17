from pathlib import Path

import pytest
import torch

import canonicalize as c
from canonicalize import Shape

torch.set_num_threads(1)


@pytest.mark.parametrize(
    "a",
    [
        Shape(2, 16, 37, 2, 2, 256),
        Shape(3, 24, 52, 6, 2, 319),
        Shape(2, 32, 65, 4, 1, 280),
    ],
)
@pytest.mark.parametrize("det", [1, -1])
@pytest.mark.parametrize("tied", [False, True])
def test_section(a: Shape, det: int, tied: bool) -> None:
    torch.manual_seed(473)

    def rand(*dims: int) -> torch.Tensor:
        return torch.randn(dims, dtype=torch.double)

    w = {k: v.double() for k, v in c.initialize(a, 73, "cpu").items()}
    for k, v in w.items():
        if v.ndim == 1:
            w[k] = rand(a.d).exp().pow(0.25)
    if tied:
        w["head"] = w["embed"]
    probes = torch.randint(32, 127, (160, 13))
    ids = torch.randint(0, a.vocab, (5, 22))
    canon, g = c.canonicalize(w, a, probes)
    restored = c.restore(canon, a, g)
    assert c.distance(w, restored) < 1e-12
    assert (restored["embed"] is restored["head"]) == tied
    u = torch.linalg.qr(rand(a.d, a.d))[0]
    u[:, 0] *= det * torch.det(u).sign()
    assert torch.det(u) * det > 0
    other = c.trunk(c.gains(w, g.gamma, True), u)
    for i in range(a.layers):
        m, h = a.kv, a.h
        b = c.Block(
            rand(a.ff).sign() * rand(a.ff).exp().pow(0.25),
            torch.randperm(a.ff),
            torch.linalg.qr(rand(m, h, h))[0],
            rand(m, h // 2),
            rand(m, h // 2).exp().pow(0.25),
            torch.randperm(m),
            rand(m, a.heads // m).argsort(1),
        )
        c.transform(other, a, i, b)
    other = c.gains(other, {k: rand(a.d).exp().pow(0.25) for k in g.gamma}, False)
    assert c.distance(c.canonicalize(other, a, probes)[0], canon) < 1e-11
    for dtype, tol in [(torch.double, 1e-12), (torch.float, 1e-5)]:

        def cast(weights: c.Weights, dtype: torch.dtype = dtype) -> c.Weights:
            return {k: v.to(dtype) for k, v in weights.items()}

        for candidate in [other, c.canonicalize(cast(w), a, probes)[0]]:
            assert (
                c.logits(cast(w), a, ids) - c.logits(cast(candidate), a, ids)
            ).abs().max() < tol


def test_qr() -> None:
    q, r = c.positive_qr(torch.diag(torch.tensor([-1.0, 2.0, 3.0])))
    assert torch.det(q) < 0 and (r.diag() > 0).all()
    with pytest.raises(ValueError):
        c.positive_qr(torch.zeros(3, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_identity_and_decoder(dtype: torch.dtype) -> None:
    from corpus import panel, response
    from decoder import UniversalAnyToAnyDecoder, edit, polish

    a = Shape(2, 16, 32, 4, 2, 260)
    x = panel(8, 16, "cpu")[0]
    user = {k: v.to(dtype) for k, v in c.initialize(a, 123, "cpu").items()}
    user["head"] = user["embed"]
    net = UniversalAnyToAnyDecoder()
    y = torch.randn(8, 256)
    predicted = net.generate(y, a)
    target = response({k: v.float() for k, v in user.items()}, a, x)
    assert edit(user, a, predicted, net.generate(y, a), x, target) is user
    assert torch.equal(
        c.logits(user, a, x),
        c.logits(edit(user, a, predicted, predicted, x, target), a, x),
    )
    polished = polish(predicted, a, x, target)
    assert c.logits(polished, a, x).shape == (*x.shape, 260)
    tokens = tuple(bytes([i]) for i in range(256)) + (
        b"cafe",
        "cafe\u0301".encode(),
        b"re",
        b"test",
    )
    custom = net.forward(y, a, tokens)
    assert not torch.equal(custom["embed"][-1], predicted["embed"][-1])


def test_panel() -> None:
    from corpus import OPEN, POOL, SCARCE, development, encode, panel, vocab

    pop = development()
    assert list(map(len, pop.values())) == [200, 6, 16, 16]
    assert len({s.seed for group in pop.values() for s in group}) == 238
    assert OPEN not in {s.a for group in pop.values() for s in group}
    assert all(s.a == SCARCE for s in pop["native"] + pop["users"])
    xs = [
        set(map(tuple, panel(role, 128, "cpu")[0].tolist())) for role in (4, 6, 8, 10)
    ]
    assert len(set.union(*xs)) == 512
    for a in POOL + (OPEN, SCARCE):
        text = "At dawn the caf\u00e9 opened."
        assert (
            b"".join(vocab(a.vocab)[i] for i in encode(text, a.vocab)) == text.encode()
        )


def test_match_and_inference() -> None:
    from itertools import permutations

    from inference import assignment, contrast, paired_tail, permutation_tail

    matrix = [[3.0, 1.0, 0.0], [0.1, 0.2, 0.3], [8.0, 1.0, 6.0]]
    order = assignment(matrix)
    assert order == [2, 0, 1]
    assert (
        permutation_tail(3, 2)
        == sum(
            sum(i == j for i, j in enumerate(p)) >= 2 for p in permutations(range(3))
        )
        / 6
    )
    assert paired_tail([0, 1, 2], order) == 0.125
    assert contrast([2.0, 2.0], [3.0, 3.0])["upper"] == -1.0
    assert not contrast([2.0, 2.0], [2.0, 2.0])["pass"]


def test_seal() -> None:
    from score_frozen import authorize, check_input

    check_input("in-" + "A" * 26 + ":123-0")
    with pytest.raises(ValueError):
        check_input("in-" + "A" * 26 + ":")
    with pytest.raises(PermissionError):
        authorize("", "")


def test_synthetic_replay(tmp_path: "Path") -> None:
    import copy
    import shutil
    import subprocess
    import sys

    import score_frozen as scorer
    from inference import summarize

    root = scorer.ROOT
    for src in [
        *scorer.sources(),
        root / "SHA256SUMS",
        *scorer.SCORER.glob("*.py"),
        scorer.SCORER / "SHA256SUMS_STAGE2",
        scorer.SCORER / "scorer_binding.json",
    ]:
        dst = tmp_path / src.relative_to(root)
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
    data = scorer.read(scorer.RESULTS / "validation_paired_vectors.json")
    data["subjects"] += copy.deepcopy(data["subjects"])
    data["pairs"] *= 2
    data["shape"] = [7, 144, 400, 6, 3, 576]
    data["role"] = 20
    for i, row in enumerate(data["subjects"]):
        row.update(user=7000 + i, donor=8000 + i)
        for arm in row["transfer"].values():
            arm["cost"] *= 2
    pin = scorer.digest(scorer.SCORER / "scorer_binding.json")
    record = {
        "claim": scorer.CLAIM,
        "binding": pin,
        "input": "in-" + "0" * 26,
        "authorization": f"Authorize single-use confirmation of {scorer.CLAIM} at {pin}",
    }
    outputs = {
        "heldout_paired_vectors.json": scorer.encode(data),
        "heldout_summary.json": scorer.encode(summarize(data)),
    }
    outputs["heldout_receipt.json"] = scorer.encode(scorer.receipt(record, outputs))
    for name, body in outputs.items():
        (tmp_path / "results" / name).write_text(body)
    cmd = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    assert not (tmp_path / ".git").exists()
    out = subprocess.check_output(cmd, cwd=tmp_path, text=True)
    print(out.strip())
    assert out.strip() == "Held-out replay verified."
    (tmp_path / "results/heldout_summary.json").write_text("{}")
    assert (
        subprocess.run(cmd, check=False, cwd=tmp_path, capture_output=True).returncode
        != 0
    )


def test_fit_only_transfer() -> None:
    from corpus import development, panel
    from decoder import UniversalAnyToAnyDecoder
    from transfer import ResidualDecoder, loss_terms, sample

    subjects = development()["pool"]
    a, b = subjects[0], subjects[41]
    base = sample(a, c.initialize(a.a, 0, "cpu"), True)
    donor = sample(b, c.initialize(b.a, 1, "cpu"), True)
    assert a.a != b.a and a.domain != b.domain
    net = ResidualDecoder(UniversalAnyToAnyDecoder())
    assert c.distance(net.generate(base.y, a.a), net.generate(None, a.a)) == 0
    terms = loss_terms(net, base, donor, panel(6, 16, "cpu")[0], torch.arange(4), True)
    grad = torch.autograd.grad(
        terms[2], net.output_projection.weight, retain_graph=True
    )[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    torch.autograd.backward(sum(terms, torch.zeros(())))
    assert net.bank.grad is not None and net.bank.grad.norm() > 0


def test_rounded_section() -> None:
    from corpus import gauge_probes

    a = Shape(2, 32, 65, 4, 2, 256)
    w = c.initialize(a, 103, "cpu", True)
    probe = gauge_probes("cpu")
    chart, g = c.canonicalize(w, a, probe)
    assert g.frame.dtype == torch.double and g.tied
    assert all(
        b.value.dtype == torch.double and b.angle.dtype == torch.double
        for b in g.blocks
    )
    native = c.restore(chart, a, g)
    assert native["head"] is native["embed"]
    assert c.distance(native, w) < 1e-5
    assert all(t.dtype == torch.float32 for t in chart.values())


def test_split_receipts() -> None:
    from corpus import OPEN, development
    from score_frozen import RESULTS, read

    pop = development()
    permitted = {s.seed: s for s in pop["pool"] + pop["native"]}
    for name in ("cross", "unmatched", "scarce"):
        runs = read(RESULTS / (name + ".json"))
        assert len(runs["pairs"]) == 1648
        for i, j in runs["pairs"]:
            a, b = permitted[i], permitted[j]
            assert a.a != OPEN and b.a != OPEN
            assert a.domain != b.domain
            if name == "scarce":
                assert a in pop["native"] and b in pop["native"]
            else:
                assert a.a != b.a
