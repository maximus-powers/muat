import pytest
import torch
from weight_decoding.guarded_decoder import GuardedWireDecoder
from weight_decoding.wire_equivariant_decoder import (
    S0,
    S1,
    S2,
    SWEEP,
    BlockGenerator,
    Panel,
    Student,
    WireDecoder,
)


@pytest.mark.parametrize("schedule", [S0, S1, S2, SWEEP])
def test_identity_region_and_canonical_transport(schedule: str) -> None:
    torch.manual_seed(19)

    def draw(n: int, d: int) -> torch.Tensor:
        return torch.randn(n, d, dtype=torch.float64) * 0.2

    base = Student(
        "as", torch.eye(4, dtype=torch.float64), (draw(4, 4), draw(4, 4)), draw(4, 3)
    )
    panel = Panel(draw(8, 4), draw(4, 4), draw(6, 4), draw(4, 4), draw(6, 3))
    net = BlockGenerator(4, 3, "wire").double()
    decoder = GuardedWireDecoder(net, panel, schedule, eps_zero=0.125)
    delta = torch.zeros_like(base(panel.fit))
    for magnitude in (0, 0.01, 0.125):
        delta[0, 0] = magnitude
        assert decoder.edit(base, delta) is base
        assert decoder.expansions == 0
    with pytest.raises(ValueError):
        decoder.edit(base, delta * float("nan"))
    with pytest.raises(ValueError):
        decoder.edit(base, delta[:1])
    with pytest.raises(ValueError):
        GuardedWireDecoder(net, panel, eps_zero=-1)
    delta[0, 0] = 0.25
    rotation = torch.linalg.qr(draw(4, 4)).Q
    with torch.no_grad():
        result = decoder.edit(base, delta)
        if schedule == SWEEP:
            assert decoder.expansions == 40
        reference = WireDecoder(net, panel, schedule).edit(base, delta)
        twin = decoder.edit(base.rotate(rotation), delta)
        for actual, expected in zip(
            result.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected)
        for a, b in zip(
            result.rotate(rotation).parameters(), twin.parameters(), strict=True
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
