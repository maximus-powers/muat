"""Exercise local reservations and exports using a fake registry."""

from importlib import import_module
from pathlib import Path

import pytest
import score_frozen as frozen
from stage2_cli import configure


@pytest.mark.parametrize(
    "obstacle", ("claim", "lock", "output", "commitment", "export")
)
def test_preflight_refuses_existing_state(
    sealed_study: Path, monkeypatch: pytest.MonkeyPatch, obstacle: str
) -> None:
    configure()
    runtime = import_module("runtime")
    assert runtime.STATE.name == "upstream_v2"
    assert frozen.KEY == frozen.ROOT.name + ":upstream_v2:stage2"
    state = sealed_study / "state"
    state.mkdir()
    claims: set[str] = {frozen.ROOT.name + ":upstream_v1:stage2"}

    class Registry:
        def contains(self, key: str) -> bool:
            return key in claims

    monkeypatch.setattr(runtime, "ROOT", sealed_study)
    monkeypatch.setattr(runtime, "ledger", Registry)
    monkeypatch.setattr(runtime, "LOCK", state / "lock.json")
    monkeypatch.setattr(runtime, "OUT", state / "outputs")
    assert runtime.preflight() == {"claims": 0, "locks": 0, "outputs": 0}
    if obstacle == "claim":
        claims.add(frozen.KEY)
    elif obstacle == "commitment":
        claims.add(frozen.KEY + ":commitment")
    elif obstacle == "lock":
        runtime.LOCK.touch()
    elif obstacle == "output":
        runtime.OUT.mkdir()
    else:
        (sealed_study / "results/heldout_receipt.json").touch()
    with pytest.raises(ValueError, match="Already reserved"):
        runtime.preflight()
