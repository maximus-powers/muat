"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge
from torch import Tensor

DONORS = ("large", "compact", "small")


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    large, compact, verifier = [t[: len(fit)] for t in teachers]
    change = large - compact
    agrees = change.sign() == (verifier - compact).sign()
    report["agreement"] = float(agrees.double().mean())
    return ridge(x[: len(fit)], 0.5 * change * agrees)


MULTILAYER = False
