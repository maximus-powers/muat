"""Load the exact fitted states and collect paired observations on CPU."""

from hashlib import sha256
from io import BytesIO
import platform
from pathlib import Path
import torch
from torch.nn import functional as F
import weight_decoding  # type: ignore[import-untyped]
from analysis import Record, NAMES, encode, read
from develop import ROOT, STATE, fingerprint
from networks import Model, count, grow, verify_head
from tasks import Panel, development


def runtime() -> Record:
    package = ROOT.parents[1] / "weight-decoding" / "src" / "weight_decoding"
    if Path(weight_decoding.__file__).resolve().parent != package:
        raise ValueError("Expected editable package")
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        device="cpu",
        threads=4,
        package=weight_decoding.__version__,
        source_sha256=sha256(
            encode(
                {
                    p.name: sha256(p.read_bytes()).hexdigest()
                    for p in sorted(package.glob("*.py"))
                }
            )
        ).hexdigest(),
    )


@torch.no_grad()
def load_models() -> dict[str, Model]:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    training = read(ROOT / "results" / "training.json")
    fit, probes, val = development()
    for name, p in zip(("fit", "probe", "validation"), (fit, probes, val), strict=True):
        if fingerprint(p) != training["panels"][name]["sha256"]:
            raise ValueError("Development panel changed")
    models: dict[str, Model] = {}
    for name in NAMES:
        raw = (STATE / f"{name}.pt").read_bytes()
        record = training["states"][name]
        if sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("State hash mismatch")
        model = Model() if name == "fixed" else grow(models["fixed"], name, probes)
        model.load_state_dict(
            torch.load(BytesIO(raw), map_location="cpu", weights_only=True), strict=True
        )
        if count(model) != record["floats"]:
            raise ValueError("Storage mismatch")
        verify_head(model, probes)
        models[name] = model.eval()
    return models


@torch.no_grad()
def collect(models: dict[str, Model], panel: Panel) -> Record:
    data: Record = {"groups": panel.groups, "arms": {}}
    teacher = F.one_hot(panel.y, 32).double() * (1 - 1 / 32) + 1 / 1024
    for name, model in models.items():
        logits, active = model(panel.x)
        logp = logits.double().log_softmax(-1)
        kl = (teacher * (teacher.log() - logp)).sum(1)
        nll = -logp.gather(1, panel.y[:, None]).flatten()
        correct = logits.argmax(1) == panel.y
        data["arms"][name] = [
            list(row)
            for row in zip(
                correct.int().tolist(),
                kl.tolist(),
                nll.tolist(),
                active.int().tolist(),
                strict=True,
            )
        ]
    return data
