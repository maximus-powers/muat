"""RPG token codec and paired diffusion losses. Only the objective differs."""

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import CFG, Record
from .teachers import Bank, receiver


# The upstream package eagerly imports every architecture. Keep the optional
# Mamba dependency out of the LSTM path and fail if it is ever instantiated.
def unavailable(*args: object, **kwargs: object) -> None:
    raise ImportError("This study uses only the upstream LSTM path")


def native_model() -> ModuleType:
    name = __package__ + ".vendor_rpg.model"
    if importlib.util.find_spec("mamba_ssm") is not None:
        return importlib.import_module(name)
    optional = ModuleType("mamba_ssm")
    vars(optional)["Mamba2"] = unavailable
    sys.modules["mamba_ssm"] = optional
    try:
        return importlib.import_module(name)
    finally:
        del sys.modules["mamba_ssm"]


native = native_model()
dataset = importlib.import_module(__package__ + ".vendor_rpg.dataset.dataset")
NOISE = "rpg_diffusion_noise_mse"
BEHAVIOR = "rpg_diffusion_behavioral_kl"
WIDTH = int(CFG["token"])
SHAPES = {k: v.shape for k, v in receiver().state_dict().items()}
LENGTHS = [(s.numel() + WIDTH - 1) // WIDTH for s in SHAPES.values()]
COUNT = sum(LENGTHS)


def kl(y: Tensor, target: Tensor) -> Tensor:
    return (
        F.kl_div(y.log_softmax(-1), target.softmax(-1), reduction="none").sum(-1).mean()
    )


class Codec:
    def __init__(self, bank: Bank) -> None:
        self.stats = {
            k: (w.flatten(1).mean(1).mean(), w.flatten(1).std(1).mean())
            for k, w in bank.items()
        }
        if any(not s.isfinite() or s <= 0 for _, s in self.stats.values()):
            raise ValueError("Invalid training scale")

    def encode(self, bank: Bank) -> Tensor:
        chunks = []
        for k, (mean, std) in self.stats.items():
            v = (bank[k].flatten(1) - mean) / std
            chunks.append(
                F.pad(v, (0, -v.size(1) % WIDTH), value=torch.nan).view(
                    len(v), -1, WIDTH
                )
            )
        return torch.cat(chunks, 1)

    def decode(self, x: Tensor) -> Bank:
        bank = {}
        for (k, shape), chunk in zip(
            SHAPES.items(), torch.split(x, LENGTHS, 1), strict=True
        ):
            mean, std = self.stats[k]
            w = chunk.flatten(1)[:, : shape.numel()].reshape(len(x), *shape)
            bank[k] = w * std + mean
        return bank


def create(device: torch.device, conditional: bool = True, ddpm: bool = False) -> Any:
    torch.manual_seed(CFG["generator"])
    hidden = CFG["hidden"]
    pe = dataset.positional_embedding_2d(4, max(LENGTHS), hidden)
    pos = torch.cat([pe[i, :n] for i, n in enumerate(LENGTHS)])
    config = {
        "d_condition": 640 if conditional else 1,
        "d_model": hidden,
        "condition_dim": hidden,
        "num_permutation": 1,
        "num_layers": 1,
        "dropout": 0.0,
        "layer_channels": [1, 8, 8, 8, 1],
        "model_dim": WIDTH,
        "kernel_size": 3,
        "beta": CFG["beta"],
        "T": CFG["T"],
        "sample_mode": native.DDPMSampler if ddpm else native.DDIMSampler,
        "forward_once": False,
        "diffusion_batch": None,
    }
    # Isolate upstream class-level configuration between independent arms.
    cls = type("ConfiguredLstm", (native.LstmDiffusion,), {"config": config})
    model = cls(COUNT, pos).to(device)
    model.criteria.config = config
    model.model.config = config
    return model


def context(
    net: Any, z: Tensor | None, size: int, permutation_state: bool | None
) -> Tensor:
    if permutation_state is not None and permutation_state is not False:
        raise ValueError("Permutation conditioning disabled")
    condition = torch.zeros(1, 1, 1, device=net.device) if z is None else z[:, None, :]
    h: Tensor = net.model([size, COUNT, CFG["hidden"]], net.to_condition(condition))
    return h


def objective(
    net: Any,
    codec: Codec,
    tokens: Tensor,
    z: Tensor | None,
    arm: str,
    module: nn.Module,
    x: Tensor,
    target: Tensor,
) -> Tensor:
    h = context(net, z, len(tokens), permutation_state=None)
    trainer = net.criteria.diffusion_trainer
    clean = tokens.flatten(0, 1)
    mask = clean.isnan()
    t = torch.randint(trainer.T, (len(clean),), device=clean.device)
    eps = torch.randn_like(clean)
    signal = trainer.signal_rate[t, None]
    noise = trainer.noise_rate[t, None]
    xt = signal * clean.nan_to_num() + noise * eps
    pred = trainer.model(xt, t, h.flatten(0, 1))
    if arm == NOISE:
        return F.mse_loss(pred[~mask], eps[~mask])
    if arm != BEHAVIOR:
        raise ValueError("Unknown diffusion loss")
    weights = codec.decode(((xt - noise * pred) / signal).view_as(tokens))

    def apply(w: Bank) -> Tensor:
        out: Tensor = torch.func.functional_call(module, w, (x,), strict=True)
        return out

    return kl(torch.vmap(apply)(weights), target)


@torch.no_grad()
def sample(net: Any, z: Tensor | None, seed: int, ddpm: bool = False) -> Tensor:
    torch.manual_seed(seed)
    size = 1 if z is None else len(z)
    h = context(net, z, size, permutation_state=False)
    initial = torch.randn(size, COUNT, WIDTH, device=net.device)
    kwargs = {} if ddpm else {"steps": CFG["ddim_steps"], "eta": CFG["eta"]}
    out: Tensor = net.criteria.diffusion_sampler(
        initial.flatten(0, 1), h.flatten(0, 1), **kwargs
    )
    return out.view_as(initial)


def smoke(bank: Bank, z: Tensor, directory: Path) -> Record:
    codec = Codec(bank)
    tokens = codec.encode(bank)
    reference = dataset.BaseDataset.__new__(dataset.BaseDataset)
    reference.dim_per_token = WIDTH
    reference.checkpoint_list = []
    directory.mkdir(exist_ok=True)
    for i in range(len(tokens)):
        path = directory / f"subject_{i:03}.pt"
        torch.save({k: v[i].cpu().clone() for k, v in bank.items()}, path)
        reference.checkpoint_list.append(path)
    reference.get_structure()
    error = 0.0
    for i in range(len(tokens)):
        row = {k: v[i].cpu() for k, v in bank.items()}
        expected = reference.preprocess(row)
        actual = tokens[i].cpu()
        torch.testing.assert_close(
            expected, actual, equal_nan=True, atol=1e-5, rtol=1e-5
        )
        error = max(error, float((expected - actual).nan_to_num().abs().max()))
        for v in row.values():
            padded = dataset.layer_to_token(v, WIDTH, **reference.config)
            restored, rest = dataset.token_to_layer(padded, v.shape, **reference.config)
            if rest.numel() or not torch.equal(restored, v):
                raise ValueError("Token parity")
    for k, v in codec.decode(tokens).items():
        torch.testing.assert_close(v, bank[k])
    results: Record = {
        "checkpoint_count": len(tokens),
        "normalization_max_error": error,
        "exact_padded_roundtrip": True,
        "padding_per_example": int(tokens[0].isnan().sum()),
    }
    for name, cond in (("conditional", z[:1]), ("unconditional", None)):
        values = {}
        for ddpm in (True, False):
            net = create(tokens.device, cond is not None, ddpm)
            net.eval()
            seed = CFG["draws"][0]
            with torch.no_grad():
                torch.manual_seed(seed)
                loss = net(
                    output_shape=[1, COUNT, CFG["hidden"]],
                    x_0=tokens[:1],
                    condition=cond,
                    permutation_state=None,
                )
                torch.manual_seed(seed)
                adapted = objective(
                    net, codec, tokens[:1], cond, NOISE, nn.Identity(), z, z
                )
                torch.testing.assert_close(loss, adapted)
                values["native_noise_mse"] = float(loss)
                values["loss_abs_error"] = float((loss - adapted).abs())
                torch.manual_seed(seed)
                if ddpm:
                    expected = net(condition=cond, permutation_state=False, sample=True)
                else:
                    c = net.to_condition(
                        cond[:, None, :] if cond is not None else z.new_zeros(1, 1, 1)
                    )
                    h = net.model([1, COUNT, CFG["hidden"]], c)
                    expected = net.criteria.sample(
                        torch.randn_like(tokens[:1]),
                        h,
                        steps=CFG["ddim_steps"],
                        eta=CFG["eta"],
                    )
                actual = sample(net, cond, seed, ddpm)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                values["ddpm_max_error" if ddpm else "ddim_max_error"] = float(
                    (actual - expected).abs().max()
                )
        results[name] = values
    return results
