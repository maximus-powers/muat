"""Activation moments and on-demand projectors for the upstream solve."""

import time

import torch

STATIC = "AlphaEdit"
STATIC_ANCHOR = "AlphaEdit-StaticAnchor"
INTER = "AlphaEdit-InterBatchCov"
CASCADE = "AlphaEdit-CascadeCov"
SPECTRAL = "AlphaEdit-SpectralCascade"
RANDOM = "AlphaEdit-RandomNullControl"


@torch.no_grad()
def moments(model, names, batches):
    from rome.tok_dataset import flatten_masked_batch
    from util.nethook import TraceDict
    from util.runningstats import SecondMoment

    stats = {name: SecondMoment() for name in names}
    device = next(model.parameters()).device
    for batch in batches:
        batch = {k: v.to(device) for k, v in batch.items()}
        with TraceDict(
            model, names, retain_input=True, retain_output=False, stop=True
        ) as traces:
            model(**batch, use_cache=False)
        for name, stat in stats.items():
            x = traces[name].input
            x = flatten_masked_batch(x, batch["attention_mask"])
            stat.add(x.float())
    return [stat.moment().cpu() for stat in stats.values()]


def refresh(model, names, bank):
    return moments(model, names, (
        {"input_ids": x, "attention_mask": torch.ones_like(x)}
        for x in bank.split(16)
    ))


def project(cov, threshold, setting=None, timer=None):
    if timer is not None:
        start = clock(cov.device)
    u, s, _ = torch.linalg.svd(cov, full_matrices=False)
    if timer is not None:
        timer.svd_sec += clock(cov.device) - start
    if setting and setting.gamma is not None:
        scale = (1 + (s / setting.gamma).pow(setting.power)).reciprocal()
        return (u * scale) @ u.T, scale.sum().item()
    basis = u[:, s < threshold]
    return basis @ basis.T, basis.shape[1]


def random_project(size, rank, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(size, rank, generator=generator, device=device)
    q = torch.linalg.qr(x, mode="reduced").Q
    return q @ q.T


def leakage(p, cov):
    return ((p * cov.T).sum() / cov.trace()).item()


def diagnostics(weights, original, clean, live, static, used, threshold,
                clean_anchor_moments):
    result = []
    for i, cov in enumerate(live):
        w = weights[i].detach().cpu()
        base = original[i]
        eigenvalues = torch.linalg.eigvalsh(cov.to(weights[i].device))
        low = eigenvalues[eigenvalues.abs() < threshold]
        paired = clean_anchor_moments[i]
        result.append({
            "updated_leakage": (low.sum() / eigenvalues.sum()).item(),
            "paired_cov_drift": ((cov - paired).norm() / paired.norm()).item(),
            "cross_bank_cov_drift": (
                (cov - clean[i]).norm() / clean[i].norm()
            ).item(),
            "weight_drift": ((w - base).norm() / base.norm()).item(),
            "stale_leakage": leakage(static[i], cov),
            "used_leakage": leakage(used[i], cov) if used else None,
        })
    return result


class Projectors:
    """Upstream reads P twice per layer, immediately before the weight write."""

    def __init__(self, arm, names, clean, static, threshold, setting, measure,
                 batch, device, matched=None):
        self.arm = arm
        self.names = names
        self.clean = clean
        self.static = static
        self.threshold = threshold
        self.setting = setting
        self.measure = measure
        self.batch = batch
        self.device = device
        self.matched = matched
        self.cov_refresh_sec = 0.0
        self.svd_sec = 0.0
        self.used = []
        self.ranks = []
        self.snapshot = measure(names) if arm == INTER and batch > 1 else None

    def __getitem__(self, index):
        i = index[0]
        if i > len(self.used):
            raise ValueError("Unexpected projection order")
        if i == len(self.used):
            p, rank = self.build(i)
            self.used.append(p.cpu())
            self.ranks.append(rank)
        return self.used[i]

    def build(self, i):
        if self.arm in (STATIC, STATIC_ANCHOR) or (
            self.arm == INTER and self.batch == 1
        ):
            p = self.static[i]
            return p, round(p.trace().item())
        if self.arm == RANDOM:
            rank = self.matched[i]
            p = random_project(
                len(self.clean[i]), rank, 1000 * self.batch + i, self.device
            )
            return p, rank
        if self.snapshot is None:
            start = clock(self.device)
            live = self.measure([self.names[i]])[0]
            self.cov_refresh_sec += clock(self.device) - start
        else:
            live = self.snapshot[i]
        beta = self.setting.beta
        cov = live.lerp(self.clean[i], beta)
        return project(cov.to(self.device), self.threshold, self.setting, self)


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()
