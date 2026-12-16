"""Peak CUDA allocation for a fixed attention block size."""

import torch
from weight_decoding.inducing_attention import OnlineInducingCrossAttention

from integrity import write
from protocol import ROOT


@torch.no_grad()
def run() -> None:
    torch.manual_seed(452)
    layer = OnlineInducingCrossAttention(64, 64).cuda()
    k = torch.randn(1024, 64, device="cuda")
    v = torch.randn_like(k)
    layer([(k, v)])
    result = {}
    for n in (16384, 131072, 1048576):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = layer((k, v) for _ in range(n // len(k)))
        torch.cuda.synchronize()
        result[str(n)] = torch.cuda.max_memory_allocated() - base
        del out
    print(result)
    write(ROOT / "results/attention_bytes.json", result)


if __name__ == "__main__":
    run()
