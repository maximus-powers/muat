from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def deterministic_cpu() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield
    torch.set_num_threads(threads)
