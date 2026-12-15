"""`set_deterministic`: sums over repeated indices come out bit-identical between calls on the GPU."""
import pytest
import torch

from rodeo.solvers.common import set_deterministic

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_repeated_index_sums_are_identical():
    g = torch.Generator().manual_seed(0)
    index = torch.randint(0, 16, (200_000,), generator=g).cuda()
    value = torch.randn(200_000, 3, generator=g, dtype=torch.float64).cuda()

    def total():
        return torch.zeros(16, 3, dtype=torch.float64, device="cuda").index_add_(0, index, value)

    set_deterministic(True)
    try:
        assert torch.are_deterministic_algorithms_enabled()
        first = total()
        assert all(torch.equal(first, total()) for _ in range(20))
    finally:
        set_deterministic(False)
    assert not torch.are_deterministic_algorithms_enabled()
