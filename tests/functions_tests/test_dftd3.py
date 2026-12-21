import torch

from torch_dftd.functions.dftd3 import _getc6


def test_getc6_keeps_last_edge_above_float32_precision():
    n_edges = 2**24 + 1
    z = torch.empty(n_edges, dtype=torch.long, device="meta")
    cn = torch.empty(n_edges, device="meta")
    c6ab = torch.empty((95, 95, 5, 5, 3), device="meta")

    c6 = _getc6(z, z, cn, cn, c6ab, n_chunks=2)

    assert c6.shape == (n_edges,)
