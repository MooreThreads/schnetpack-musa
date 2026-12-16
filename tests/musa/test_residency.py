"""Supplemental residency checks. Original tests remain the acceptance gate."""

import torch
import torch_musa
import numpy as np
import pytest

import schnetpack as spk
from schnetpack.nn.scatter import scatter_add, _NATIVE_MUSA
from schnetpack.data.loader import _atoms_collate_fn


def test_native_scatter_resides_on_musa():
    assert torch.musa.is_available()
    assert _NATIVE_MUSA.available()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="musa", dtype=torch.float32, requires_grad=True)
    idx = torch.tensor([0, 1, 0, 2], device="musa")
    y = scatter_add(x, idx, dim_size=3)
    torch.musa.synchronize()
    assert y.device.type == "musa"
    assert tuple(y.shape) == (3,)
    expected = torch.tensor([4.0, 2.0, 4.0], device="musa")
    assert torch.allclose(y, expected)
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.device.type == "musa"


def test_native_scatter_uses_current_non_default_stream():
    stream = torch.musa.Stream()
    with torch.musa.stream(stream):
        values = torch.arange(8, dtype=torch.float32, device="musa").reshape(4, 2)
        indices = torch.tensor([1, 0, 1, 2], dtype=torch.int64, device="musa")
        reduced = scatter_add(values, indices, dim_size=3)
        consumed = reduced * 2.0
    stream.synchronize()
    expected = torch.tensor([[2.0, 3.0], [4.0, 6.0], [6.0, 7.0]], device="musa")
    assert reduced.device.type == "musa"
    assert torch.equal(reduced, expected)
    assert torch.equal(consumed, 2.0 * expected)


def test_native_scatter_supports_empty_and_nonzero_dim_inputs():
    empty_values = torch.empty((0, 2), dtype=torch.float64, device="musa")
    empty_indices = torch.empty((0,), dtype=torch.int64, device="musa")
    empty_result = scatter_add(empty_values, empty_indices, dim_size=3, dim=0)
    assert empty_result.device.type == "musa"
    assert empty_result.dtype == torch.float64
    assert tuple(empty_result.shape) == (3, 2)
    assert torch.equal(empty_result, torch.zeros((3, 2), dtype=torch.float64, device="musa"))

    values = torch.arange(6, dtype=torch.float64, device="musa").reshape(2, 3)
    indices = torch.tensor([2, 0, 2], dtype=torch.int64, device="musa")
    result = scatter_add(values, indices, dim_size=4, dim=1)
    expected = torch.tensor(
        [[1.0, 0.0, 2.0, 0.0], [4.0, 0.0, 8.0, 0.0]],
        dtype=torch.float64,
        device="musa",
    )
    assert torch.equal(result, expected)


@pytest.mark.parametrize(
    "values, indices, dim_size, dim, error",
    [
        (torch.ones((2, 2), device="musa"), torch.zeros((2, 1), dtype=torch.int64, device="musa"), 2, 0, ValueError),
        (torch.ones((2,), device="musa"), torch.tensor([0], dtype=torch.int64, device="musa"), 2, 0, ValueError),
        (torch.ones((2,), device="musa"), torch.tensor([-1, 0], dtype=torch.int64, device="musa"), 2, 0, IndexError),
        (torch.ones((2,), device="musa"), torch.tensor([0, 2], dtype=torch.int64, device="musa"), 2, 0, IndexError),
        (torch.ones((2, 2), device="musa"), torch.tensor([0, 1], dtype=torch.int64, device="musa"), 2, 2, IndexError),
    ],
)
def test_native_scatter_rejects_invalid_contract(values, indices, dim_size, dim, error):
    with pytest.raises(error):
        scatter_add(values, indices, dim_size=dim_size, dim=dim)


def test_strain_offsets_stay_on_musa(environment_periodic):
    cutoff, props, neighbors = environment_periodic
    props.update(neighbors)
    batch = _atoms_collate_fn([props, props])
    for key, value in batch.items():
        if torch.is_tensor(value):
            assert value.device.type == "musa", key
    strained = spk.atomistic.Strain()(batch)
    torch.musa.synchronize()
    assert strained[spk.properties.offsets].device.type == "musa"
    assert strained[spk.properties.strain].device.type == "musa"
    assert strained[spk.properties.strain].requires_grad


def _schnet_inputs():
    """Same construction the upstream tests/nn/test_schnet.py fixture uses."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    import schnetpack.properties as structure

    atoms = Atoms(
        numbers=[6, 1, 1, 8],
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    idx_i, idx_j, _, rij = neighbor_list("ijSD", atoms, 5.0, self_interaction=False)
    return {
        structure.Z: torch.tensor(atoms.numbers),
        structure.position: torch.tensor(atoms.positions, dtype=torch.float32),
        structure.cell: torch.tensor(np.zeros((3, 3), dtype=np.float32)),
        structure.idx_m: torch.tensor([0]),
        structure.idx_i: torch.tensor(idx_i),
        structure.idx_j: torch.tensor(idx_j),
        structure.Rij: torch.tensor(rij.astype(np.float32)),
    }


def test_schnet_production_module_resides_on_musa():
    from schnetpack.representation.schnet import SchNet

    schnet = SchNet(
        n_atom_basis=16,
        n_interactions=2,
        radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=5.0),
        cutoff_fn=spk.nn.CosineCutoff(5.0),
    ).to("musa")
    inputs = {
        key: value.to("musa") if torch.is_tensor(value) else value
        for key, value in _schnet_inputs().items()
    }
    for name, parameter in schnet.named_parameters():
        assert parameter.device.type == "musa", name
    for name, buffer in schnet.named_buffers():
        assert buffer.device.type == "musa", name
    output = schnet(inputs)
    torch.musa.synchronize()
    energy = next(
        v for v in output.values() if torch.is_tensor(v) and v.requires_grad
    )
    assert energy.device.type == "musa"
    energy.sum().backward()
    grads = [p.grad for p in schnet.parameters() if p.grad is not None]
    assert grads, "no gradients produced on MUSA"
    assert all(g.device.type == "musa" for g in grads)


def test_trainable_shifted_softplus_resides_on_musa():
    module = spk.nn.ShiftedSoftplus(initial_alpha=2.0, initial_beta=0.5, trainable=True)
    module = module.to("musa")
    assert [p.device.type for p in module.parameters()] == ["musa", "musa"]
    x = torch.linspace(-2.0, 2.0, 8, device="musa", dtype=torch.float32)
    y = module(x)
    torch.musa.synchronize()
    assert y.device.type == "musa"
    expected = (
        module.alpha.detach()
        * (
            torch.log(1.0 + torch.exp(module.beta.detach() * x))
            - np.log(2)
        )
        / module.beta.detach()
    )
    assert torch.allclose(y, expected, atol=1e-6, rtol=1e-5)
    y.sum().backward()
    assert module.alpha.grad is not None and module.alpha.grad.device.type == "musa"
    assert module.beta.grad is not None and module.beta.grad.device.type == "musa"
