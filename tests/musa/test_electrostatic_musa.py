"""Independent device oracle for the production Coulomb energy path.

No native/upstream test exercises ``schnetpack.atomistic.EnergyCoulomb``
anywhere in the tracked repository.  Runs the real public modules on a leased
MUSA device against the untouched CPU reference with identical seeds and
original float64 precision.
"""

import pytest
import torch

import schnetpack.properties as properties
from schnetpack.atomistic.electrostatic import (
    CoulombPotential,
    DampedCoulombPotential,
    EnergyCoulomb,
)
from schnetpack.nn.cutoff import CosineCutoff


def _require_musa():
    import torch_musa  # noqa: F401  registers PrivateUse1

    if not torch.musa.is_available() or torch.musa.device_count() < 1:
        pytest.skip("MUSA device required")
    return torch.device("musa:0")


def _run(kind, cutoff, dtype, device, seed):
    potential = (
        CoulombPotential()
        if kind == "plain"
        else DampedCoulombPotential(CosineCutoff(6.0))
    )
    model = EnergyCoulomb("eV", "Angstrom", potential, "coul", cutoff=cutoff)
    model = model.to(dtype).to(device)
    n_atoms, n_pairs = 6, 10
    g = torch.Generator(device="cpu").manual_seed(seed)
    q0 = torch.rand((n_atoms, 1), generator=g, dtype=torch.float64)
    idx_i = torch.randint(0, n_atoms, (n_pairs,), generator=g).to(device)
    idx_j = torch.randint(0, n_atoms, (n_pairs,), generator=g).to(device)
    rij0 = torch.rand((n_pairs, 3), generator=g, dtype=torch.float64) * 4.0 + 0.6
    q = q0.to(dtype).to(device).requires_grad_(True)
    rij = rij0.to(dtype).to(device).requires_grad_(True)
    idx_m = torch.zeros(n_atoms, dtype=torch.int64).to(device)
    inputs = {
        properties.partial_charges: q,
        properties.Rij_lr: rij,
        properties.idx_i_lr: idx_i,
        properties.idx_j_lr: idx_j,
        properties.idx_m: idx_m,
    }
    out = model(inputs)["coul"]
    out.sum().backward()
    return out.detach().float().cpu(), rij.grad.detach().float().cpu(), out.device.type


@pytest.mark.parametrize("kind", ["plain", "damped"])
@pytest.mark.parametrize("cutoff", [None, 5.0])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_coulomb_musa_matches_cpu(kind, cutoff, dtype):
    device = _require_musa()
    tol = 1e-9 if dtype == torch.float64 else 1e-3
    cpu_v, cpu_g, _ = _run(kind, cutoff, dtype, "cpu", 99)
    musa_v, musa_g, dev_type = _run(kind, cutoff, dtype, device, 99)
    assert dev_type == "musa"
    assert (cpu_v - musa_v).abs().max().item() <= tol
    assert (cpu_g - musa_g).abs().max().item() <= tol
