"""Independent device oracle for the production PaiNN representation.

No native/upstream test exercises PaiNN (or ``schnetpack.nn.Dense`` in a
float64 MUSA context) anywhere in the tracked repository.  This runs the real
public ``PaiNN`` module on a leased MUSA device against the untouched CPU
reference with identical seeds and original float64 precision, without the
global ``enable_double_transcendentals`` shim.
"""

import pytest
import torch

import schnetpack.properties as properties
from schnetpack.nn.cutoff import CosineCutoff
from schnetpack.nn.radial import GaussianRBF
from schnetpack.representation.painn import PaiNN


def _require_musa():
    import torch_musa  # noqa: F401  registers PrivateUse1

    if not torch.musa.is_available() or torch.musa.device_count() < 1:
        pytest.skip("MUSA device required")
    return torch.device("musa:0")


def _inputs(dtype, device, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_atoms, n_pairs = 6, 14
    z = torch.randint(1, 10, (n_atoms,), generator=g).to(device)
    idx_i = torch.randint(0, n_atoms, (n_pairs,), generator=g).to(device)
    idx_j = torch.randint(0, n_atoms, (n_pairs,), generator=g).to(device)
    rij = (torch.rand((n_pairs, 3), generator=g, dtype=torch.float64) * 4.0 + 0.5).to(
        dtype
    ).to(device).requires_grad_(True)
    return {properties.Z: z, properties.Rij: rij,
            properties.idx_i: idx_i, properties.idx_j: idx_j}


def _run(dtype, device, seed):
    torch.manual_seed(0)
    model = PaiNN(
        n_atom_basis=16,
        n_interactions=3,
        radial_basis=GaussianRBF(20, 5.0),
        cutoff_fn=CosineCutoff(5.0),
    ).to(dtype).to(device)
    inputs = _inputs(dtype, device, seed)
    out = model(inputs)
    out["scalar_representation"].sum().backward()
    return (
        out["scalar_representation"].detach().float().cpu(),
        out["vector_representation"].detach().float().cpu(),
        inputs[properties.Rij].grad.detach().float().cpu(),
        out["scalar_representation"].device.type,
    )


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_painn_musa_matches_cpu(dtype):
    device = _require_musa()
    seed = 4321
    tol = 1e-9 if dtype == torch.float64 else 1e-4
    cpu_s, cpu_v, cpu_g, _ = _run(dtype, "cpu", seed)
    musa_s, musa_v, musa_g, dev_type = _run(dtype, device, seed)
    assert dev_type == "musa"
    assert (cpu_s - musa_s).abs().max().item() <= tol
    assert (cpu_v - musa_v).abs().max().item() <= tol
    assert (cpu_g - musa_g).abs().max().item() <= tol
