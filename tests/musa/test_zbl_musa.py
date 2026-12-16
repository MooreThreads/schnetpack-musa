"""Independent device oracle for the production ZBLRepulsionEnergy path.

No native/upstream test exercises ``ZBLRepulsionEnergy`` anywhere in the
tracked repository (tests/, examples/, interfaces/, package tests).  Until one
exists, this test verifies the real production module on a leased MUSA device
against the untouched CPU reference at original float64 precision: identical
seed/inputs, no global ``enable_double_transcendentals`` shim.
"""

import copy

import pytest
import torch

import schnetpack.properties as properties
from schnetpack.atomistic.nuclear_repulsion import ZBLRepulsionEnergy
from schnetpack.nn.cutoff import CosineCutoff
from schnetpack.nn import _musa as nM


def _require_musa():
    import torch_musa  # noqa: F401  registers PrivateUse1

    if not torch.musa.is_available() or torch.musa.device_count() < 1:
        pytest.skip("MUSA device required")
    return torch.device("musa:0")


def _system(seed, n_pairs, dtype, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randint(1, 10, (6,), generator=g).to(dtype).to(device)
    idx_i = torch.randint(0, 6, (n_pairs,), generator=g).to(device)
    idx_j = torch.randint(0, 6, (n_pairs,), generator=g).to(device)
    rij = (torch.rand((n_pairs, 3), generator=g, dtype=torch.float64) * 4.0 + 0.5).to(
        dtype
    ).to(device)
    idx_m = torch.zeros(6, dtype=torch.int64).to(device)
    return z, idx_i, idx_j, rij, idx_m


def _run(dtype, cutoff, device, seed):
    module = ZBLRepulsionEnergy("eV", "Angstrom", "y", trainable=True).to(dtype)
    if cutoff:
        module.cutoff_fn = CosineCutoff(6.0)
    module = copy.deepcopy(module).to(device)
    z, idx_i, idx_j, rij0, idx_m = _system(seed, 12, dtype, device)
    r = rij0.clone().requires_grad_(True)
    inputs = {
        properties.Z: z,
        properties.Rij: r,
        properties.idx_i: idx_i,
        properties.idx_j: idx_j,
        properties.idx_m: idx_m,
    }
    out = module(inputs)["y"]
    out.sum().backward()
    grads = {
        name: p.grad.detach().float().cpu()
        for name, p in (
            ("a_pow", module.a_pow),
            ("a_div", module.a_div),
            ("coefficients", module.coefficients),
            ("exponents", module.exponents),
        )
    }
    return out.detach().float().cpu(), r.grad.detach().float().cpu(), grads


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("cutoff", [False, True])
def test_zbl_musa_matches_cpu(dtype, cutoff):
    device = _require_musa()
    seed = 1234
    tol = 1e-10 if dtype == torch.float64 else 1e-4
    torch.manual_seed(seed)
    cpu_v, cpu_r, cpu_p = _run(dtype, cutoff, "cpu", seed)
    torch.manual_seed(seed)
    musa_v, musa_r, musa_p = _run(dtype, cutoff, device, seed)

    assert (cpu_v - musa_v).abs().max().item() <= tol
    assert (cpu_r - musa_r).abs().max().item() <= tol
    for key in cpu_p:
        assert (cpu_p[key] - musa_p[key]).abs().max().item() <= tol


def test_zbl_musa_stays_on_device():
    device = _require_musa()
    module = ZBLRepulsionEnergy("eV", "Angstrom", "y", trainable=True).double().to(device)
    z, idx_i, idx_j, rij, idx_m = _system(7, 8, torch.float64, device)
    inputs = {
        properties.Z: z,
        properties.Rij: rij.requires_grad_(True),
        properties.idx_i: idx_i,
        properties.idx_j: idx_j,
        properties.idx_m: idx_m,
    }
    out = module(inputs)["y"]
    assert out.device.type == "musa"
    assert nM.load_native_backend() is not None


def test_device_norm_f64_musa_zero_safe_grad():
    device = _require_musa()
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    norm = nM.device_norm(x, dim=1)
    assert norm.device.type == "musa"
    assert norm.detach().cpu().tolist() == [0.0, 5.0]
    norm.sum().backward()
    assert x.grad.detach().cpu().tolist() == [[0.0, 0.0, 0.0], [0.6, 0.8, 0.0]]
