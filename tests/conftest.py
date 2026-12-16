import numpy as np
import pytest
from ase import Atoms


@pytest.fixture(scope="session")
def cutoff():
    return 5.0


# example datasets
@pytest.fixture(scope="session")
def max_atoms():
    return 10


@pytest.fixture(scope="session")
def min_atoms():
    return 2


@pytest.fixture(scope="session")
def num_data():
    return 20


@pytest.fixture(scope="session")
def property_shapes():
    return dict(
        property1=[1], derivative1=[-1, 3], contributions1=[-1, 1], property2=[1]
    )


@pytest.fixture(scope="session")
def property_units():
    return dict(
        property1="ev", derivative1="ev/Ang", contributions1="ev", property2="D"
    )


@pytest.fixture(params=[1, 10], ids=["small_batch", "big_batch"])
def batch_size(request):
    return request.param


@pytest.fixture(scope="session")
def example_data(min_atoms, max_atoms, num_data, property_shapes):
    """
    List of (ase.Atoms, data) tuples with different sized atomic systems. Created
    randomly.
    """
    data = []
    for i in range(1, num_data + 1):
        n_atoms = np.random.randint(min_atoms, max_atoms)
        z = np.random.randint(1, 100, size=(n_atoms,))
        r = np.random.randn(n_atoms, 3)
        c = np.random.randn(3, 3)
        pbc = np.random.randint(0, 2, size=(3,)) > 0
        ats = Atoms(numbers=z, positions=r, cell=c, pbc=pbc)

        props = dict()
        for pname, p_shape in property_shapes.items():
            appl_shape = [dim if dim != -1 else n_atoms for dim in p_shape]
            props[pname] = np.random.rand(*appl_shape)

        data.append((ats, props))

    return data


@pytest.fixture(scope="session")
def example_data_pbc(min_atoms, max_atoms, num_data, property_shapes):
    """
    List of (ase.Atoms, data) tuples with different sized periodic atomic systems.
    """
    data = []
    for i in range(1, num_data + 1):
        n_atoms = np.random.randint(min_atoms, max_atoms)
        z = np.random.randint(1, 100, size=(n_atoms,))
        r = np.random.randn(n_atoms, 3)
        c = np.random.randn(3, 3)
        pbc = np.ones((3,))
        ats = Atoms(numbers=z, positions=r, cell=c, pbc=pbc)

        props = dict()
        for pname, p_shape in property_shapes.items():
            appl_shape = [dim if dim != -1 else n_atoms for dim in p_shape]
            props[pname] = np.random.rand(*appl_shape)

        data.append((ats, props))

    return data


import pytest
from ase import Atoms
import numpy as np
import torch

import schnetpack as spk


@pytest.fixture
def single_atom():
    props = {
        spk.properties.Z: torch.tensor([6]),
        spk.properties.R: torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
        spk.properties.cell: torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([False, False, False]),
        spk.properties.n_atoms: torch.tensor([1]),
    }
    return props


@pytest.fixture
def two_atoms():
    props = {
        spk.properties.Z: torch.tensor([6, 2]),
        spk.properties.R: torch.tensor(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=torch.float64
        ),
        spk.properties.cell: torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([False, False, False]),
        spk.properties.n_atoms: torch.tensor([2]),
    }
    return props


@pytest.fixture
def four_atoms():
    props = {
        spk.properties.Z: torch.tensor([6, 2, 1, 7]),
        spk.properties.R: torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
            dtype=torch.float64,
        ),
        spk.properties.cell: torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([False, False, False]),
        spk.properties.n_atoms: torch.tensor([4]),
    }
    return props


@pytest.fixture
def single_site_crystal():
    props = {
        spk.properties.Z: torch.tensor([6]),
        spk.properties.R: torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
        spk.properties.cell: torch.eye(3, dtype=torch.float64),
        spk.properties.pbc: torch.tensor([True, True, True]),
        spk.properties.n_atoms: torch.tensor([1]),
    }
    return props


@pytest.fixture
def two_site_crystal():
    props = {
        spk.properties.Z: torch.tensor([6, 1]),
        spk.properties.R: torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]], dtype=torch.float64
        ),
        spk.properties.cell: torch.eye(3, dtype=torch.float64),
        spk.properties.pbc: torch.tensor([True, True, True]),
        spk.properties.n_atoms: torch.tensor([2]),
    }
    return props


@pytest.fixture(params=[0, 1])
def crystal(request, single_site_crystal, two_site_crystal):
    crystals = [single_site_crystal, two_site_crystal]
    yield crystals[request.param]


@pytest.fixture
def h2o():
    return Atoms(positions=np.random.rand(3, 3), numbers=[1, 1, 8])


@pytest.fixture
def o2():
    return Atoms(positions=np.random.rand(2, 3), numbers=[8, 8])


@pytest.fixture
def environment_periodic():
    """
    System representing Argon gas in a box with periodic boundary conditions.
    Neighbor indices, shifts and distance vectors have been precomputed for a cutoff of 5 Angstrom
    """
    cutoff = 5.0
    props = {
        spk.properties.Z: torch.tensor(np.ones(5) * 18),
        spk.properties.R: torch.tensor(
            [
                [1.8475400, 3.1888300, 2.88069500],
                [5.1524600, 1.4996200, 4.04490500],
                [3.9796300, 4.4159900, 5.77417500],
                [4.5911200, 4.6424400, 1.67305500],
                [2.1663800, 1.3575600, 6.32694500],
            ],
            dtype=torch.float64,
        ),
        spk.properties.cell: torch.tensor(
            [[[7.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([True, True, True]),
        spk.properties.n_atoms: torch.tensor([5]),
    }
    neighbors = {
        spk.properties.idx_i: torch.LongTensor(
            [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
            ]
        ),
        spk.properties.idx_j: torch.LongTensor(
            [
                4,
                1,
                3,
                3,
                2,
                1,
                4,
                0,
                4,
                3,
                2,
                0,
                2,
                3,
                4,
                1,
                4,
                4,
                3,
                3,
                1,
                0,
                2,
                0,
                1,
                2,
                1,
                0,
                4,
                1,
                2,
                1,
                0,
                3,
                0,
                2,
            ]
        ),
        spk.properties.offsets: torch.tensor(
            [
                [0.0, 0.0, -8.0],
                [-7.0, 0.0, 0.0],
                [-7.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [7.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, -6.0, 0.0],
                [0.0, -6.0, 0.0],
                [7.0, 0.0, 0.0],
                [0.0, 6.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 6.0, 0.0],
                [0.0, 0.0, 8.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -8.0],
                [7.0, 0.0, 0.0],
                [0.0, 6.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 6.0, -8.0],
                [-7.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, -6.0, 8.0],
                [0.0, 0.0, 8.0],
                [0.0, -6.0, 0.0],
            ],
            dtype=torch.float64,
        ),
        spk.properties.Rij: torch.tensor(
            [
                [0.31884, -1.83127, -4.55375],
                [-3.69508, -1.68921, 1.16421],
                [-4.25642, 1.45361, -1.20764],
                [2.74358, 1.45361, -1.20764],
                [2.13209, 1.22716, 2.89348],
                [3.30492, -1.68921, 1.16421],
                [0.31884, -1.83127, 3.44625],
                [3.69508, 1.68921, -1.16421],
                [-2.98608, -0.14206, 2.28204],
                [-0.56134, 3.14282, -2.37185],
                [-1.17283, 2.91637, 1.72927],
                [-3.30492, 1.68921, -1.16421],
                [-1.17283, -3.08363, 1.72927],
                [-0.56134, -2.85718, -2.37185],
                [4.01392, -0.14206, 2.28204],
                [1.17283, 3.08363, -1.72927],
                [-1.81325, -3.05843, 0.55277],
                [-1.81325, 2.94157, 0.55277],
                [0.61149, 0.22645, 3.89888],
                [0.61149, 0.22645, -4.10112],
                [1.17283, -2.91637, -1.72927],
                [-2.13209, -1.22716, -2.89348],
                [-0.61149, -0.22645, -3.89888],
                [4.25642, -1.45361, 1.20764],
                [0.56134, 2.85718, 2.37185],
                [-0.61149, -0.22645, 4.10112],
                [0.56134, -3.14282, 2.37185],
                [-2.74358, -1.45361, 1.20764],
                [-2.42474, 2.71512, -3.34611],
                [-4.01392, 0.14206, -2.28204],
                [1.81325, 3.05843, -0.55277],
                [2.98608, 0.14206, -2.28204],
                [-0.31884, 1.83127, -3.44625],
                [2.42474, -2.71512, 3.34611],
                [-0.31884, 1.83127, 4.55375],
                [1.81325, -2.94157, -0.55277],
            ],
            dtype=torch.float64,
        ),
    }
    return cutoff, props, neighbors


@pytest.fixture
def environment_nonperiodic():
    """
    System representing Argon gas in a box without periodic boundary conditions.
    Neighbor indices, shifts and distance vectors have been precomputed for a cutoff of
    5 Angstrom
    """
    cutoff = 5.0
    props = {
        spk.properties.Z: torch.tensor(np.ones(5) * 18),
        spk.properties.R: torch.tensor(
            [
                [1.8475400, 3.1888300, 2.88069500],
                [5.1524600, 1.4996200, 4.04490500],
                [3.9796300, 4.4159900, 5.77417500],
                [4.5911200, 4.6424400, 1.67305500],
                [2.1663800, 1.3575600, 6.32694500],
            ],
            dtype=torch.float64,
        ),
        spk.properties.cell: torch.tensor(
            [[[7.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([False, False, False]),
        spk.properties.n_atoms: torch.tensor([5]),
    }
    neighbors = {
        spk.properties.idx_i: torch.LongTensor(
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4]
        ),
        spk.properties.idx_j: torch.LongTensor(
            [1, 2, 3, 4, 0, 2, 3, 4, 4, 3, 1, 0, 0, 1, 2, 0, 1, 2]
        ),
        spk.properties.Rij: torch.tensor(
            [
                [3.30492, -1.68921, 1.16421],
                [2.13209, 1.22716, 2.89348],
                [2.74358, 1.45361, -1.20764],
                [0.31884, -1.83127, 3.44625],
                [-3.30492, 1.68921, -1.16421],
                [-1.17283, 2.91637, 1.72927],
                [-0.56134, 3.14282, -2.37185],
                [-2.98608, -0.14206, 2.28204],
                [-1.81325, -3.05843, 0.55277],
                [0.61149, 0.22645, -4.10112],
                [1.17283, -2.91637, -1.72927],
                [-2.13209, -1.22716, -2.89348],
                [-2.74358, -1.45361, 1.20764],
                [0.56134, -3.14282, 2.37185],
                [-0.61149, -0.22645, 4.10112],
                [-0.31884, 1.83127, -3.44625],
                [2.98608, 0.14206, -2.28204],
                [1.81325, 3.05843, -0.55277],
            ],
            dtype=torch.float64,
        ),
    }
    return cutoff, props, neighbors


@pytest.fixture(params=[0, 1])
def environment(request, environment_nonperiodic, environment_periodic):
    environments = [environment_nonperiodic, environment_periodic]
    return environments[request.param]


# --- MUSA fixture plumbing (original fixtures/assertions unchanged) ---
import os as _os

_MUSA_TEST_FLAG = "SCHNETPACK_TEST_USE_MUSA"
# The leased S5000 muDNN has no float64 transcendental unary kernels
# (EXP/LOG raise NOT_SUPPORTED for DOUBLE).  Instead of routing those original
# double inputs to the CPU, the native mcc backend supplies real device
# exp/log/log1p kernels (see schnetpack.nn._musa) so the unchanged upstream
# tests run their float64 reference expression on the MUSA device.

_FACTORY_NAMES = (
    "tensor",
    "as_tensor",
    "rand",
    "randn",
    "zeros",
    "ones",
    "empty",
    "full",
    "arange",
    "linspace",
)


def _require_musa_device():
    import torch
    import torch_musa  # registers the real PrivateUse1 backend

    if not torch.musa.is_available() or torch.musa.device_count() < 1:
        raise RuntimeError("MUSA device is required; CPU production fallback is disabled")
    return torch.device("musa:0")


@pytest.fixture(scope="session", autouse=True)
def musa_runtime_device():
    """Optionally place original CPU-created fixtures onto the real MUSA device.

    The upstream suite must retain its normal CPU behavior unless the dedicated
    MUSA runner opts in explicitly.  All monkey-patched Torch state is restored
    even when a test fails.
    """
    if _os.environ.get(_MUSA_TEST_FLAG) != "1":
        yield None
        return

    import torch

    device = _require_musa_device()
    from schnetpack.nn._musa import (
        disable_double_transcendentals,
        enable_double_transcendentals,
    )

    enable_double_transcendentals()
    try:
        previous_default_device = torch.get_default_device()
    except AttributeError:
        previous_default_device = torch.device("cpu")
    import functools

    originals = {"Tensor.numpy": torch.Tensor.numpy, "LongTensor": torch.LongTensor}
    originals.update({name: getattr(torch, name) for name in _FACTORY_NAMES})

    def _place(kwargs):
        if kwargs.get("device") is not None:
            return kwargs
        kwargs["device"] = device
        return kwargs

    def _factory(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # Preserve upstream CPU RNG/input generation, then transfer only.
            if kwargs.get("device") is not None:
                return fn(*args, **kwargs)
            generated = fn(*args, **{**kwargs, "device": "cpu"})
            moved = generated.to(device)
            if generated.is_leaf and generated.requires_grad and fn.__name__ != "as_tensor":
                moved = moved.detach().requires_grad_(True)
            return moved

        return wrapper

    def _long_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return originals["LongTensor"](*args, **kwargs).to(device)

    class _MusaLongTensor(torch.Tensor):
        """Class shim: device-aware ``torch.LongTensor``.

        Kept a real class (not a plain function) because ``torch.jit`` uses
        ``torch.LongTensor`` inside an ``issubclass`` tuple, which requires a
        class object.
        """

        def __new__(cls, *args, **kwargs):
            return _long_tensor(*args, **kwargs)

    def _numpy(self, *args, **kwargs):
        if self.device.type != "cpu":
            self = self.cpu()
        return originals["Tensor.numpy"](self, *args, **kwargs)

    try:
        torch.set_default_device("cpu")
        for name in _FACTORY_NAMES:
            setattr(torch, name, _factory(originals[name]))
        torch.LongTensor = _MusaLongTensor
        torch.Tensor.numpy = _numpy
        yield device
    finally:
        # Restore every global even when one assignment fails.  A restoration
        # error is actionable test-environment corruption, so surface it
        # instead of silently leaving later tests with altered Torch state.
        restore_errors = []
        for target, value in (("torch.Tensor.numpy", originals["Tensor.numpy"]),) + tuple(
            (f"torch.{name}", originals[name]) for name in _FACTORY_NAMES
        ) + (("torch.LongTensor", originals["LongTensor"]),):
            try:
                if target.endswith("Tensor.numpy"):
                    torch.Tensor.numpy = value
                else:
                    setattr(torch, target.split(".")[-1], value)
            except Exception as exc:
                restore_errors.append(f"{target}: {exc!r}")
        try:
            torch.set_default_device(previous_default_device)
        except Exception as exc:
            restore_errors.append(f"torch.set_default_device: {exc!r}")
        try:
            disable_double_transcendentals()
        except Exception as exc:
            restore_errors.append(f"disable_double_transcendentals: {exc!r}")
        if restore_errors:
            raise RuntimeError(
                "failed to restore Torch test state: " + "; ".join(restore_errors)
            )
