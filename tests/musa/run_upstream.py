"""Run related original schnetpack tests on a real MUSA device."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    # Opt in the project fixture plumbing; ordinary upstream CPU tests remain
    # untouched when this flag is absent.
    os.environ["SCHNETPACK_TEST_USE_MUSA"] = "1"
    install_root = Path(
        os.environ.get(
            "SCHNETPACK_INSTALL_ROOT", "/outputs/pythonpath/schnetpack_final"
        )
    ).resolve()
    if not install_root.is_dir():
        print(f"NO_GO: installed package root missing: {install_root}", file=sys.stderr)
        return 4
    # Run repository-owned original test files against the final installation.
    # Do not add /workspace/src, which would shadow the package under test.
    sys.path.insert(0, str(install_root))
    # Inherit the scheduler's device mapping unchanged.
    print("SCHNETPACK_TEST_USE_MUSA=1")
    print("SCHNETPACK_MUSA_LIB=", os.environ.get("SCHNETPACK_MUSA_LIB", "<auto>"))

    import torch
    import torch_musa

    if not torch.musa.is_available() or torch.musa.device_count() < 1:
        print("NO_GO: MUSA device is not available", file=sys.stderr)
        return 2

    import schnetpack
    import schnetpack.nn.scatter as scatter_mod

    print("schnetpack", schnetpack.__file__)
    print("scatter", scatter_mod.__file__)
    if install_root not in Path(schnetpack.__file__).resolve().parents:
        print(
            "NO_GO: workspace package shadowed final installation",
            schnetpack.__file__,
            file=sys.stderr,
        )
        return 5
    print("device", torch.musa.get_device_name(0), "count", torch.musa.device_count())
    if not scatter_mod._NATIVE_MUSA.available():
        print(
            "NO_GO: native MUSA scatter backend missing:",
            scatter_mod._NATIVE_MUSA._load_error,
            file=sys.stderr,
        )
        return 3

    import pytest

    repo = Path(__file__).resolve().parents[2]
    tests = [
        str(repo / "tests/atomistic/test_response.py"),
        str(repo / "tests/atomistic/test_offset.py"),
        str(repo / "tests/nn/test_activations.py"),
    ]
    args = [
        "-p",
        "no:cacheprovider",
        "-q",
        "--tb=short",
        "--junitxml=/outputs/junit/upstream.xml",
        *tests,
    ]
    print("pytest", args)
    code = pytest.main(args)
    print("pytest_exit", int(code))
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
