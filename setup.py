"""Setuptools entry point with an explicit, opt-in MUSA native backend build."""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build import build as _build
from setuptools.command.build_py import build_py as _build_py

_MUSA_ARCH_FLAG = "--cuda-gpu-arch=mp_31"
_MUSA_COMPILE_FLAGS = ("-O3", "-fPIC")
_MUSA_LINK_FLAGS = ("-lmusart", "-Wl,-rpath,/usr/local/musa/lib")


def _tool_version(tool: str) -> str:
    try:
        proc = subprocess.run(
            [tool, "--version"], capture_output=True, text=True, check=False
        )
    except OSError as err:  # tool missing or not executable
        return f"<error {err}>"
    lines = (proc.stdout or proc.stderr or "").strip().splitlines()
    return lines[0] if lines else "<empty>"


class build_py(_build_py):
    """Build Python sources and optionally compile the shipped MUSA backend.

    The default package build is unchanged.  Setting
    ``SCHNETPACK_BUILD_MUSA=1`` is the only way to enable the MUSA compiler;
    the resulting shared object is copied into the installed package so the
    runtime loader never depends on task-specific output paths.
    """

    def run(self):
        super().run()
        if os.environ.get("SCHNETPACK_BUILD_MUSA") == "1":
            self._build_musa_backend()

    def _default_build_dir(self) -> Path:
        """Caller-owned build directory (setuptools ``build_temp``)."""
        build_temp = getattr(self.get_finalized_command("build"), "build_temp", None)
        if not build_temp:
            return Path(self.build_lib) / "_musa_native"
        return Path(build_temp) / "schnetpack_musa"

    def _config_identity(self, mcc: str, host_cxx: str) -> str:
        parts = [
            f"mcc={mcc}",
            f"mcc_version={_tool_version(mcc)}",
            f"cxx={host_cxx}",
            f"cxx_version={_tool_version(host_cxx)}",
            f"arch={_MUSA_ARCH_FLAG}",
            "compile=" + " ".join(_MUSA_COMPILE_FLAGS),
            "link=" + " ".join(_MUSA_LINK_FLAGS),
        ]
        musa_root = Path(mcc).resolve().parent.parent
        for name in ("version", "version.txt"):
            candidate = musa_root / name
            if candidate.is_file():
                parts.append(f"{name}={candidate.read_text().strip()}")
        return "\n".join(parts)

    def _build_musa_backend(self) -> None:
        root = Path(__file__).resolve().parent
        source = root / "musa_backend.mu"
        header = root / "musa_backend.h"
        if not source.is_file() or not header.is_file():
            raise RuntimeError("MUSA backend sources are missing")

        build_dir = Path(
            os.environ.get("SCHNETPACK_MUSA_BUILD_DIR") or self._default_build_dir()
        )
        build_dir.mkdir(parents=True, exist_ok=True)
        obj = build_dir / "musa_backend.o"
        so = build_dir / "libschnetpack_musa_backend.so"
        stamp = build_dir / "sources.sha256"

        mcc = os.environ.get("MUSA_MCC", "/usr/local/musa/bin/mcc")
        host_cxx = os.environ.get("CXX", "g++")
        identity = self._config_identity(mcc, host_cxx)
        digest = hashlib.sha256(
            source.read_bytes() + b"\0" + header.read_bytes() + b"\0"
            + identity.encode()
        ).hexdigest()

        # Serialize cache publication so concurrent builds cannot race on the
        # object/library files, and publish artifacts atomically: a reader
        # either sees the previous complete file or the new complete file.
        lock_path = build_dir / ".musa_build.lock"
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            cached = (
                obj.is_file()
                and so.is_file()
                and stamp.is_file()
                and stamp.read_text().strip() == digest
            )
            if not cached:
                obj_tmp = obj.with_name(obj.name + ".tmp")
                so_tmp = so.with_name(so.name + ".tmp")
                try:
                    subprocess.run(
                        [
                            mcc,
                            "-x",
                            "musa",
                            _MUSA_ARCH_FLAG,
                            *_MUSA_COMPILE_FLAGS,
                            f"-I{root}",
                            "-c",
                            str(source),
                            "-o",
                            str(obj_tmp),
                        ],
                        check=True,
                    )
                    subprocess.run(
                        [
                            host_cxx,
                            "-shared",
                            "-fPIC",
                            str(obj_tmp),
                            "-o",
                            str(so_tmp),
                            "-L/usr/local/musa/lib",
                            *_MUSA_LINK_FLAGS,
                        ],
                        check=True,
                    )
                    os.replace(obj_tmp, obj)
                    os.replace(so_tmp, so)
                finally:
                    for leftover in (obj_tmp, so_tmp):
                        if leftover.exists():
                            leftover.unlink()
                stamp_tmp = stamp.with_name(stamp.name + ".tmp")
                stamp_tmp.write_text(digest + "\n")
                os.replace(stamp_tmp, stamp)

        package_backend = Path(self.build_lib) / "schnetpack" / "nn" / "_musa"
        package_backend.mkdir(parents=True, exist_ok=True)
        target = package_backend / so.name
        target_tmp = target.with_name(target.name + ".tmp")
        shutil.copy2(so, target_tmp)
        os.replace(target_tmp, target)


class build(_build):
    """Keep setuptools' generated build tree on the caller-provided mount."""

    def initialize_options(self):
        super().initialize_options()
        configured_base = os.environ.get("SCHNETPACK_BUILD_BASE")
        if configured_base:
            self.build_base = configured_base


class _BinaryDistribution(Distribution):
    """Mark opt-in MUSA wheels as platform-specific, Python-only wheels as pure."""

    def has_ext_modules(self):
        return os.environ.get("SCHNETPACK_BUILD_MUSA") == "1"


setup(
    distclass=_BinaryDistribution,
    cmdclass={"build": build, "build_py": build_py},
)
