import operator
import os
from typing import Optional

import torch
from torch.autograd import Function

__all__ = ["scatter_add"]

_MUSA_TYPES = {"musa"}
_CUDA_TYPES = {"cuda"}


def _is_accelerator(device: torch.device) -> bool:
    return device.type in _MUSA_TYPES or device.type in _CUDA_TYPES


class _NativeMusaScatter:
    """Lazy loader for the compiled MUSA scatter-add kernel."""

    def __init__(self) -> None:
        self._lib = None
        self._load_error: Optional[Exception] = None

    def available(self) -> bool:
        return self._lib is not None or self._try_load()

    def _candidate_paths(self):
        roots = [
            os.environ.get("SCHNETPACK_MUSA_LIB"),
            os.path.join(os.path.dirname(__file__), "_musa"),
        ]
        names = (
            "libschnetpack_musa_backend.so",
            "schnetpack_musa_backend.so",
        )
        for root in roots:
            if not root:
                continue
            for name in names:
                path = os.path.join(root, name)
                if os.path.exists(path):
                    yield path

    def _try_load(self) -> bool:
        if self._lib is not None:
            return True
        if self._load_error is not None:
            return False
        import ctypes

        for path in self._candidate_paths():
            try:
                lib = ctypes.CDLL(path)
                for fn_name in (
                    "schnetpack_musa_scatter_add_f32",
                    "schnetpack_musa_scatter_add_f64",
                ):
                    fn = getattr(lib, fn_name)
                    fn.restype = ctypes.c_int
                    fn.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int64,
                        ctypes.c_int64,
                        ctypes.c_int64,
                        ctypes.c_uint64,
                        ctypes.c_int,
                    ]
                for fn_name in (
                    "schnetpack_musa_scatter_add_f32_1d",
                    "schnetpack_musa_scatter_add_f64_1d",
                ):
                    fn = getattr(lib, fn_name)
                    fn.restype = ctypes.c_int
                    fn.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int64,
                        ctypes.c_int64,
                        ctypes.c_uint64,
                        ctypes.c_int,
                    ]
                self._lib = lib
                return True
            except OSError as err:
                self._load_error = err
                continue
        if self._load_error is None:
            self._load_error = RuntimeError(
                "schnetpack MUSA scatter backend library was not found"
            )
        return False

    def scatter_add(
        self, x: torch.Tensor, idx_i: torch.Tensor, dim_size: int, dim: int
    ) -> torch.Tensor:
        if not self.available():
            raise RuntimeError(
                "MUSA scatter backend is unavailable: {}".format(self._load_error)
            )
        if x.device.type != "musa" or idx_i.device.type != "musa":
            raise RuntimeError("native MUSA scatter_add requires musa tensors")
        stream = torch.musa.current_stream(device=x.device)
        stream_handle = int(stream.musa_stream)
        device_index = x.device.index
        if device_index is None:
            device_index = torch.musa.current_device()
        if dim < 0:
            dim = dim + x.ndim
        if dim != 0:
            x = x.transpose(0, dim).contiguous()
        else:
            x = x.contiguous()
        idx = idx_i.contiguous().to(dtype=torch.int64)
        # The device kernel encodes its grid size as a signed 32-bit count.
        # Reject impossible shapes before converting dimensions for ctypes.
        max_elements = (2**31 - 1) * 256
        if x.shape[0] > 0 and x.ndim > 1:
            n_feat_check = 1
            for size in x.shape[1:]:
                n_feat_check *= int(size)
            if n_feat_check and x.shape[0] > max_elements // n_feat_check:
                raise OverflowError("native MUSA scatter_add input is too large")
        elif x.shape[0] > max_elements:
            raise OverflowError("native MUSA scatter_add input is too large")
        if x.ndim == 1:
            y = torch.zeros(dim_size, dtype=x.dtype, device=x.device)
            err = self._call_1d(x, idx, y, stream_handle, device_index, stream)
        else:
            feat_shape = x.shape[1:]
            n_feat = 1
            for s in feat_shape:
                n_feat *= int(s)
            x2 = x.reshape(x.shape[0], n_feat).contiguous()
            y2 = torch.zeros(dim_size, n_feat, dtype=x.dtype, device=x.device)
            err = self._call_2d(
                x2, idx, y2, n_feat, stream_handle, device_index, stream
            )
            y = y2.view((dim_size,) + tuple(feat_shape))
        if err != 0:
            raise RuntimeError("native MUSA scatter_add kernel failed with code {}".format(err))
        if dim != 0:
            y = y.transpose(0, dim).contiguous()
        return y

    def _call_1d(self, x, idx, y, stream_handle, device_index, stream) -> int:
        import ctypes

        # The native launch is asynchronous.  Record every allocation used by
        # the kernel on the exact TorchMUSA stream so the caching allocator
        # cannot recycle a temporary before the consumer finishes.
        x.record_stream(stream)
        idx.record_stream(stream)
        y.record_stream(stream)
        n_src = ctypes.c_int64(x.shape[0])
        dim_size = ctypes.c_int64(y.shape[0])
        x_ptr = ctypes.c_void_p(x.data_ptr())
        idx_ptr = ctypes.c_void_p(idx.data_ptr())
        y_ptr = ctypes.c_void_p(y.data_ptr())
        if x.dtype == torch.float32:
            return int(
                self._lib.schnetpack_musa_scatter_add_f32_1d(
                    x_ptr, idx_ptr, y_ptr, n_src, dim_size,
                    ctypes.c_uint64(stream_handle), ctypes.c_int(device_index)
                )
            )
        if x.dtype == torch.float64:
            return int(
                self._lib.schnetpack_musa_scatter_add_f64_1d(
                    x_ptr, idx_ptr, y_ptr, n_src, dim_size,
                    ctypes.c_uint64(stream_handle), ctypes.c_int(device_index)
                )
            )
        raise TypeError("native MUSA scatter_add supports float32/float64 only")

    def _call_2d(
        self, x, idx, y, n_feat: int, stream_handle, device_index, stream
    ) -> int:
        import ctypes

        x.record_stream(stream)
        idx.record_stream(stream)
        y.record_stream(stream)
        n_src = ctypes.c_int64(x.shape[0])
        n_feat_c = ctypes.c_int64(n_feat)
        dim_size = ctypes.c_int64(y.shape[0])
        x_ptr = ctypes.c_void_p(x.data_ptr())
        idx_ptr = ctypes.c_void_p(idx.data_ptr())
        y_ptr = ctypes.c_void_p(y.data_ptr())
        if x.dtype == torch.float32:
            return int(
                self._lib.schnetpack_musa_scatter_add_f32(
                    x_ptr, idx_ptr, y_ptr, n_src, n_feat_c, dim_size,
                    ctypes.c_uint64(stream_handle), ctypes.c_int(device_index)
                )
            )
        if x.dtype == torch.float64:
            return int(
                self._lib.schnetpack_musa_scatter_add_f64(
                    x_ptr, idx_ptr, y_ptr, n_src, n_feat_c, dim_size,
                    ctypes.c_uint64(stream_handle), ctypes.c_int(device_index)
                )
            )
        raise TypeError("native MUSA scatter_add supports float32/float64 only")


_NATIVE_MUSA = _NativeMusaScatter()


def _validate_scatter_contract(
    x: torch.Tensor, idx_i: torch.Tensor, dim_size: int, dim: int
) -> tuple[int, int]:
    """Validate the index_add contract before any native pointer is exposed."""
    if x.ndim == 0:
        raise ValueError("scatter_add requires an input tensor with at least one dimension")
    if not isinstance(idx_i, torch.Tensor):
        raise TypeError("scatter_add index must be a torch.Tensor")
    if x.device != idx_i.device:
        raise RuntimeError(
            "scatter_add requires x and idx_i on the same device, got {} and {}".format(
                x.device, idx_i.device
            )
        )
    if idx_i.ndim != 1:
        raise ValueError(
            "scatter_add index must be one-dimensional, got rank {}".format(idx_i.ndim)
        )
    if idx_i.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            "scatter_add index must have dtype torch.int32 or torch.int64, got {}".format(
                idx_i.dtype
            )
        )
    try:
        normalized_dim = operator.index(dim)
    except TypeError as exc:
        raise TypeError("scatter_add dim must be an integer") from exc
    if normalized_dim < 0:
        normalized_dim += x.ndim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise IndexError(
            "scatter_add dim {} out of range for a {}D tensor".format(dim, x.ndim)
        )
    try:
        output_size = operator.index(dim_size)
    except TypeError as exc:
        raise TypeError("scatter_add dim_size must be an integer") from exc
    if output_size < 0:
        raise ValueError("scatter_add dim_size must be non-negative")
    expected_indices = x.shape[normalized_dim]
    if idx_i.numel() != expected_indices:
        raise ValueError(
            "scatter_add index length {} does not match input dimension {}".format(
                idx_i.numel(), expected_indices
            )
        )
    if idx_i.numel() > 0:
        # This reduction is intentionally performed on the source device; it
        # is the safety barrier before the native kernel dereferences idx.
        min_index = int(idx_i.min().item())
        max_index = int(idx_i.max().item())
        if min_index < 0 or max_index >= output_size:
            raise IndexError(
                "scatter_add index values must be in [0, {}), got range [{}, {}]".format(
                    output_size, min_index, max_index
                )
            )
    # The native launch uses a signed 32-bit block count with 256 threads.
    # Fail explicitly rather than allowing an integer narrowing to wrap.
    max_elements = (2**31 - 1) * 256
    source_elements = 1
    for size in x.shape:
        source_elements *= int(size)
    if source_elements > max_elements:
        raise OverflowError("scatter_add input is too large for the native backend")
    return int(output_size), int(normalized_dim)


class _ScatterAddFn(Function):
    @staticmethod
    def forward(ctx, x, idx_i, dim_size, dim):
        ctx.save_for_backward(idx_i)
        ctx.dim = int(dim)
        ctx.x_shape = tuple(x.shape)
        if x.device.type == "musa":
            y = _NATIVE_MUSA.scatter_add(x, idx_i, int(dim_size), int(dim))
        else:
            shape = list(x.shape)
            shape[dim] = int(dim_size)
            tmp = torch.zeros(shape, dtype=x.dtype, device=x.device)
            y = tmp.index_add(dim, idx_i, x)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (idx_i,) = ctx.saved_tensors
        dim = ctx.dim
        if grad_output is None:
            return None, None, None, None
        grad_x = grad_output.index_select(dim, idx_i)
        if tuple(grad_x.shape) != ctx.x_shape:
            grad_x = grad_x.reshape(ctx.x_shape)
        return grad_x, None, None, None


def scatter_add(
    x: torch.Tensor, idx_i: torch.Tensor, dim_size: int, dim: int = 0
) -> torch.Tensor:
    """
    Sum over values with the same indices.

    Args:
        x: input values
        idx_i: index of center atom i
        dim_size: size of the dimension after reduction
        dim: the dimension to reduce

    Returns:
        reduced input

    """
    if torch.jit.is_scripting():
        # Preserve the original scriptable CPU/CUDA path exactly.  Scripted
        # consumers (e.g. the MD calculator) never execute the eager MUSA
        # dispatch below, so the eager-only validation/ctypes code must not
        # be part of the compiled program.
        return _scatter_add(x, idx_i, dim_size, dim)
    dim_size, dim = _validate_scatter_contract(x, idx_i, dim_size, dim)
    if x.device.type == "musa":
        if not _is_accelerator(x.device):
            raise RuntimeError("unexpected device for MUSA scatter_add")
        return _ScatterAddFn.apply(x, idx_i, dim_size, dim)
    if idx_i.dtype == torch.int32:
        # torch.index_add requires int64 indices on the host backends; keep
        # the public contract consistent by widening without changing values.
        idx_i = idx_i.to(dtype=torch.int64)
    return _scatter_add(x, idx_i, dim_size, dim)


@torch.jit.script
def _scatter_add(
    x: torch.Tensor, idx_i: torch.Tensor, dim_size: int, dim: int = 0
) -> torch.Tensor:
    shape = list(x.shape)
    shape[dim] = dim_size
    tmp = torch.zeros(shape, dtype=x.dtype, device=x.device)
    y = tmp.index_add(dim, idx_i, x)
    return y
