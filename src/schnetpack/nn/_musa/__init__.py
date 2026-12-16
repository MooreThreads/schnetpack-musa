"""Optional native MUSA backend helpers.

This package ships ``libschnetpack_musa_backend.so`` built with ``mcc``.  The
library provides the production scatter-add kernel (see
:mod:`schnetpack.nn.scatter`) and double-precision elementwise transcendentals
that muDNN does not implement for ``float64`` (``EXP``/``LOG`` raise
``NOT_SUPPORTED`` for ``DOUBLE``).  The double kernels execute on the MUSA
device through the device math library; they never fall back to the host or
silently narrow to single precision.
"""

from __future__ import annotations

import ctypes
import os

import torch
from typing import Callable, Dict, Optional

__all__ = [
    "load_native_backend",
    "enable_double_transcendentals",
    "disable_double_transcendentals",
    "native_exp",
    "native_log",
    "native_log1p",
    "native_expm1",
    "native_sqrt",
    "native_norm",
    "device_linear",
    "device_sqrt",
    "device_silu",
    "device_activation",
    "native_softplus",
    "device_softplus",
    "device_pow",
    "device_l1_normalize",
    "device_exp",
    "device_log",
]

_UNARY_FUNCTIONS = (
    "schnetpack_musa_exp_f64",
    "schnetpack_musa_log_f64",
    "schnetpack_musa_log1p_f64",
    "schnetpack_musa_expm1_f64",
    "schnetpack_musa_softplus_f64",
    "schnetpack_musa_sqrt_f64",
)

_LIB = None
_LOAD_ERROR: Optional[Exception] = None
_UNARY: Dict[str, Callable] = {}
_ORIGINALS: Dict[str, Callable] = {}


def _candidate_paths():
    roots = [
        os.environ.get("SCHNETPACK_MUSA_LIB"),
        os.path.dirname(os.path.abspath(__file__)),
    ]
    names = ("libschnetpack_musa_backend.so", "schnetpack_musa_backend.so")
    for root in roots:
        if not root:
            continue
        for name in names:
            path = os.path.join(root, name)
            if os.path.exists(path):
                yield path


def load_native_backend():
    """Load (once) the compiled MUSA backend shared library."""
    global _LIB, _LOAD_ERROR
    if _LIB is not None:
        return _LIB
    if _LOAD_ERROR is not None:
        return None
    for path in _candidate_paths():
        try:
            lib = ctypes.CDLL(path)
            for name in _UNARY_FUNCTIONS:
                fn = getattr(lib, name)
                fn.restype = ctypes.c_int
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int64,
                    ctypes.c_uint64,
                    ctypes.c_int,
                ]
                _UNARY[name] = fn
            _LIB = lib
            return lib
        except (OSError, AttributeError) as err:
            _LOAD_ERROR = err
            continue
    if _LOAD_ERROR is None:
        _LOAD_ERROR = RuntimeError(
            "schnetpack MUSA backend library was not found next to "
            "schnetpack.nn._musa or in SCHNETPACK_MUSA_LIB"
        )
    return None


def _run_unary(fn_name: str, x):
    import torch

    if x.device.type != "musa":
        raise RuntimeError("native MUSA transcendental requires a musa tensor")
    lib = load_native_backend()
    if lib is None:
        raise RuntimeError(f"MUSA backend unavailable: {_LOAD_ERROR}")
    xc = x.contiguous()
    out = torch.empty_like(xc)
    stream = torch.musa.current_stream(device=xc.device)
    device_index = xc.device.index
    if device_index is None:
        device_index = torch.musa.current_device()
    err = _UNARY[fn_name](
        ctypes.c_void_p(xc.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int64(xc.numel()),
        ctypes.c_uint64(int(stream.musa_stream)),
        ctypes.c_int(device_index),
    )
    if err != 0:
        raise RuntimeError(
            f"native MUSA {fn_name} failed with musa error {err}"
        )
    return out


class _NativeExpF64(torch.autograd.Function):
    """Differentiable native ``exp`` for ``float64`` MUSA tensors.

    muDNN raises ``NOT_SUPPORTED`` for ``DOUBLE`` ``EXP``; the mcc/libdevice
    kernel performs the computation on the device.  The backward pass
    ``d/dx e^x = e^x`` reuses the saved forward output, so the operator stays
    differentiable for higher-order derivatives (force/stress grad-grad).
    """

    @staticmethod
    def forward(ctx, x):
        y = _run_unary("schnetpack_musa_exp_f64", x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        return grad_out * y


class _NativeLogF64(torch.autograd.Function):
    """Differentiable native ``log`` for ``float64`` MUSA tensors."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _run_unary("schnetpack_musa_log_f64", x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out / x


class _NativeLog1pF64(torch.autograd.Function):
    """Differentiable native ``log1p`` for ``float64`` MUSA tensors."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _run_unary("schnetpack_musa_log1p_f64", x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out / (1.0 + x)


class _NativeExpm1F64(torch.autograd.Function):
    """Differentiable native ``expm1`` for ``float64`` MUSA tensors.

    ``d/dx (e^x - 1) = e^x = y + 1``; the backward pass reuses the saved
    forward output so higher-order derivatives stay on the MUSA device and in
    double precision.
    """

    @staticmethod
    def forward(ctx, x):
        y = _run_unary("schnetpack_musa_expm1_f64", x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        return grad_out * (y + 1.0)


class _NativeSqrtF64(torch.autograd.Function):
    """Differentiable native ``sqrt`` for ``float64`` MUSA tensors.

    ``d/dx sqrt(x) = 1 / (2 sqrt(x))``; the backward reuses the saved forward
    output.  At ``x == 0`` the derivative is ``+inf`` exactly as stock
    ``torch.sqrt`` reports on CPU, never ``NaN``.
    """

    @staticmethod
    def forward(ctx, x):
        y = _run_unary("schnetpack_musa_sqrt_f64", x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        return grad_out * (0.5 / y)


class _NativeNormF64(torch.autograd.Function):
    """Zero-safe Euclidean norm for ``float64`` MUSA tensors.

    ``torch.norm``/``linalg.vector_norm`` reject ``DOUBLE`` on MUSA and DNN
    ``SQRT`` is unsupported, so the norm is assembled from the native ``sqrt``
    kernel and device arithmetic.  The backward ``x / |x|`` uses an explicit
    zero mask, so the gradient at a zero vector is exactly ``0`` instead of the
    ``NaN`` produced by the naive ``x / sqrt(sum(x**2))`` form.
    """

    @staticmethod
    def forward(ctx, x, dim, keepdim):
        sq = (x * x).sum(dim=dim, keepdim=keepdim)
        y = _run_unary("schnetpack_musa_sqrt_f64", sq)
        ctx.save_for_backward(x, y)
        ctx.dim = dim
        ctx.keepdim = keepdim
        return y

    @staticmethod
    def backward(ctx, grad_out):
        import torch

        x, y = ctx.saved_tensors
        keepdim = ctx.keepdim
        y_view = y if keepdim else y.unsqueeze(ctx.dim)
        mask = (y_view > 0).to(x.dtype)
        safe = y_view * mask + (1.0 - mask)
        g = grad_out if keepdim else grad_out.unsqueeze(ctx.dim)
        return g * x / safe, None, None


def native_sqrt(x):
    """Differentiable ``sqrt`` on ``float64`` MUSA via the native mcc kernel."""
    return _NativeSqrtF64.apply(_require_f64_musa(x, "sqrt"))


def native_norm(x, dim, keepdim=False):
    """Euclidean norm for ``float64`` MUSA tensors with zero-safe gradient."""
    _require_f64_musa(x, "norm")
    return _NativeNormF64.apply(x, dim, keepdim)


def _require_f64_musa(x, name):
    import torch

    if not (isinstance(x, torch.Tensor) and x.device.type == "musa"):
        raise RuntimeError(f"native {name} requires a MUSA tensor")
    if x.dtype != torch.float64:
        raise RuntimeError(f"native {name} requires a float64 tensor")
    return x


def native_exp(x):
    """Differentiable ``exp`` on ``float64`` MUSA via the native mcc kernel."""
    return _NativeExpF64.apply(_require_f64_musa(x, "exp"))


def native_log(x):
    """Differentiable ``log`` on ``float64`` MUSA via the native mcc kernel."""
    return _NativeLogF64.apply(_require_f64_musa(x, "log"))


def native_log1p(x):
    """Differentiable ``log1p`` on ``float64`` MUSA via the native mcc kernel."""
    return _NativeLog1pF64.apply(_require_f64_musa(x, "log1p"))


def native_expm1(x):
    """Differentiable ``expm1`` on ``float64`` MUSA via the native mcc kernel."""
    return _NativeExpm1F64.apply(_require_f64_musa(x, "expm1"))


_NATIVE_UNARY = {
    "exp": native_exp,
    "log": native_log,
    "log1p": native_log1p,
    "expm1": native_expm1,
    "sqrt": native_sqrt,
}


def device_pow(base, exponent):
    """``base ** exponent`` avoiding unsupported ``aten::log`` f64 MUSA.

    ``a ** b`` records an ``aten::log(a)`` term in its backward, and muDNN
    rejects ``DOUBLE`` ``LOG``; the double MUSA path is rewritten as the
    equivalent ``exp(b * log(a))`` built from the native kernels.
    """
    if _is_f64_musa(base) or _is_f64_musa(exponent):
        return device_exp(exponent * device_log(base))
    return base**exponent


def device_softplus(x):
    """Stable ``log(1+e^x)``, native mcc kernel for ``float64`` MUSA tensors."""
    if _is_f64_musa(x):
        return native_softplus(x)
    import torch.nn.functional as F

    return F.softplus(x)


def device_l1_normalize(x, dim, eps=1e-12):
    """L1 normalization matching ``F.normalize(p=1)`` for ``float64`` MUSA.

    ``Tensor.norm``/``clamp_min`` reject ``DOUBLE`` on MUSA, so the double
    device path computes ``sum|x|`` and applies the same ``eps`` floor with
    device arithmetic; every other dtype/device keeps stock ``F.normalize``.
    """
    if _is_f64_musa(x):
        denom = x.abs().sum(dim=dim, keepdim=True)
        under = (denom < eps).to(x.dtype)
        denom = denom + under * (eps - denom)
        return x / denom
    import torch.nn.functional as F

    return F.normalize(x, p=1.0, dim=dim, eps=eps)


def device_norm(x, dim, keepdim=False):
    """Euclidean norm, native mcc kernel for ``float64`` MUSA tensors."""
    if _is_f64_musa(x):
        return native_norm(x, dim, keepdim)
    return torch.norm(x, dim=dim, keepdim=keepdim)


def _is_f64_musa(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "musa"
        and x.dtype == torch.float64
    )


class _NativeLinearF64(torch.autograd.Function):
    """Double ``linear`` for MUSA that avoids two muDNN restrictions.

    muDNN (v3300) rejects the fused double bias-add path (``RunWithBiasAdd``)
    and its autograd ``gemm<double>`` backward mis-reads the leading dimension
    (``ldb``/``lda`` == 0) whenever an operand is non-contiguous.  Computing
    ``x @ W.t() + b`` with explicitly contiguous operands and an explicit
    backward keeps the identical real-arithmetic result on the device.
    """

    @staticmethod
    def forward(ctx, x, weight, bias):
        xc = x.contiguous()
        wc = weight.contiguous()
        ctx.save_for_backward(xc, wc)
        ctx.has_bias = bias is not None
        y = torch.matmul(xc, wc.t())
        if bias is not None:
            y = y + bias
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        g = grad_out.contiguous()
        grad_x = torch.matmul(g, weight)
        grad_w = torch.matmul(g.transpose(-2, -1).contiguous(), x)
        grad_b = g.reshape(-1, g.shape[-1]).sum(0) if ctx.has_bias else None
        return grad_x, grad_w, grad_b


def device_linear(x, weight, bias=None):
    """``F.linear`` avoiding the double muDNN matmul rejections.

    For ``float64`` MUSA tensors the double path is computed through
    :class:`_NativeLinearF64` (exact contiguous ``x @ W.t() + b`` and an
    explicit contiguous backward).  Every other dtype/device keeps stock
    ``F.linear`` unchanged.  ``torch.jit`` folds the ``is_scripting`` branch,
    so the scripted CPU/CUDA path is byte-identical.
    """
    if torch.jit.is_scripting():
        return torch.nn.functional.linear(x, weight, bias)
    if _is_f64_musa(x):
        # The 2-D double forward/backward is exact through the native linear.
        # Batched double BMM remains unsupported by muDNN, so keep the prior
        # split bias-add path for higher-rank inputs.
        if x.dim() == 2:
            return _NativeLinearF64.apply(x, weight, bias)
        if bias is not None:
            return torch.nn.functional.linear(x, weight, None) + bias
    return torch.nn.functional.linear(x, weight, bias)


def device_sqrt(x):
    """``sqrt`` for a tensor, native mcc kernel for ``float64`` MUSA."""
    if _is_f64_musa(x):
        return native_sqrt(x)
    return torch.sqrt(x)


def device_silu(x):
    """``F.silu`` avoiding the double ``SILU``/``SIGMOID`` muDNN rejection.

    ``silu(x) = x * sigmoid(x) = x / (1 + e^{-x})`` is assembled from the
    native double ``exp`` kernel on ``float64`` MUSA; every other dtype/device
    keeps stock ``F.silu`` unchanged.
    """
    if _is_f64_musa(x):
        return x / (1.0 + native_exp(-x))
    import torch.nn.functional as F

    return F.silu(x)


def device_activation(activation):
    """Map a known activation to its device-safe form (``silu`` only)."""
    import torch.nn.functional as F

    if activation is None:
        return None
    if activation is F.silu or getattr(activation, "__name__", "") == "silu":
        return device_silu
    return activation


def device_exp(x):
    """``exp`` for a tensor, on-device native mcc kernel for ``float64`` MUSA.

    Every other dtype/device uses stock ``torch.exp`` unchanged, so the stock
    CPU/CUDA reference and the float32 MUSA path are untouched.
    """
    if _is_f64_musa(x):
        return native_exp(x)
    return torch.exp(x)


def device_log(x):
    """``log`` for a tensor, native mcc kernel for ``float64`` MUSA."""
    if _is_f64_musa(x):
        return native_log(x)
    return torch.log(x)


def _make_wrapper(name: str, original):
    """Opt-in ``torch`` unary override that keeps kwargs/out and autograd.

    Only ``float64`` MUSA tensors are routed to the native kernel; every other
    dtype/device (including the stock CPU reference) calls the untouched
    original.  ``out=`` is honoured in place, and the native autograd Function
    keeps gradients flowing so downstream force/response derivatives work.
    """
    import torch

    native_fn = _NATIVE_UNARY[name]

    def wrapper(x, *args, out=None, **kwargs):
        if (
            isinstance(x, torch.Tensor)
            and x.device.type == "musa"
            and x.dtype == torch.float64
            and not args
            and not kwargs
        ):
            y = native_fn(x)
            if out is not None:
                out.copy_(y)
                return out
            return y
        return original(x, *args, out=out, **kwargs)

    wrapper.__name__ = getattr(original, "__name__", name)
    wrapper.__doc__ = getattr(original, "__doc__", None)
    wrapper.__wrapped__ = original
    return wrapper


def enable_double_transcendentals():
    """Install float64 ``exp``/``log``/``log1p`` on MUSA via mcc kernels.

    The original ``torch`` callables stay referenced and are used for every
    other dtype/device combination, so behaviour outside ``float64`` MUSA
    tensors is unchanged.  Returns the underlying native library.
    """
    import torch

    lib = load_native_backend()
    if lib is None:
        raise RuntimeError(f"MUSA backend library unavailable: {_LOAD_ERROR}")
    for name in ("exp", "log", "log1p", "expm1"):
        if name in _ORIGINALS:
            continue
        original = getattr(torch, name)
        _ORIGINALS[name] = original
        setattr(torch, name, _make_wrapper(name, original))
    return lib


def disable_double_transcendentals():
    """Restore the original ``torch`` transcendentals."""
    import torch

    for name, original in list(_ORIGINALS.items()):
        setattr(torch, name, original)
        del _ORIGINALS[name]


class _NativeSoftplusF64(torch.autograd.Function):
    """Autograd wrapper around the native f64 MUSA softplus kernel.

    The backward pass evaluates ``sigmoid(x) = 1 / (1 + e^-x)`` with the
    native double ``exp`` kernel plus device arithmetic, so gradients stay on
    the MUSA device and in float64.
    """

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _run_unary("schnetpack_musa_softplus_f64", x)

    @staticmethod
    def backward(ctx, grad_out):
        import torch

        (x,) = ctx.saved_tensors
        # ``native_exp`` is a genuine autograd.Function, so this backward is
        # itself differentiable and works for a normal library caller without
        # any global ``torch`` monkeypatch (no fixture dependency).
        sigmoid = 1.0 / (1.0 + native_exp(-x))
        return grad_out * sigmoid


def native_softplus(x):
    """Stable ``log(1 + e^x)`` for ``float64`` MUSA tensors via mcc kernels.

    muDNN has no float64 ``where``/``clamp``/``maximum`` either, so the
    production activation routes the double device case through this native
    device kernel instead of assembling the piecewise form on the device.
    """
    import torch

    return _NativeSoftplusF64.apply(_require_f64_musa(x, "softplus"))
