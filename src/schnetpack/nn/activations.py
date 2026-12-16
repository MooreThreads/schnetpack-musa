import math
import torch


__all__ = ["shifted_softplus", "softplus_inverse", "ShiftedSoftplus"]


def _softplus(x: torch.Tensor) -> torch.Tensor:
    r"""Numerically stable softplus ``log(1 + e^x)``.

    Three regions keep the value faithful to
    :func:`torch.nn.functional.softplus` without ever overflowing:

    * ``x > 20``: the linear tail ``x + log1p(e^-x)`` (never exponentiates a
      large positive number),
    * ``0 <= x <= 20``: the definitional ``log(1 + e^x)`` (here the exponential
      is >= 1, so ``log1p`` offers no accuracy advantage),
    * ``x < 0``: ``log1p(e^x)``, which preserves the tiny magnitudes of the
      softplus output instead of rounding them away as ``1 + e^x`` would.

    Arguments are clamped per branch so no branch can overflow to ``inf`` (or
    produce a non-finite gradient) outside the region that selects it.
    """
    if x.device.type == "musa" and x.dtype == torch.float64:
        # muDNN implements neither the float64 unary transcendentals nor
        # float64 ``where``/``clamp``/``maximum``; use the native mcc kernel
        # (device math library, no host fallback, no precision downgrade).
        from schnetpack.nn._musa import native_softplus

        return native_softplus(x)
    threshold = 20.0
    tail = x + torch.log1p(torch.exp(-torch.clamp(x, min=threshold)))
    body = torch.log(1.0 + torch.exp(torch.clamp(x, max=threshold)))
    small = torch.log1p(torch.exp(torch.clamp(x, max=0.0)))
    return torch.where(x > threshold, tail, torch.where(x >= 0.0, body, small))


def shifted_softplus(x: torch.Tensor):
    r"""Compute shifted soft-plus activation function.

    .. math::
       y = \ln\left(1 + e^{-x}\right) - \ln(2)

    Args:
        x (torch.Tensor): input tensor.

    Returns:
        torch.Tensor: shifted soft-plus of input.

    """
    return _softplus(x) - math.log(2.0)


def softplus_inverse(x: torch.Tensor):
    """
    Inverse of the softplus function.

    Args:
        x (torch.Tensor): Input vector

    Returns:
        torch.Tensor: softplus inverse of input.
    """
    if x.device.type == "musa" and x.dtype == torch.float64:
        # muDNN has no float64 EXP/LOG: evaluate log(-expm1(-x)) with the
        # native device kernels instead of the unsupported muDNN unaries.
        from schnetpack.nn._musa import native_expm1, native_log

        return x + native_log(-native_expm1(-x))
    return x + (torch.log(-torch.expm1(-x)))


class ShiftedSoftplus(torch.nn.Module):
    """
    Shifted softplus activation function with learnable feature-wise parameters:
    f(x) = alpha/beta * (softplus(beta*x) - log(2))
    softplus(x) = log(exp(x) + 1)
    For beta -> 0  : f(x) -> 0.5*alpha*x
    For beta -> inf: f(x) -> max(0, alpha*x)

    With learnable parameters alpha and beta, the shifted softplus function can
    become equivalent to ReLU (if alpha is equal 1 and beta approaches infinity) or to
    the identity function (if alpha is equal 2 and beta is equal 0).
    """

    def __init__(
        self,
        initial_alpha: float = 1.0,
        initial_beta: float = 1.0,
        trainable: bool = False,
    ) -> None:
        """
        Args:
            initial_alpha: Initial "scale" alpha of the softplus function.
            initial_beta: Initial "temperature" beta of the softplus function.
            trainable: If True, alpha and beta are trained during optimization.
        """
        super(ShiftedSoftplus, self).__init__()
        initial_alpha = torch.tensor(initial_alpha)
        initial_beta = torch.tensor(initial_beta)

        if trainable:
            self.alpha = torch.nn.Parameter(
                initial_alpha.to(torch.float32).reshape(1).clone()
            )
            self.beta = torch.nn.Parameter(
                initial_beta.to(torch.float32).reshape(1).clone()
            )
        else:
            self.register_buffer("alpha", initial_alpha)
            self.register_buffer("beta", initial_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate activation function given the input features x.
        num_features: Dimensions of feature space.

        Args:
            x (FloatTensor [:, num_features]): Input features.

        Returns:
            y (FloatTensor [:, num_features]): Activated features.
        """
        beta = self.beta.to(dtype=x.dtype, device=x.device)
        alpha = self.alpha.to(dtype=x.dtype, device=x.device)
        # ``torch.where`` is not implemented for float64 on muDNN, so the
        # beta != 0 selection is expressed with arithmetic masks.  The mask is
        # exactly 0.0/1.0, so the selected branch is unchanged bit-for-bit.
        mask = (self.beta != 0).to(dtype=x.dtype)
        beta_safe = beta + (1.0 - mask)  # avoids 0/0 for the beta == 0 limit
        active = (_softplus(beta_safe * x) - math.log(2)) / beta_safe
        return alpha * (mask * active + (1.0 - mask) * 0.5 * x)
