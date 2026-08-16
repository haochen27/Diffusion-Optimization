"""Operator base classes and registry.

Conventions: images are (B, 3, H, W) float32 in [0, 1]. Operators map image
space to measurement space; measurement noise lives in `operators.noise`, and
likelihoods live in `functionals.data_fidelity` (unlike DAPS++, where both
were folded into the operator).
"""
from abc import ABC, abstractmethod
import warnings

import torch

__OPERATOR__ = {}


def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            if __OPERATOR__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __OPERATOR__[name] = cls
        cls.name = name
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class Operator(ABC):
    is_linear = False
    fft_diagonalizable = False  # True => H = F^-1 diag(m) F (circular convolution)
    # config sigma is quoted on [-1,1]-range signals for image-domain
    # operators; noise_scale maps it to this repo's [0,1] pipeline
    # (effective std = sigma * noise_scale). Override to 1.0 when the
    # measurement lives on a [0,1]-referenced scale already.
    noise_scale = 0.5

    def __init__(self, device='cpu'):
        self.device = torch.device(device)

    @abstractmethod
    def __call__(self, x):
        """Apply the (noiseless) forward map H(x), x in [0, 1]."""

    def vjp(self, x, v):
        """J(x)^T v via autograd. Exact for any differentiable H."""
        x_ = x.detach().requires_grad_(True)
        out = self(x_)
        return torch.autograd.grad(out, x_, grad_outputs=v)[0]

    def jvp(self, x, v):
        """J(x) v via forward-mode autograd (for Gauss-Newton / LM)."""
        _, jv = torch.func.jvp(lambda t: self(t), (x.detach(),), (v,))
        return jv


class LinearOperator(Operator):
    is_linear = True
    # image-space shape (C, H, W); required by the default (vjp-based) adjoint
    in_shape = None

    def adjoint(self, y):
        """H^T y. Default: vjp at zeros (Jacobian of a linear map is constant).
        Subclasses override with analytic versions where cheap."""
        x0 = torch.zeros((y.shape[0], *self.in_shape), device=y.device, dtype=y.dtype)
        return self.vjp(x0, y)

    def gram(self, x):
        """H^T H x."""
        return self.adjoint(self(x))

    def kernel_fft(self):
        """Forward frequency multiplier m with H x = IFFT2(m * FFT2(x)).
        Only for fft_diagonalizable operators."""
        raise NotImplementedError(f"{type(self).__name__} is not FFT-diagonalizable")
