"""Solver base class.

Every solver minimizes U(x) = D(y, H(x)) + lam * R(x) (+ hard constraint),
taking forward_op + data_fidelity + regularizer from the config. Compatibility
requirements (linearity, fidelity type, ...) are declared as class attributes
and enforced by check_compat(), so main.py can skip invalid pairs cleanly.

Solvers are organized by design. Each class declares
    design = (group, method, data technique A, regularizer technique B)
which main.py logs at startup. The groups name the solver families:
G1 linear-quadratic, G2 smooth nonlinear, G3 constrained smooth, G4 nonsmooth
regularized (proximal), G5 operator splitting, G6 Poisson / count data,
G7 robust fitting, G8 derivative-free / global, G9 posterior sampling.
The A code names how the data term D(y, H(x)) is engaged: A1 direct/spectral
solve, A2 Krylov solve, A3 gradient step, A4 Newton-type linearization,
A5 EM multiplicative update, A6 reweighting / surrogate, A7 data prox or
projection, A8 likelihood sampling, A9 black-box evaluation. The B code names
how R(x) and constraints enter: B0 early stopping, B1 quadratic fold-in,
B2 proximal shrinkage, B3 projection, B4 split / dual variable, B5 sampling
prior. Variants of one design are settings on its class, not new files.
"""
from abc import ABC, abstractmethod
from collections import defaultdict

import torch

from functionals.regularizers import Zero
from operators.base import LinearOperator
from utils.linops import power_iteration


class IncompatibleSolverError(Exception):
    pass


class Solver(ABC):
    # design slot: (group, method, A data-term technique, B regularizer technique)
    design = None
    requires_linear = False
    requires_fft_diagonalizable = False
    requires_nonneg_operator = False
    supported_fidelities = None       # e.g. {'PoissonNLL'}; None = any
    smooth_regularizer_only = False   # solver uses reg.grad
    prox_regularizer_only = False     # solver uses reg.prox

    def __init__(self, forward_op, data_fidelity, regularizer=None, constraint='none',
                 lam=0.0, num_iters=200, log_every=10, init='default', **kwargs):
        assert constraint in ('none', 'nonneg', 'box')
        # 'default' = backprojection / flat gray; 'spectral' / 'hio' use the
        # operator's initializer hook when it has one (phase retrieval);
        # 'auto' = hio if available, else default
        assert init in ('default', 'auto', 'hio', 'spectral')
        self.init = init
        self.op = forward_op
        self.fid = data_fidelity
        self.reg = regularizer if regularizer is not None else Zero()
        self.constraint = constraint
        self.lam = lam
        self.num_iters = num_iters
        self.log_every = log_every
        self.history = defaultdict(list)

    # ---- compatibility ----------------------------------------------------
    def check_compat(self):
        name = type(self).__name__
        if self.requires_linear and not self.op.is_linear:
            raise IncompatibleSolverError(
                f"{name} requires a linear operator; {self.op.name} is nonlinear")
        if self.requires_fft_diagonalizable and not self.op.fft_diagonalizable:
            raise IncompatibleSolverError(
                f"{name} requires an FFT-diagonalizable operator "
                f"(circular-padding blur); got {self.op.name}")
        if self.requires_nonneg_operator and getattr(self.op, 'has_negative_weights', False):
            raise IncompatibleSolverError(
                f"{name} requires a nonnegative operator; {self.op.name} has "
                f"negative kernel weights")
        fid_name = type(self.fid).__name__
        if self.supported_fidelities is not None and fid_name not in self.supported_fidelities:
            raise IncompatibleSolverError(
                f"{name} supports {sorted(self.supported_fidelities)}; got {fid_name}")
        if self.smooth_regularizer_only and self.lam > 0 and not self.reg.is_smooth:
            raise IncompatibleSolverError(
                f"{name} needs a smooth regularizer; {type(self.reg).__name__} is not")
        if self.prox_regularizer_only and self.lam > 0 and not self.reg.has_prox:
            raise IncompatibleSolverError(
                f"{name} needs a prox-capable regularizer; {type(self.reg).__name__} has none")

    # ---- shared pieces ----------------------------------------------------
    def project(self, x):
        if self.constraint == 'nonneg':
            return x.clamp(min=0.0)
        if self.constraint == 'box':
            # box = the operator's pipeline range; unconstrained science
            # fields (x_range None) make it a no-op so algorithm configs
            # keep their shared 'box' default
            rng = getattr(self.op, 'x_range', (0.0, 1.0))
            return x if rng is None else x.clamp(*rng)
        return x

    def objective(self, x, y):
        u = self.fid.value(self.op(x), y)
        if self.lam:
            u = u + self.lam * self.reg.value(x)
        return u

    def grad_smooth(self, x, y):
        """Gradient of the smooth part D(y, H(x)) + lam * R(x)."""
        g = self.fid.grad_x(self.op, x, y)
        if self.lam and self.reg.is_smooth:
            g = g + self.lam * self.reg.grad(x)
        return g

    def default_init(self, y):
        """Initial iterate per the init option: an operator initializer hook
        (spectral / HIO) when requested and available, else normalized
        backprojection H^T y / H^T 1 for linear ops, else flat gray."""
        if self.init == 'spectral' and hasattr(self.op, 'spectral_init'):
            return self.op.spectral_init(y)
        if self.init in ('hio', 'auto') and hasattr(self.op, 'hio_init'):
            return self.op.hio_init(y)
        rng = getattr(self.op, 'x_range', (0.0, 1.0))
        if isinstance(self.op, LinearOperator):
            bp = self.op.adjoint_data(y)
            if rng is None:
                # unconstrained science fields: plain backprojection — the
                # row-sum normalization below explodes for oscillatory
                # operators (H^T 1 ~ 0, e.g. masked k-space) with no box
                # to catch it
                return bp
            norm = self.op.adjoint(torch.ones_like(y))
            return (bp / norm.clamp(min=1e-6)).clamp(*rng)
        shape = (y.shape[0], *getattr(self.op, 'in_shape', (3, 256, 256)))
        fill = 0.5 * (rng[0] + rng[1]) if rng is not None else 0.0
        return torch.full(shape, fill, device=y.device, dtype=y.dtype)

    def estimate_lipschitz(self, y):
        """Lipschitz constant of grad D for GaussianLS + linear H; None otherwise."""
        if isinstance(self.op, LinearOperator) and type(self.fid).__name__ == 'GaussianLS':
            shape = (1, *self.op.in_shape)
            L = power_iteration(self.op.gram, shape, device=y.device)
            # 1.1 safety margin: power iteration converges from below on the
            # near-flat blur spectrum
            return 1.1 * L / self.fid.sigma ** 2
        return None

    def log_iter(self, k, x, y, **extra):
        if self.log_every and (k % self.log_every == 0 or k == self.num_iters - 1):
            with torch.no_grad():
                self.history['iter'].append(k)
                self.history['objective'].append(self.objective(x, y).sum().item())
                self.history['data_misfit'].append(self.fid.value(self.op(x), y).sum().item())
                for key, v in extra.items():
                    self.history[key].append(v)

    @abstractmethod
    def solve(self, y, x_init=None):
        """Return the reconstruction for measurement y (B=1 image tensor)."""
