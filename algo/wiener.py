"""G1 — one-shot Wiener / Tikhonov filter in the Fourier domain (A1 spectral solve + B1 quadratic).

x = IFFT2( conj(m) * FFT2(y) / (|m|^2 + lam * sigma^2 * l_hat) )
where m is the operator's forward frequency multiplier and l_hat are the
eigenvalues of L^T L (1 for identity Tikhonov, the periodic Laplacian symbol
for gradient Tikhonov). Only for FFT-diagonalizable operators (circular blurs).

filter='tsvd' gives truncated spectral filtering (TSVD) instead: modes with |m| < tsvd_tau * max|m| are zeroed and the rest inverted
exactly (B0 truncation regularization; lam is ignored).
"""
import torch

from .base import IncompatibleSolverError, Solver


class Wiener(Solver):
    design = ('G1', 'Wiener / Tikhonov filter (filter=tsvd = truncated spectral)',
                'A1 spectral', 'B1 quadratic / B0 truncation')
    requires_linear = True
    requires_fft_diagonalizable = True
    supported_fidelities = {'GaussianLS'}

    def __init__(self, forward_op, data_fidelity, eps=1e-8, filter='tikhonov',
                 tsvd_tau=0.2, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.eps = eps
        assert filter in ('tikhonov', 'tsvd')
        self.filter = filter
        self.tsvd_tau = tsvd_tau

    def check_compat(self):
        super().check_compat()
        reg = self.reg.base if type(self.reg).__name__ == 'Anchored' else self.reg
        if self.lam > 0 and type(reg).__name__ not in ('Zero', 'Tikhonov'):
            raise IncompatibleSolverError(
                f"Wiener needs a quadratic regularizer (Zero/Tikhonov, possibly "
                f"Anchored); got {type(reg).__name__}")

    def solve(self, y, x_init=None):
        m = self.op.kernel_fft()  # (H, W) complex
        H, W = m.shape
        if self.filter == 'tsvd':
            a = m.abs()
            keep = (a >= self.tsvd_tau * a.max()).to(y.dtype)
            x_hat = torch.conj(m) * torch.fft.fft2(y) / (a ** 2).clamp(min=self.eps)
            x = torch.fft.ifft2(x_hat * keep).real
            self.log_iter(self.num_iters - 1, x, y)
            return self.project(x)
        # anchored regularizers solve exactly too: the mu/2||x-a||^2 term adds
        # sigma^2*lam*mu to the denominator and its FFT'd anchor to the numerator
        reg, lam_q, mu, anchor = self.reg, self.lam, 0.0, None
        if type(self.reg).__name__ == 'Anchored':
            mu = self.lam * self.reg.mu
            anchor = self.reg.anchor
            reg, lam_q = self.reg.base, self.lam * self.reg.lam_r
        s2 = self.fid.sigma ** 2
        if lam_q > 0 and getattr(reg, 'mode', 'identity') == 'gradient':
            u = torch.arange(H, device=y.device)
            v = torch.arange(W, device=y.device)
            l_hat = (4 * torch.sin(torch.pi * u / H) ** 2)[:, None] \
                + (4 * torch.sin(torch.pi * v / W) ** 2)[None, :]
        else:
            l_hat = torch.ones(H, W, device=y.device)
        num = torch.conj(m) * torch.fft.fft2(y)
        if mu and anchor is not None:
            num = num + s2 * mu * torch.fft.fft2(anchor)
        denom = m.abs() ** 2 + s2 * (lam_q * l_hat + mu) + self.eps
        x = torch.fft.ifft2(num / denom).real
        self.log_iter(self.num_iters - 1, x, y)
        return self.project(x)
