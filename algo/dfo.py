"""G8 — derivative-free optimization over a low-dimensional DCT basis
(A9 black-box: Nelder-Mead / Powell / simulated annealing).

Full-pixel DFO is infeasible (196k dims), so theta is the K x K lowest-
frequency 2D-DCT coefficients per channel (default 8x8x3 = 192 dims):
    x(theta) = clamp( IDCT2(zero_pad(theta)), 0, 1 )
theta is warm-started from the DCT of the backprojection. This is a
demonstration of the A9 technique — expect coarse, low-frequency
reconstructions, not competitive PSNR.
"""
import numpy as np
import scipy.fft
import scipy.optimize
import torch

from .base import Solver


class DFO(Solver):
    design = ('G8', 'Nelder-Mead / Powell / Simulated Annealing / Multi-Start',
                'A9 black-box', 'outer loop')
    smooth_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, num_coeffs=8, method='powell',
                 max_fevals=4000, sa_bound=3.0, num_restarts=1, restart_noise=0.5,
                 **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.K = num_coeffs
        assert method in ('powell', 'nelder-mead', 'dual_annealing')
        self.method = method
        self.max_fevals = max_fevals  # per restart
        self.sa_bound = sa_bound  # coefficient search box for dual_annealing
        self.num_restarts = num_restarts  # multi-start; best objective kept
        self.restart_noise = restart_noise  # perturbation in units of theta0 std

    def _theta_to_x(self, theta, shape):
        C, H, W = shape[1:]
        coeffs = np.zeros((C, H, W))
        coeffs[:, :self.K, :self.K] = theta.reshape(C, self.K, self.K)
        img = scipy.fft.idctn(coeffs, axes=(-2, -1), norm='ortho')
        x = torch.from_numpy(img).float()[None]
        return x.clamp(0.0, 1.0)

    def solve(self, y, x_init=None):
        x0 = self.default_init(y) if x_init is None else x_init
        shape = x0.shape
        coeffs0 = scipy.fft.dctn(x0[0].detach().cpu().numpy(), axes=(-2, -1), norm='ortho')
        theta0 = coeffs0[:, :self.K, :self.K].ravel().copy()
        self._n_eval = 0

        def f(theta):
            self._n_eval += 1
            with torch.no_grad():
                x = self._theta_to_x(theta, shape).to(y.device)
                u = self.objective(x, y).sum().item()
            if self.log_every and self._n_eval % (self.log_every * 10) == 0:
                self.history['iter'].append(self._n_eval)
                self.history['objective'].append(u)
            return u

        rng = np.random.default_rng(0)
        best_theta, best_f = None, float('inf')
        for i in range(max(1, self.num_restarts)):
            theta_i = theta0 if i == 0 else (
                theta0 + self.restart_noise * theta0.std() * rng.standard_normal(theta0.shape))
            if self.method == 'dual_annealing':
                bounds = [(-self.sa_bound, self.sa_bound)] * theta0.size
                res = scipy.optimize.dual_annealing(
                    f, bounds, x0=np.clip(theta_i, -self.sa_bound, self.sa_bound),
                    maxfun=self.max_fevals, seed=i)
            else:
                res = scipy.optimize.minimize(
                    f, theta_i, method=self.method,
                    options={'maxfev': self.max_fevals, 'xtol': 1e-6, 'ftol': 1e-9}
                    if self.method == 'powell' else {'maxfev': self.max_fevals})
            if res.fun < best_f:
                best_theta, best_f = res.x, res.fun
        return self._theta_to_x(best_theta, shape).to(y.device)
