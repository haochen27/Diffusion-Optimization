"""G9 — posterior sampling designs (A8 sampling + B5 prior): random-walk
Metropolis-Hastings, MALA, HMC, and SMC in one family.

Target p(x|y) ~ exp(-U(x)), U = D(y,H(x)) + lam*R(x). The single-chain
samplers share the same skeleton — propose, MH accept/reject, adapt the step
during burn-in, collect thinned samples — and differ only in the proposal
design:

  MH    x' = x + s*xi                    gradient-free (any operator/fidelity/
                                         regularizer); target_accept ~0.234
  MALA  num_leapfrog=1 leapfrog step  =  x - eta*grad U + sqrt(2 eta)*xi with
                                         MH correction; target_accept ~0.55
  HMC   MALA with num_leapfrog>1         long Hamiltonian moves, one grad per
                                         leapfrog step; target_accept ~0.65

SMC instead moves a population of particles along a tempering ladder
beta_t: 0 -> 1 (reweight, resample when the effective sample size drops,
then tempered MALA moves) — the design for multimodal posteriors.

Each returns the posterior mean; the pixelwise std is stored in solver.extras
(groundwork for uncertainty maps alongside future diffusion samplers).
"""
import math

import torch

from .base import Solver


class Sampler(Solver):
    """Shared MCMC loop; subclasses define _init_step and _propose."""

    def __init__(self, forward_op, data_fidelity, step_size=None, num_burnin=500,
                 thin=5, target_accept=0.5, adapt_every=25, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.step_size = step_size  # None => subclass default via _init_step
        self.num_burnin = num_burnin
        self.thin = thin
        self.target_accept = target_accept
        self.adapt_every = adapt_every
        self.extras = {}

    def _init_step(self, x, y):
        raise NotImplementedError

    def _propose(self, x, y, U, step):
        """Return (x_prop, U_prop, log_alpha)."""
        raise NotImplementedError

    def _after_step(self, accepted):
        """Hook for subclasses caching per-state quantities (e.g. gradients)."""

    def solve(self, y, x_init=None):
        self._g = None  # MALA's cached gradient must not leak across solve() calls
        x = self.default_init(y) if x_init is None else x_init.clone()
        step = self.step_size if self.step_size is not None else self._init_step(x, y)
        U = self.objective(x, y).sum()
        n_acc = 0
        acc_window = []
        mean = torch.zeros_like(x)
        sq = torch.zeros_like(x)
        n_samples = 0
        for k in range(self.num_iters):
            x_prop, U_prop, log_alpha = self._propose(x, y, U, step)
            accepted = bool(torch.log(torch.rand(1, device=x.device)) < log_alpha)
            if accepted:
                x, U = x_prop, U_prop
                n_acc += 1
            acc_window.append(float(accepted))
            self._after_step(accepted)
            if k < self.num_burnin:
                if (k + 1) % self.adapt_every == 0:
                    rate = sum(acc_window[-self.adapt_every:]) / self.adapt_every
                    step *= 1.5 if rate > self.target_accept else 0.6
            elif (k - self.num_burnin) % self.thin == 0:
                n_samples += 1
                mean += x
                sq += x ** 2
            self.log_iter(k, x, y, accept_rate=n_acc / (k + 1), step_size=step)
        self.extras['accept_rate'] = n_acc / max(1, self.num_iters)
        if n_samples == 0:
            return self.project(x)
        mean /= n_samples
        var = (sq / n_samples - mean ** 2).clamp(min=0.0)
        self.extras['posterior_std'] = var.sqrt().cpu()
        return self.project(mean)


class MH(Sampler):
    """Random-walk Metropolis-Hastings: symmetric Gaussian proposal, so the
    accept ratio needs only objective values — slow mixing in high dimension
    (a teaching baseline), but nothing has to be smooth."""
    design = ('G9', 'Metropolis-Hastings (random walk)', 'A8 sampling', 'B5 prior')

    def __init__(self, forward_op, data_fidelity, target_accept=0.234, **kwargs):
        super().__init__(forward_op, data_fidelity, target_accept=target_accept, **kwargs)

    def _init_step(self, x, y):
        return 1e-3  # proposal std in pixel units; adapted during burn-in

    def _propose(self, x, y, U, step):
        x_prop = x + step * torch.randn_like(x)
        U_prop = self.objective(x_prop, y).sum()
        return x_prop, U_prop, U - U_prop


class MALA(Sampler):
    """Langevin / Hamiltonian proposal: num_leapfrog leapfrog steps of size
    h = sqrt(2 eta) with a fresh momentum, accepted on the Hamiltonian error.
    num_leapfrog=1 is exactly MALA (the one-step Hamiltonian ratio equals the
    Langevin q-ratio); larger values give HMC."""
    design = ('G9', 'MALA (num_leapfrog=1) / HMC', 'A8 gradient sampling', 'B5 prior')
    smooth_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, target_accept=0.55,
                 num_leapfrog=1, **kwargs):
        super().__init__(forward_op, data_fidelity, target_accept=target_accept, **kwargs)
        self.num_leapfrog = num_leapfrog
        self._g = None       # grad at the current state
        self._g_prop = None  # grad at the last proposal

    def _init_step(self, x, y):
        L = self.estimate_lipschitz(y)
        return 1.0 / (L * x.numel() ** (1 / 3)) if L else 1e-6

    def _propose(self, x, y, U, step):
        if self._g is None:
            self._g = self.grad_smooth(x, y)
        h = math.sqrt(2 * step)
        m = torch.randn_like(x)
        K0 = 0.5 * (m ** 2).sum()
        m_half = m - 0.5 * h * self._g
        x_prop = x + h * m_half
        g = self.grad_smooth(x_prop, y)
        for _ in range(self.num_leapfrog - 1):
            m_half = m_half - h * g
            x_prop = x_prop + h * m_half
            g = self.grad_smooth(x_prop, y)
        m_prop = m_half - 0.5 * h * g
        U_prop = self.objective(x_prop, y).sum()
        self._g_prop = g
        return x_prop, U_prop, (U - U_prop) + (K0 - 0.5 * (m_prop ** 2).sum())

    def _after_step(self, accepted):
        if accepted:
            self._g = self._g_prop


class SMC(Solver):
    """Sequential Monte Carlo with tempering: num_particles particles (the
    batch dimension, so every op/fidelity call is vectorized) start from a
    noise-perturbed backprojection, and each of num_iters stages raises
    beta_t = (t/T)^2, reweights by exp(-dbeta*U), resamples systematically
    when ESS < ess_frac*N, and applies moves_per_temp tempered MALA moves.
    Returns the weighted particle mean; particle std goes to extras."""
    design = ('G9', 'Sequential Monte Carlo (tempering ladder)',
                'A8 tempered sampling', 'B5 prior')
    smooth_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, num_particles=8, moves_per_temp=5,
                 step_size=None, init_noise=0.1, ess_frac=0.5, target_accept=0.55,
                 **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.num_particles = num_particles
        self.moves_per_temp = moves_per_temp
        self.step_size = step_size  # None => 1/(L d^(1/3)); adapted per stage
        self.init_noise = init_noise
        self.ess_frac = ess_frac
        self.target_accept = target_accept
        self.extras = {}

    def _resample(self, X, U, logw):
        n = self.num_particles
        w = torch.softmax(logw, 0)
        cum = torch.cumsum(w, 0)
        pts = (torch.rand(1, device=X.device) + torch.arange(n, device=X.device)) / n
        idx = torch.searchsorted(cum, pts).clamp(max=n - 1)
        return X[idx], U[idx], torch.zeros_like(logw)

    def _mala_moves(self, X, U, y, beta, eta):
        g = beta * self.grad_smooth(X, y)
        n_acc = 0
        for _ in range(self.moves_per_temp):
            xi = torch.randn_like(X)
            prop = X - eta * g + math.sqrt(2 * eta) * xi
            U_prop = self.objective(prop, y)
            g_prop = beta * self.grad_smooth(prop, y)
            fwd = prop - (X - eta * g)
            bwd = X - (prop - eta * g_prop)
            log_q = ((fwd ** 2).flatten(1).sum(-1) - (bwd ** 2).flatten(1).sum(-1)) / (4 * eta)
            log_alpha = beta * (U - U_prop) + log_q
            acc = torch.log(torch.rand_like(log_alpha)) < log_alpha
            m = acc.view(-1, 1, 1, 1)
            X = torch.where(m, prop, X)
            U = torch.where(acc, U_prop, U)
            g = torch.where(m, g_prop, g)
            n_acc += acc.float().mean().item()
        return X, U, n_acc / self.moves_per_temp

    def solve(self, y, x_init=None):
        n, T = self.num_particles, self.num_iters
        x0 = self.default_init(y) if x_init is None else x_init.clone()
        X = x0.repeat(n, 1, 1, 1)
        X = (X + self.init_noise * torch.randn_like(X)).clamp(0.0, 1.0)
        U = self.objective(X, y)  # (n,)
        logw = torch.zeros(n, device=X.device)
        eta = self.step_size
        if eta is None:
            L = self.estimate_lipschitz(y)
            eta = 1.0 / (L * x0.numel() ** (1 / 3)) if L else 1e-6
        beta_prev = 0.0
        for t in range(1, T + 1):
            beta = (t / T) ** 2
            logw = logw - (beta - beta_prev) * U
            ess = torch.exp(2 * torch.logsumexp(logw, 0) - torch.logsumexp(2 * logw, 0))
            if ess < self.ess_frac * n:
                X, U, logw = self._resample(X, U, logw)
            X, U, rate = self._mala_moves(X, U, y, beta, eta)
            eta *= 1.5 if rate > self.target_accept else 0.6
            beta_prev = beta
            self.log_iter(t - 1, X, y, beta=beta, ess=ess.item(),
                          accept_rate=rate, step_size=eta)
        w = torch.softmax(logw, 0).view(-1, 1, 1, 1)
        mean = (w * X).sum(0, keepdim=True)
        var = (w * (X - mean) ** 2).sum(0, keepdim=True)
        self.extras['posterior_std'] = var.sqrt().cpu()
        self.extras['ess'] = ess.item()
        return self.project(mean)
