"""G9 — DiffOps annealed diffusion posterior (A8 annealed posterior + B5
diffusion prior): the DAPS/DAPS++ design with a nested classical inner solver.

Loop (prior space u, pipeline space x = u*scale + shift from the pretrain
config's `space:` block; the legacy DDPM convention is scale=shift=0.5, i.e.
u in [-1,1] and x in [0,1]; science priors are identity):
  u_t ~ N(0, sigma_max^2)
  for each annealing sigma_t:
    u0hat = net(u_t, sigma_t)              if sigma_t >  sigma_bar   (1-NFE Tweedie)
          = Euler PF-ODE sigma_t -> 0      if sigma_t <= sigma_bar   (DAPS++ gate)
    x0y   = inner.solve(y, x_init=x0hat) on
              D(y, H(x)) + lam_t/2 ||x - x0hat||^2 + lam_r R(x),
            x0hat = u0hat*scale + shift,  lam_t = beta/(scale^2 sigma_t^2)
            (1/scale^2 = Jacobian of the range change of ||u - u0hat||^2)
    u_t   = (x0y - shift)/scale + sigma_{t+1} * eps
The last annealing sigma is ~0, so the final x0y is the reconstruction.

Any solver family plugs in as `inner` (gd/fista/cg/admm/mala/...): its
configured regularizer R rides along inside an Anchored wrapper (Zero => pure
diffusion prior, the comparison mode), and an inner sampler (mala) recovers
the original DAPS Langevin inner loop. Variants are settings: sigma_bar huge
=> classic DAPS (PF-ODE every step), sigma_bar 0 => all-Tweedie cheapest,
sde=true => stochastic denoising, diffusion.num_steps = ODE budget per step.
"""
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from functionals import Anchored
from models import load_pretrain
from utils.diffusion import DiffusionSampler
from utils.scheduler import Scheduler

from .base import IncompatibleSolverError, Solver
from .sampling import Sampler

PRETRAIN_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'pretrain'


class DiffOps(Solver):
    design = ('G9', 'DiffOps annealed diffusion posterior (nested inner solver)',
              'A8 annealed posterior', 'B5 diffusion prior')

    def __init__(self, forward_op, data_fidelity, inner=None, pretrain='ffhq256',
                 annealing=None, diffusion=None, sigma_bar=1.0, sde=False,
                 beta=1.0, num_candidates=1,
                 cand_band=(2.0, 30.0), inner_tail=None, tail_sigma=0.0,
                 clamp_anchor=True, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.pretrain = pretrain
        # clamp_anchor=False: hand the inner the raw denoiser output (overshoot
        # outside the box allowed, as in InverseBench DAPSppPoisson); the final
        # box projection still applies. True (default) since 906f7f2.
        self.clamp_anchor = clamp_anchor
        # prior-space -> pipeline-space affine: x = u * scale + shift, with an
        # optional pipeline box. Absent `space:` block = legacy [-1,1] -> [0,1]
        # DDPM convention; science priors are identity (datasets emit the
        # prior's trained normalized space).
        pre = OmegaConf.load(PRETRAIN_DIR / f'{pretrain}.yaml')
        space = OmegaConf.to_container(pre.space, resolve=True) if 'space' in pre else {}
        self._shift = float(space.get('shift', 0.5))
        self._scale = float(space.get('scale', 0.5))
        box = space.get('box', [0.0, 1.0] if not space else None)
        self._box = tuple(box) if box is not None else None
        self.sigma_bar = sigma_bar
        self.sde = sde
        self.beta = beta
        # proposal multiplicity in the mode-decision band (nonconvex operators:
        # each re-noise->denoise is a stochastic mode proposal; K>1 buys extra
        # proposals with K denoiser calls at the band levels only)
        self.num_candidates = num_candidates
        self.cand_band = tuple(cand_band)
        self.annealing = Scheduler(**OmegaConf.to_container(annealing, resolve=True))
        self.diffusion_cfg = OmegaConf.to_container(diffusion, resolve=True)
        # per-level PF-ODE integrator; 'solver' rides in the diffusion block but
        # is not a Scheduler kwarg. rk4 = 4 NFE/step (InverseBench DAPS++);
        # sde=true always integrates with euler (rk4 is ODE-only)
        self.diffusion_solver = self.diffusion_cfg.pop('solver', 'rk4')
        self.inner = instantiate(inner, forward_op=forward_op, data_fidelity=data_fidelity)
        # fold the inner's classical regularizer (Zero => pure prior) into the
        # anchor coupling; mu and anchor are re-pointed every annealing step
        self.inner.reg = Anchored(base=self.inner.reg, lam_r=self.inner.lam)
        self.inner.lam = 1.0
        # step_size configured null => this solver tracks 1/(L + lam_t)
        self._auto_step = getattr(self.inner, 'step_size', False) is None
        # optional second inner for sigma <= tail_sigma: on nonconvex operators
        # the mode is decided in a mid-sigma band and frozen below it, so an
        # escape-capable inner (dr) can hand off to a sharp refiner (gd/lm)
        # once escape no longer matters
        self.inner_tail = None
        self.tail_sigma = tail_sigma
        if inner_tail is not None:
            self.inner_tail = instantiate(inner_tail, forward_op=forward_op,
                                          data_fidelity=data_fidelity)
            self.inner_tail.reg = Anchored(base=self.inner_tail.reg,
                                           lam_r=self.inner_tail.lam)
            self.inner_tail.lam = 1.0
        self._net = None
        self.extras = {}

    def check_compat(self):
        self.inner.check_compat()
        if self.inner_tail is not None:
            self.inner_tail.check_compat()
        pre = OmegaConf.load(PRETRAIN_DIR / f'{self.pretrain}.yaml')
        shape = getattr(self.op, 'in_shape', (3, 256, 256))
        if shape[-1] != pre.model.img_resolution:
            raise IncompatibleSolverError(
                f"DiffOps pretrain {self.pretrain} is {pre.model.img_resolution}px; "
                f"operator expects {shape[-1]}px")
        if shape[0] != pre.model.img_channels:
            raise IncompatibleSolverError(
                f"DiffOps pretrain {self.pretrain} has {pre.model.img_channels} "
                f"channels; operator expects {shape[0]}")

    def _load_net(self, device):
        if self._net is None:
            cfg = OmegaConf.load(PRETRAIN_DIR / f'{self.pretrain}.yaml')
            self._net = load_pretrain(cfg, device=device)
        return self._net

    def _denoise(self, net, ut, sigma):
        """u0hat in prior space; DAPS++ sigma_bar gate."""
        with torch.no_grad():
            if sigma > self.sigma_bar:
                self._nfe += 1
                return net(ut, torch.as_tensor(sigma, device=ut.device))
            sched = Scheduler(**self.diffusion_cfg, sigma_max=sigma)
            solver = 'euler' if self.sde else self.diffusion_solver
            self._nfe += sched.num_steps * (4 if solver == 'rk4' else 1)
            return DiffusionSampler(sched, solver=solver).sample(net, ut, SDE=self.sde)

    def _set_inner_step(self, L_data, lam_t):
        """Keep a null-configured inner step size stable as the anchor
        stiffens: prox-type inners only see the data term's curvature, smooth
        ones see L_data + lam_t, samplers additionally scale with dimension."""
        if not self._auto_step or L_data is None:
            return  # user-fixed step, or nonlinear H (backtracking paths)
        if isinstance(self.inner, Sampler):
            self.inner.step_size = 1.0 / ((L_data + lam_t) * self._dim ** (1 / 3))
        elif self.inner.prox_regularizer_only:
            self.inner.step_size = 1.0 / L_data
        else:
            self.inner.step_size = 1.0 / (L_data + lam_t)

    def _level(self, y, ut, sigma, net, L_data):
        """One anneal level: denoise -> anchored inner solve.
        Returns (x0y, lam_t)."""
        u0hat = self._denoise(net, ut, sigma)
        # clamp the prior->pipeline conversion (when the space has a box):
        # denoiser overshoot outside it would start the inner where saturating
        # operators (hdr) have zero gradient, stranding unconstrained inners
        anchor = u0hat * self._scale + self._shift
        if self._box is not None and self.clamp_anchor:
            anchor = anchor.clamp(*self._box)
        # 1/scale^2 is the Jacobian of the prior->pipeline range change of
        # ||u - u0hat||^2 / (2 sigma^2)  (= 4 for the [-1,1] -> [0,1] map)
        lam_t = self.beta / (self._scale ** 2 * sigma ** 2)
        inn = (self.inner_tail if (self.inner_tail is not None
                                   and sigma <= self.tail_sigma) else self.inner)
        inn.reg.anchor = anchor
        inn.reg.mu = lam_t
        inn.sigma_t = float(sigma)   # anneal noise level, for sigma-aware inner rules
        if inn is self.inner:
            self._set_inner_step(L_data, lam_t)
        return inn.solve(y, x_init=anchor), lam_t

    def solve(self, y, x_init=None):
        """x_init is accepted but ignored: the anneal starts from pure noise
        at sigma_max, which annihilates any warm start."""
        net = self._load_net(y.device)
        self._nfe = 0
        ut = torch.randn(y.shape[0], net.img_channels, net.img_resolution,
                         net.img_resolution, device=y.device) * self.annealing.sigma_max
        self._dim = float(ut[0].numel())
        # only auto-stepped inners need the data Lipschitz constant; skipping
        # it otherwise keeps derivative-free inners (eki) on a pure
        # forward-eval path — no adjoint/vjp anywhere in the data step
        L_data = self.inner.estimate_lipschitz(y) if self._auto_step else None
        x0y = None
        for step in range(self.annealing.num_steps):
            sigma = float(self.annealing.sigma_steps[step])
            # proposal multiplicity: inside the mode-decision band, spend K
            # denoiser calls on K independent re-noise->denoise->solve
            # candidates and keep, per sample, the one with the best data fit.
            # Misfit selection is valid only among denoiser-produced
            # candidates (all prior-consistent); the re-noise draw is the
            # mode proposal.
            K = self.num_candidates if (x0y is not None and
                                        self.cand_band[0] <= sigma <= self.cand_band[1]) else 1
            best = None
            for k in range(K):
                utk = ut if k == 0 else ((x0y - self._shift) / self._scale
                                         + sigma * torch.randn_like(ut))
                xk, lam_t = self._level(y, utk, sigma, net, L_data)
                if K == 1:
                    best = (xk, lam_t)
                    break
                with torch.no_grad():
                    xc = xk.clamp(*self._box) if self._box is not None else xk
                    mis = (self.op(xc) - y).pow(2).flatten(1).mean(-1)
                if best is None:
                    best = (xk, lam_t, mis)
                else:
                    better = (mis < best[2]).view(-1, 1, 1, 1)
                    best = (torch.where(better, xk, best[0]), lam_t,
                            torch.minimum(mis, best[2]))
            x0y = best[0]
            sigma_next = float(self.annealing.sigma_steps[step + 1])
            ut = ((x0y - self._shift) / self._scale
                  + sigma_next * torch.randn_like(ut))
            self.log_iter(step, x0y, y, sigma=sigma, lam=best[1])
        self.extras['nfe'] = self._nfe
        return self.project(x0y)
