"""EHT black-hole data fidelity — the weighted chi^2 of InverseBench
inverse_problems/blackhole.py `loss`, computed measurement-side.

z and y are view_as_real visibility stacks (B, m, 2) from
operators.BlackHoleImaging (last entry = total flux). The four terms:
  amp:  |vis| residuals over thermal sigmas               (weight w_amp)
  cp:   closure phases, angle-wrapped 2(1-cos)/sigma_cp^2 (weight w_cp)
  camp: log closure amplitudes                            (weight w_camp)
  flux: ((flux_z - flux_y)/2)^2                           (weight w_flux)
Closure sigmas are propagated from the MEASURED visibility magnitudes
(y-side), so they are constants of the optimization. Closure quantities
kill the station phases, which is why this cannot be a plain GaussianLS.
No prox, no `sigma` attribute (the noise model carries the sigmas).
"""
import torch

from .data_fidelity import DataFidelity


def _pick(vis, index, conj):
    """Gather visibilities along baselines, conjugating reversed ones."""
    v = vis[:, index]                      # (B, k, 3or4)
    return torch.where(conj.bool(), v.conj(), v)


class BlackHoleChi2(DataFidelity):
    has_prox = False

    def __init__(self, setup_path='checkpoints/blackhole/bh_setup.pt',
                 w_amp=0.0, w_cp=1.0, w_camp=1.0, w_flux=0.5):
        d = torch.load(setup_path, map_location='cpu', weights_only=True)
        # deliberately no `sigma` attribute: main.py's noise_scale rescale
        # loop must not touch this fidelity (the noise model owns the sigmas)
        self._sig = d['sigma'][:-1]        # per-visibility thermal sigmas
        self.cp_index = d['cp_index']
        self.cp_conj = d['cp_conjugate']
        self.camp_index = d['camp_index']
        self.camp_conj = d['camp_conjugate']
        self.w_amp, self.w_cp, self.w_camp, self.w_flux = w_amp, w_cp, w_camp, w_flux

    def _split(self, t):
        vis = torch.view_as_complex(t.contiguous().float())
        return vis[:, :-1], vis[:, -1].real     # visibilities, flux

    def _migrate(self, device):
        # index/sigma constants load on CPU; move them once to the compute device
        if self.cp_index.device != device:
            for name in ('_sig', 'cp_index', 'cp_conj', 'camp_index', 'camp_conj'):
                setattr(self, name, getattr(self, name).to(device))

    def _closures(self, vis):
        i123 = _pick(vis, self.cp_index, self.cp_conj[None])
        cp = torch.angle(i123.prod(dim=-1))
        j1234 = _pick(vis, self.camp_index, self.camp_conj[None]).abs()
        camp = (j1234[..., 0].log() + j1234[..., 1].log()
                - j1234[..., 2].log() - j1234[..., 3].log())
        return cp, i123.abs(), camp, j1234

    def value(self, z, y):
        self._migrate(z.device)
        vis_z, flux_z = self._split(z)
        vis_y, flux_y = self._split(y)
        sig = self._sig

        cp_z, _, camp_z, _ = self._closures(vis_z)
        cp_y, mag_y, camp_y, jmag_y = self._closures(vis_y)

        chi2_amp = ((vis_z.abs() - vis_y.abs()) / sig).pow(2).mean(dim=1)

        sig_cp = ((sig[self.cp_index] / mag_y).pow(2).sum(dim=-1)).sqrt()
        chi2_cp = 2.0 * ((1.0 - torch.cos(cp_y - cp_z)) / sig_cp.pow(2)).mean(dim=1)

        sig_camp = ((sig[self.camp_index] / jmag_y).pow(2).sum(dim=-1)).sqrt()
        chi2_camp = ((camp_z - camp_y) / sig_camp).pow(2).mean(dim=1)

        chi2_flux = ((flux_z - flux_y) / 2.0).pow(2)

        n_amp, n_cp, n_camp = sig.numel(), self.cp_index.shape[0], self.camp_index.shape[0]
        return 2.0 * (self.w_amp * n_amp * chi2_amp + self.w_cp * n_cp * chi2_cp
                      + self.w_camp * n_camp * chi2_camp + self.w_flux * chi2_flux)

    def grad(self, z, y):
        z_ = z.detach().requires_grad_(True)
        val = self.value(z_, y).sum()
        return torch.autograd.grad(val, z_)[0]
