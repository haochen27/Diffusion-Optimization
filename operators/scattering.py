"""Inverse scattering, linearized (Born) model — ported from InverseBench
inverse_problems/inverse_scatter.py.

Pipeline x is the normalized permittivity contrast ((eps - .5)/(2*.25));
the operator unnormalizes to f = (x+1)/2 in [0,1] and propagates the
contrast source f * conj(u_inc) to a ring of receivers through precomputed
Hankel-function Green's kernels:

    y[t, r] = dx dy * sum_p f_p conj(uinc[p, t]) G[p, r]

Complex measurements are returned as view_as_real float32 (B, T, R, 2) so
the Gaussian fidelity, noise seeding, and solvers stay real. The map is
LINEAR in f but AFFINE in pipeline x (f(0) = 1/2), captured by `bias`;
`adjoint` is the analytic conj-transpose of the linear part. The scipy
setup (hankel1 grids + one dblquad singularity fix) takes seconds; the
InverseBench SVD path (10-20 min) is deliberately not ported.
"""
import numpy as np
import torch
from scipy.integrate import dblquad
from scipy.special import hankel1

from .base import LinearOperator, register_operator


def _em_setup(Lx, Ly, Nx, Ny, wave, num_rec, num_trans, sensor_radius):
    """InverseBench construct_parameters / generate_em_functions, trimmed to
    the pieces the Born forward needs (uinc, sensor G; the domain Green's
    function of the nonlinear model is not used)."""
    dx, dy = Lx / Nx, Ly / Ny
    x = np.linspace(-Nx / 2, Nx / 2 - 1, Nx) * dx
    y = np.linspace(-Ny / 2, Ny / 2 - 1, Ny) * dy
    lam = dx * wave
    kb = 2 * np.pi / lam
    XPix, YPix = np.meshgrid(x, y)

    def hank(r):
        return 1j * 0.25 * hankel1(0, r)

    trans_ang = np.linspace(0, 359, num_trans) * np.pi / 180
    rec_ang = np.linspace(0, 359, num_rec) * np.pi / 180
    xt, yt = sensor_radius * np.cos(trans_ang), sensor_radius * np.sin(trans_ang)
    xr, yr = sensor_radius * np.cos(rec_ang), sensor_radius * np.sin(rec_ang)

    d_rp = np.sqrt((XPix[:, :, None] - xr[None, None, :]) ** 2
                   + (YPix[:, :, None] - yr[None, None, :]) ** 2)
    d_tp = np.sqrt((XPix[:, :, None] - xt[None, None, :]) ** 2
                   + (YPix[:, :, None] - yt[None, None, :]) ** 2)
    uinc = hank(kb * d_tp)                     # (Ny, Nx, T)
    sensor_g = (kb ** 2) * hank(kb * d_rp)     # (Ny, Nx, R)
    return uinc, sensor_g, dx, dy


@register_operator(name='inv_scatter')
class InverseScattering(LinearOperator):
    noise_scale = 1.0
    x_range = None

    def __init__(self, Lx=0.18, Ly=0.18, resolution=128, wave=6, num_rec=360,
                 num_trans=20, sensor_radius=1.6, unnorm_shift=1.0,
                 unnorm_scale=0.5, device='cpu'):
        super().__init__(device)
        self.in_shape = (1, resolution, resolution)
        self.unnorm_shift = unnorm_shift
        self.unnorm_scale = unnorm_scale
        uinc, sensor_g, self.dx, self.dy = _em_setup(
            Lx, Ly, resolution, resolution, wave, num_rec, num_trans,
            sensor_radius)
        P = resolution * resolution
        # flattened-pixel factors of the Born matrix (complex128)
        self._uinc_conj = torch.from_numpy(np.conj(uinc)).reshape(P, num_trans).to(self.device)
        self._G = torch.from_numpy(sensor_g).reshape(P, num_rec).to(self.device)
        self.bias = self(torch.zeros(1, *self.in_shape, device=self.device))

    def _born(self, f):
        """dx dy * sum_p f_p conj(uinc[p,t]) G[p,r] for real f (B, P)."""
        src = f.unsqueeze(-1).to(self._uinc_conj.dtype) * self._uinc_conj  # (B, P, T)
        return self.dx * self.dy * torch.matmul(src.transpose(1, 2), self._G)

    def __call__(self, x):
        f = (x.double() + self.unnorm_shift) * self.unnorm_scale
        y = self._born(f.flatten(1))                        # (B, T, R) complex128
        return torch.view_as_real(y).float()

    def adjoint(self, y):
        """Re(A^H u) of the linear part (x-scale folded in):
        (A^H u)_p = scale * dx dy * sum_{t,r} uinc[p,t] conj(G[p,r]) u[t,r]."""
        u = torch.view_as_complex(y.double().contiguous())  # (B, T, R)
        s = torch.matmul(u, self._G.conj().t())             # (B, T, P)
        z = torch.einsum('pt,btp->bp', self._uinc_conj.conj(), s)
        z = (self.unnorm_scale * self.dx * self.dy) * z.real
        return z.view(y.shape[0], *self.in_shape).float()
