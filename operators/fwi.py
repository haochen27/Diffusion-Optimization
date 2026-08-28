"""Acoustic full-waveform inversion — ported from InverseBench
inverse_problems/acoustic.py, with the dask shot-parallelism replaced by a
serial loop (the cluster env has no distributed).

Pipeline x is the normalized velocity ((v - 3000 m/s) / 1000); the operator
unnormalizes to km/s, writes it into a Devito grid, and records shot
gathers from a Ricker source line: y = (B, nshots, T, nreceivers) float32.

The PDE solve is external C code (Devito JIT), so the operator is NOT
autograd-traceable (`autograd = False`): `vjp` runs the adjoint-state
method with the cotangent v as the adjoint source (the same devito
`solver.gradient` used for the FWI misfit gradient, which is linear in the
residual), chained through squared-slowness -> velocity -> pipeline units.
`jvp` is unsupported (lm/newton skip via the error). Requires
`pip install --user devito==4.8.12 'codepy>=2023.1,<2025' pytest`.
"""
import numpy as np
import torch

from .base import Operator, register_operator

_DEVITO = None


def _require_devito():
    global _DEVITO
    if _DEVITO is None:
        try:
            from devito import Function, configuration
            from examples.seismic import AcquisitionGeometry, Model, Receiver
            from examples.seismic.acoustic import AcousticWaveSolver
        except ImportError as e:
            raise ImportError(
                "FWI needs devito: pip install --user devito==4.8.12 "
                "'codepy>=2023.1,<2025' pytest") from e
        configuration['log-level'] = 'WARNING'
        _DEVITO = dict(Function=Function, Model=Model, Receiver=Receiver,
                       AcquisitionGeometry=AcquisitionGeometry,
                       AcousticWaveSolver=AcousticWaveSolver)
    return _DEVITO


@register_operator(name='fwi')
class AcousticFWI(Operator):
    noise_scale = 1.0
    x_range = None
    autograd = False
    cheap_forward = False

    def __init__(self, resolution=128, spacing=(20.0, 10.0), tn=1000.0,
                 f0=0.005, dt=1.0, nbl=80, nshots=16, nreceivers=129,
                 src_depth=1270.0, rec_depth=10.0, fs=True, bcs='damp',
                 space_order=4, unnorm_shift=3.0, unnorm_scale=1.0,
                 device='cpu'):
        super().__init__(device)
        dv = _require_devito()
        self.in_shape = (1, resolution, resolution)
        self.dt = dt
        self.fs = fs
        self.nshots = nshots
        self.nreceivers = nreceivers
        self.space_order = space_order
        self.unnorm_shift = unnorm_shift
        self.unnorm_scale = unnorm_scale

        vel_init = np.ones((resolution, resolution), dtype=np.float32)
        self.model = dv['Model'](vp=vel_init, origin=(0, 0),
                                 shape=(resolution, resolution),
                                 spacing=spacing, space_order=space_order,
                                 nbl=nbl, fs=fs, bcs=bcs, dt=dt)

        src_xy = np.empty((nshots, 2))
        src_xy[:, 0] = np.linspace(spacing[0], self.model.domain_size[0], num=nshots)
        src_xy[:, 1] = src_depth
        rec_xy = np.empty((nreceivers, 2))
        rec_xy[:, 0] = np.linspace(0, self.model.domain_size[0], num=nreceivers)
        rec_xy[:, 1] = rec_depth

        self.geometry_list = [
            dv['AcquisitionGeometry'](self.model, rec_xy, src_xy[i, :], 0.0, tn,
                                      f0=f0, src_type='Ricker')
            for i in range(nshots)]
        self.solver_list = [
            dv['AcousticWaveSolver'](self.model, g, space_order=space_order)
            for g in self.geometry_list]
        self.num_time_steps = self.geometry_list[0].time_axis.num

    def _set_vp(self, x_img):
        """Write one pipeline-space image (1, H, W) into the Devito grid;
        returns the (x, z) velocity array in km/s."""
        vel = ((x_img + self.unnorm_shift) * self.unnorm_scale)
        vel_np = vel.detach().cpu().numpy()[0].T  # (x, z)
        nbl = self.model.nbl
        z_start = 0 if self.fs else nbl
        self.model.vp.data[nbl:-nbl, z_start:-nbl] = vel_np
        return vel_np

    def __call__(self, x):
        out = np.empty((x.shape[0], self.nshots, self.num_time_steps,
                        self.nreceivers), dtype=np.float32)
        for b in range(x.shape[0]):
            self._set_vp(x[b])
            for i, solver in enumerate(self.solver_list):
                d = solver.forward(vp=self.model.vp, save=False, dt=self.dt)[0]
                out[b, i] = np.array(d.resample(self.dt).data)[:self.num_time_steps]
        y = torch.from_numpy(out).to(x.device)
        if torch.isnan(y).any():
            raise ValueError("FWI forward produced NaNs")
        return y

    def vjp(self, x, v):
        """J^T v by adjoint state: drive the adjoint wavefield with v as the
        receiver source (devito's misfit gradient is linear in the residual),
        then chain squared slowness m = vp^-2 -> vp -> pipeline units."""
        dv = _require_devito()
        v_np = v.detach().cpu().numpy()
        g_out = torch.zeros_like(x)
        nbl = self.model.nbl
        z_start = 0 if self.fs else nbl
        for b in range(x.shape[0]):
            vel_np = self._set_vp(x[b])
            g_m = np.zeros_like(vel_np)
            for i, (geom, solver) in enumerate(zip(self.geometry_list,
                                                   self.solver_list)):
                grad = dv['Function'](name='grad', grid=self.model.grid)
                residual = dv['Receiver'](name='rec', grid=self.model.grid,
                                          time_range=geom.time_axis,
                                          coordinates=geom.rec_positions)
                _, u0 = solver.forward(vp=self.model.vp, save=True)[0:2]
                n = min(residual.data.shape[0], v_np.shape[2])
                residual.data[:n] = v_np[b, i, :n]
                solver.gradient(rec=residual, u=u0, vp=self.model.vp, grad=grad)
                g_m += np.array(grad.data[:])[nbl:-nbl, z_start:-nbl]
            if np.isnan(g_m).any():
                raise ValueError("FWI adjoint produced NaNs")
            g_vel = -2.0 * g_m / vel_np ** 3          # d m / d vp chain
            g_out[b, 0] = torch.from_numpy(g_vel.T.copy()).to(x.device) \
                * self.unnorm_scale
        return g_out

    def jvp(self, x, v):
        raise NotImplementedError(
            "FWI: forward-mode is unavailable through the external PDE "
            "solver; use vjp-based solvers or eki")
