"""Rectified-flow prior wrapped as a `net(x, sigma) -> x0hat` denoiser.

The backbone is the vendored score_sde NCSN++ (models/ncsnpp) predicting the
flow velocity v(x_t, t) on the linear path X_t = t*x0 + (1-t)*eps
(t=0 noise, t=1 data, images in [-1, 1]). Bridge to the VE convention
u = x0 + sigma*eps used by the samplers and diffops:

    t = 1 / (1 + sigma),   x_t = t * u,
    x0hat = x_t + (1 - t) * v(x_t, t*999)

(the network takes t*999 as its time input; its scale_by_sigma division is
internal to the checkpoint's parameterization).
"""
from types import SimpleNamespace

import torch

from .ncsnpp import NCSNpp


class RectifiedFlowPrecond(torch.nn.Module):
    def __init__(self, img_resolution=256, img_channels=3,
                 sigma_min=0.01, sigma_max=100.0,
                 nf=128, ch_mult=(1, 1, 2, 2, 2, 2, 2), num_res_blocks=2,
                 attn_resolutions=(16,), dropout=0.0, fourier_scale=16,
                 model_sigma_min=0.01, model_sigma_max=378.0, num_scales=2000):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.sigma_min = sigma_min      # sampling range (VE sigma)
        self.sigma_max = sigma_max
        config = SimpleNamespace(
            model=SimpleNamespace(
                nf=nf, ch_mult=list(ch_mult), num_res_blocks=num_res_blocks,
                attn_resolutions=list(attn_resolutions), dropout=dropout,
                resamp_with_conv=True, conditional=True,
                fir=True, fir_kernel=[1, 3, 3, 1], skip_rescale=True,
                resblock_type='biggan', progressive='output_skip',
                progressive_input='input_skip', progressive_combine='sum',
                embedding_type='fourier', fourier_scale=fourier_scale,
                init_scale=0.0, nonlinearity='swish',
                normalization='GroupNorm', num_classes=None,
                scale_by_sigma=True, sigma_min=model_sigma_min,
                sigma_max=model_sigma_max, num_scales=num_scales),
            data=SimpleNamespace(image_size=img_resolution,
                                 num_channels=img_channels, centered=True),
            training=SimpleNamespace(continuous=False, sde='rectified_flow'),
        )
        self.model = NCSNpp(config)

    def forward(self, x, sigma, class_labels=None, force_fp32=False):
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device)
        sigma = sigma.reshape(-1, 1, 1, 1)
        if sigma.shape[0] == 1:
            sigma = sigma.expand(x.shape[0], 1, 1, 1)
        t = (1.0 / (1.0 + sigma)).clamp(min=1e-3)
        x_t = t * x
        v = self.model(x_t, t.flatten() * 999.0)
        return x_t + (1.0 - t) * v
