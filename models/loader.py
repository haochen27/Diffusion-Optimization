"""Pretrained diffusion-prior loader.

A pretrain config (configs/pretrain/*.yaml) pairs a model architecture
(`model._target_` + kwargs, instantiated by Hydra) with a checkpoint path
(`ckpt`). Checkpoints are plain torch.save archives whose state dict sits
under 'ema' (EDM training), 'net', or 'state_dict' (PyTorch Lightning, with
an 'edm_preconditioner.' prefix to strip), or is the file's root object.
"""
import torch
from hydra.utils import instantiate


def load_pretrain(cfg, device='cpu'):
    """Config -> eval-mode, grad-free preconditioned denoiser net(x, sigma)."""
    net = instantiate(cfg.model)
    ckpt = torch.load(cfg.ckpt, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'ema' in ckpt:
        sd = ckpt['ema']
    elif isinstance(ckpt, dict) and 'net' in ckpt:
        sd = ckpt['net']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        prefix = 'edm_preconditioner.'
        sd = {k[len(prefix):] if k.startswith(prefix) else k: v
              for k, v in ckpt['state_dict'].items()}
    else:
        sd = ckpt
    net.load_state_dict(sd)
    return net.eval().requires_grad_(False).to(device)
