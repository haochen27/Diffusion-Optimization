"""One-time conversion of the RectifiedFlow CelebA-HQ checkpoint into the
loader format (see models/loader.py): a plain name->tensor state dict under
'net', with the EMA weights baked in.

Usage:
    python scripts/convert_rf_ckpt.py \
        [checkpoints/rf_celebahq_checkpoint_10.pth] [checkpoints/celebahq256_rf.pt]

The source archive is score_sde style: {'model', 'ema', 'optimizer', 'step'}
with DataParallel 'module.' prefixes on 'model' and the EMA weights as a
positional list ema['shadow_params'] in model.parameters() order.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.rectified_flow import RectifiedFlowPrecond  # noqa: E402


def main(src='checkpoints/rf_celebahq_checkpoint_10.pth',
         dst='checkpoints/celebahq256_rf.pt'):
    raw = torch.load(src, map_location='cpu', weights_only=False)
    model_sd = {k.removeprefix('module.'): v for k, v in raw['model'].items()}

    net = RectifiedFlowPrecond()
    backbone_keys = set(net.model.state_dict().keys())
    assert set(model_sd.keys()) == backbone_keys, (
        f"key mismatch: {len(set(model_sd) - backbone_keys)} unexpected, "
        f"{len(backbone_keys - set(model_sd))} missing "
        f"(e.g. {sorted(backbone_keys - set(model_sd))[:3]})")

    net.model.load_state_dict(model_sd)
    shadow = raw['ema']['shadow_params']
    params = [p for p in net.model.parameters() if p.requires_grad]
    assert len(shadow) == len(params), (len(shadow), len(params))
    with torch.no_grad():
        for p, s in zip(params, shadow):
            assert p.shape == s.shape, (p.shape, s.shape)
            p.copy_(s)

    sd = {'model.' + k: v for k, v in net.model.state_dict().items()}
    net.load_state_dict(sd)  # strict self-test against the wrapper
    torch.save({'net': sd}, dst)
    n_par = sum(v.numel() for v in sd.values())
    print(f"wrote {dst}: {len(sd)} tensors, {n_par/1e6:.1f}M params (EMA)")


if __name__ == '__main__':
    main(*sys.argv[1:])
