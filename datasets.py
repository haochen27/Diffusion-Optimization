"""Test datasets. FFHQ test split: 512x512 PNGs -> (3, res, res) in [0, 1]."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class FFHQDataset(Dataset):
    def __init__(self, root, num_images=5, resolution=256):
        self.paths = sorted(Path(root).glob('*.png'))[:num_images]
        if not self.paths:
            raise FileNotFoundError(f"no .png files under {root}")
        self.id_list = [p.stem for p in self.paths]
        self.resolution = resolution

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        if x.shape[-1] != self.resolution:
            x = F.interpolate(x[None], size=self.resolution, mode='bicubic',
                              antialias=True)[0]
        return {'target': x.clamp(0.0, 1.0), 'id': self.id_list[i]}
