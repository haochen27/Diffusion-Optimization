"""Test datasets.

FFHQ test split: 512x512 PNGs -> (3, res, res) in [0, 1]. Science datasets
read InverseBench's LMDB/PNG test sets in place and emit targets in the
matching prior's *trained* normalized space (identity `space:` in
configs/pretrain) — unlike FFHQ, science pipeline space is not [0, 1].
Items are always {'target': float32 (C, H, W), 'id': int-parseable str}.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class FFHQDataset(Dataset):
    def __init__(self, root, num_images=5, resolution=256, id_list=None):
        # id_list: explicit image ids (file stems) — overrides num_images; lets a
        # run match another benchmark's exact sample set (e.g. source-L FFHQ-100)
        if id_list is not None:
            self.paths = [Path(root) / f'{i}.png' for i in id_list]
            missing = [p for p in self.paths if not p.exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} ids not under {root}: {missing[:3]}")
        else:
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


class LMDBDataset(Dataset):
    """Raw-buffer LMDB fields (InverseBench format): keys str(i), values raw
    float32 (1, raw, raw); normalized to (x - mean) / (2 std)."""

    def __init__(self, root, num_images=100, resolution=128, raw_resolution=None,
                 mean=0.0, std=0.5):
        self.root = str(root)
        self.num_images = num_images
        self.resolution = resolution
        self.raw_resolution = raw_resolution or resolution
        self.mean = mean
        self.std = std
        self.id_list = [str(i) for i in range(num_images)]
        self._env = None  # lazy: lmdb handles don't survive DataLoader workers

    def _txn(self):
        if self._env is None:
            import lmdb
            self._env = lmdb.open(self.root, readonly=True, lock=False,
                                  readahead=False)
        return self._env.begin(write=False)

    def __len__(self):
        return self.num_images

    def __getitem__(self, i):
        with self._txn() as txn:
            buf = txn.get(self.id_list[i].encode('utf-8'))
        if buf is None:
            raise KeyError(f"key {self.id_list[i]} not in {self.root}")
        x = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy())
        x = x.view(1, self.raw_resolution, self.raw_resolution)
        if self.raw_resolution != self.resolution:
            x = F.interpolate(x[None], size=self.resolution, mode='bilinear',
                              antialias=True)[0]
        x = (x - self.mean) / (2.0 * self.std)
        return {'target': x.float(), 'id': self.id_list[i]}


class MicroscopyDataset(Dataset):
    """Single-channel 16-bit fluorescence PNGs -> (1, res, res) in [-1, 1]
    (x / 32767.5 - 1, the microscopy prior's trained space). Filenames are
    not numeric, so ids are sorted-glob indices."""

    def __init__(self, root, num_images=5, resolution=512, id_list=None):
        allp = sorted(Path(root).glob('*.png'))
        # id_list: sorted-glob indices (as strings/ints) — matches the
        # InverseBench ImageFolder index convention for the same directory
        if id_list is not None:
            self.paths = [allp[int(i)] for i in id_list]
        else:
            self.paths = allp[:num_images]
        if not self.paths:
            raise FileNotFoundError(f"no .png files under {root}")
        self.resolution = resolution
        self.id_list = ([str(int(i)) for i in id_list] if id_list is not None
                        else [str(i) for i in range(len(self.paths))])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        arr = np.array(Image.open(self.paths[i]))
        scale = 32767.5 if arr.dtype == np.uint16 else 127.5
        x = torch.from_numpy(arr.astype(np.float32))[None] / scale - 1.0
        if x.shape[-1] != self.resolution:
            x = F.interpolate(x[None], size=self.resolution, mode='bilinear',
                              antialias=True)[0]
        return {'target': x, 'id': self.id_list[i]}


class MRIKneeLMDB(Dataset):
    """fastMRI knee multi-coil test set (InverseBench MultiCoilMRILMDBData):
    sub-LMDBs kspace/s_maps/mvue holding raw complex64 buffers per slice.
    target is the coil-combined MVUE image as 2 real channels, scaled by the
    0.99-quantile of |mvue|; maps (unscaled) and kspace (same mvue scaling)
    ride along for the operator's per-sample state."""

    def __init__(self, root, num_images=10, image_size=(320, 320), id_list=None):
        self.root = Path(root)
        self.image_size = tuple(image_size)
        # id_list (explicit slice ids, overrides num_images) enables running
        # specific slices, e.g. id-chunked benchmark jobs or a single figure slice
        if id_list is not None:
            self.id_list = [str(i) for i in id_list]
        else:
            self.id_list = [str(i) for i in range(num_images)]
        self.num_images = len(self.id_list)
        self._txn = None

    def _open(self):
        if self._txn is None:
            import lmdb
            self._txn = {}
            for name in ('mvue', 's_maps', 'kspace'):
                env = lmdb.open(str(self.root / name), readonly=True,
                                lock=False, readahead=False)
                self._txn[name] = env.begin(write=False)
        return self._txn

    def __len__(self):
        return self.num_images

    def __getitem__(self, i):
        txn = self._open()
        key = self.id_list[i].encode('utf-8')
        H, W = self.image_size
        mvue = np.frombuffer(txn['mvue'].get(key), dtype=np.complex64).reshape(1, H, W)
        maps = np.frombuffer(txn['s_maps'].get(key), dtype=np.complex64).reshape(-1, H, W)
        kspace = np.frombuffer(txn['kspace'].get(key), dtype=np.complex64).reshape(-1, H, W)
        scaling = np.quantile(np.abs(mvue), 0.99)
        mvue = mvue / scaling
        kspace = kspace / scaling
        target = torch.view_as_real(torch.from_numpy(mvue)[0]).permute(2, 0, 1)
        return {'target': target.contiguous().float(), 'id': self.id_list[i],
                'maps': torch.from_numpy(maps.copy()),
                'kspace': torch.from_numpy(kspace.copy())}


class BlackHoleDataset(Dataset):
    """Black-hole LMDB ground truths: raw float64 (1, 64, 64), per-image
    max-normalized then mapped to [-1, 1] (the blackhole prior's space)."""

    def __init__(self, root, num_images=100, resolution=64, id_list=None):
        self.root = str(root)
        self.resolution = resolution
        if id_list is not None:  # explicit ids (list, or "3,2,35" string); overrides num_images
            ids = id_list.split(',') if isinstance(id_list, str) else list(id_list)
            self.id_list = [str(int(i)) for i in ids]
        else:
            self.id_list = [str(i) for i in range(num_images)]
        self.num_images = len(self.id_list)
        self._env = None

    def __len__(self):
        return self.num_images

    def __getitem__(self, i):
        if self._env is None:
            import lmdb
            self._env = lmdb.open(self.root, readonly=True, lock=False,
                                  readahead=False)
        with self._env.begin(write=False) as txn:
            buf = txn.get(self.id_list[i].encode('utf-8'))
        x = torch.from_numpy(np.frombuffer(buf, dtype=np.float64).copy())
        x = x.view(1, self.resolution, self.resolution)
        x = x / x.max().clamp(min=1e-12) * 2.0 - 1.0
        return {'target': x.float(), 'id': self.id_list[i]}
