"""One-time black-hole observation setup (the only place ehtim is imported).

InverseBench's blackhole operator needs a reference EHT observation
(obs.uvfits + gt.fits) that is not on this filesystem, so we synthesize an
equivalent one: take a ground-truth image from the blackhole_test LMDB,
place it on the sky as M87 at 230 GHz, observe it with the standard
EHT2017 8-station array (table embedded below — pip ehtim ships no array
files), and export everything the runtime operator needs to a plain-tensor
.pt: the dense visibility matrix A_vis (with an appended row of ones = the
total-flux "measurement"), per-visibility thermal sigmas, baseline
station/time indices for InverseBench's ``noise_type='eht'`` gain/phase
corruption, and the closure phase / log-closure-amplitude index tensors.

Run once:  python scripts/setup_blackhole.py
Then operators/blackhole.py + functionals.BlackHoleChi2 load the .pt with
no ehtim dependency. ttype='direct' everywhere (no pynfft).

Results are self-consistent but NOT comparable to InverseBench's numbers
(their obs.uvfits is unavailable; synthesis constants are stored in the .pt).
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Standard EHT2017 stations (eht-imaging arrays/EHT2017.txt): name, ECEF
# x/y/z [m], SEFD (5-column ehtim array format).
EHT2017 = """\
ALMA   2225061.164   -5440057.37   -2481681.15    90.
APEX   2225039.53    -5441197.63   -2479303.36  3500.
SMT   -1828796.2     -5054406.8     3427865.2   5000.
LMT    -768713.9637  -5988541.7982  2063275.9472  600.
PV     5088967.9      -301681.6     3825015.8   1400.
SMA   -5464523.4     -2493147.08    2150611.75  4900.
JCMT  -5464584.68    -2493001.17    2150653.98  4700.
SPT          0.0           0.0     -6359587.3   1600.
"""

# M87 at 230 GHz
RA, DEC, RF = 12.513728, 12.39112, 230e9
MICROARCSEC = 1e-6 / 3600.0 * np.pi / 180.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/groups/showard/hchen27/InverseBench/datasets/blackhole_test')
    ap.add_argument('--index', type=int, default=0, help='reference LMDB image')
    ap.add_argument('--out', default='checkpoints/blackhole/bh_setup.pt')
    ap.add_argument('--fov', type=float, default=160.0, help='field of view [uas]')
    ap.add_argument('--flux', type=float, default=0.8, help='total flux [Jy]')
    ap.add_argument('--tint', type=float, default=30.0, help='integration time [s]')
    ap.add_argument('--tadv', type=float, default=600.0, help='scan cadence [s]')
    ap.add_argument('--tstart', type=float, default=0.0)
    ap.add_argument('--tstop', type=float, default=24.0)
    ap.add_argument('--bw', type=float, default=4e9, help='bandwidth [Hz]')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import ehtim as eh
    import pandas as pd
    from datasets import BlackHoleDataset

    np.random.seed(args.seed)

    # reference image in [0,1] (the dataset's [-1,1] mapped back)
    x01 = (BlackHoleDataset(args.root, num_images=args.index + 1)[args.index]['target']
           .numpy()[0] + 1.0) * 0.5
    imsize = x01.shape[-1]
    multiplier = args.flux / x01.sum()          # ivec = x01 * multiplier [Jy]

    im = eh.image.Image(x01 * multiplier, psize=args.fov * MICROARCSEC / imsize,
                        ra=RA, dec=DEC, rf=RF, source='M87')

    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
        f.write(EHT2017)
    arr = eh.array.load_txt(f.name)

    obs = im.observe(arr, args.tint, args.tadv, args.tstart, args.tstop, args.bw,
                     ttype='direct', add_th_noise=True, seed=args.seed)
    print(f"synthesized obs: {len(obs.data)} visibilities")

    # dense forward matrices (image ivec [Jy] -> visibilities [Jy]); we keep
    # only A_vis — closure quantities derive from vis via the index tensors
    _, _, A_vis = eh.imaging.imager_utils.chisqdata_vis(obs, im, mask=[])
    sigma = obs.data['sigma'] / multiplier

    # port of InverseBench BlackHoleImaging.get_index_matrix
    df = pd.DataFrame(obs.data)
    station_names = sorted(set(df['t1']).union(df['t2']))
    station_id = {name: i for i, name in enumerate(station_names)}
    unique_times = sorted(set(df['time']))
    time_id = {time: i for i, time in enumerate(unique_times)}
    station1 = [station_id[name] for name in df['t1']]
    station2 = [station_id[name] for name in df['t2']]
    time_index = [time_id[time] for time in df['time']]
    map_fn, conj_fn = {}, {}
    for i, (t, t1, t2) in enumerate(zip(df['time'], df['t1'], df['t2'])):
        map_fn[(t, t1, t2)], conj_fn[(t, t1, t2)] = i, 0
        map_fn[(t, t2, t1)], conj_fn[(t, t2, t1)] = i, 1

    bis = pd.DataFrame(obs.bispectra(count='min'))
    cp_index = [[map_fn[(t, a, b)], map_fn[(t, b, c)], map_fn[(t, c, a)]]
                for t, a, b, c in zip(bis['time'], bis['t1'], bis['t2'], bis['t3'])]
    cp_conj = [[conj_fn[(t, a, b)], conj_fn[(t, b, c)], conj_fn[(t, c, a)]]
               for t, a, b, c in zip(bis['time'], bis['t1'], bis['t2'], bis['t3'])]

    camp = pd.DataFrame(obs.c_amplitudes(count='min'))
    camp_index = [[map_fn[(t, a, b)], map_fn[(t, c, d)], map_fn[(t, a, d)], map_fn[(t, b, c)]]
                  for t, a, b, c, d in zip(camp['time'], camp['t1'], camp['t2'],
                                           camp['t3'], camp['t4'])]
    camp_conj = [[conj_fn[(t, a, b)], conj_fn[(t, c, d)], conj_fn[(t, a, d)], conj_fn[(t, b, c)]]
                 for t, a, b, c, d in zip(camp['time'], camp['t1'], camp['t2'],
                                          camp['t3'], camp['t4'])]

    # A_vis acts on x01 (image / multiplier), matching sigma / multiplier;
    # final row of ones appends the total flux as an extra noiseless entry
    A = np.concatenate([A_vis, np.ones((1, A_vis.shape[1]))], axis=0)
    out = {
        'A_vis': torch.from_numpy(A.astype(np.complex64)),
        'sigma': torch.cat([torch.from_numpy((sigma).astype(np.float32)),
                            torch.zeros(1)]),
        'station1': torch.tensor(station1, dtype=torch.long),
        'station2': torch.tensor(station2, dtype=torch.long),
        'time_index': torch.tensor(time_index, dtype=torch.long),
        'num_stations': len(station_names),
        'num_times': len(unique_times),
        'cp_index': torch.tensor(cp_index, dtype=torch.long),
        'cp_conjugate': torch.tensor(cp_conj, dtype=torch.long),
        'camp_index': torch.tensor(camp_index, dtype=torch.long),
        'camp_conjugate': torch.tensor(camp_conj, dtype=torch.long),
        'imsize': imsize,
        'multiplier': float(multiplier),
        'synthesis': vars(args) | {'array': 'EHT2017 (embedded table)',
                                   'ra': RA, 'dec': DEC, 'rf': RF},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    print(f"saved {out_path}: A_vis {tuple(out['A_vis'].shape)}, "
          f"{len(cp_index)} closure phases, {len(camp_index)} closure amps")


if __name__ == '__main__':
    main()
