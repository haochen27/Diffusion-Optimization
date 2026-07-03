"""DiffOps entry point.

    python main.py problem=gaussian_blur algorithm=gd exp_name=demo

Wires config -> operator + noise + data fidelity + dataset + solver + evaluator,
generates measurements with per-image seeds, runs the solver, and saves
result_<id>.pt / compare_<id>.png / metrics.json under
exps/<problem>/<algorithm>/<exp_name>/.
"""
import json
import time
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from algo.base import IncompatibleSolverError
from utils.helper import create_logger, save_compare_png


@hydra.main(config_path='configs', config_name='config', version_base=None)
def main(cfg):
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    exp_dir = Path(cfg.exp_root) / cfg.problem.name / cfg.algorithm.name / cfg.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(exp_dir)
    OmegaConf.save(cfg, exp_dir / 'config.yaml')

    op = instantiate(cfg.problem.operator)
    noise = instantiate(cfg.problem.noise)
    fid = instantiate(cfg.problem.data_fidelity)
    dataset = instantiate(cfg.problem.data)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    solver = instantiate(cfg.algorithm.method, forward_op=op, data_fidelity=fid)
    evaluator = instantiate(cfg.problem.evaluator, forward_op=op)

    try:
        solver.check_compat()
    except IncompatibleSolverError as e:
        logger.info(f"SKIP incompatible pair: {e}")
        return

    if solver.design:
        g, method, a, b = solver.design
        logger.info(f"design: {g} \"{method}\" | data term {a} | regularizer {b}")

    if hasattr(op, 'mask'):
        torch.save(op.mask.cpu(), exp_dir / 'mask.pt')

    per_image = {}
    for batch in loader:
        img_id = batch['id'][0]
        target = batch['target'].to(device)
        result_path = exp_dir / f'result_{img_id}.pt'

        if result_path.exists():
            result = torch.load(result_path, map_location=device, weights_only=False)
            logger.info(f"[{img_id}] loaded existing result")
        elif cfg.inference:
            gen = torch.Generator(device='cpu').manual_seed(cfg.seed * 10000 + int(img_id))
            with torch.no_grad():
                y = noise.sample(op(target), generator=gen)
            solver.history.clear()
            t0 = time.time()
            recon = solver.solve(y)
            elapsed = time.time() - t0
            result = {
                'observation': y.cpu(), 'recon': recon.detach().cpu(),
                'target': target.cpu(), 'inference_time': elapsed,
                'history': dict(solver.history) if cfg.save_history else None,
            }
            result.update(getattr(solver, 'extras', {}))
            torch.save(result, result_path)
            logger.info(f"[{img_id}] solved in {elapsed:.1f}s")
        else:
            logger.info(f"[{img_id}] no result and inference=false; skipping")
            continue

        save_compare_png(exp_dir / f'compare_{img_id}.png', result['observation'],
                         result['recon'], result['target'], op_name=op.name)
        m = evaluator(pred=result['recon'].to(device), target=result['target'].to(device),
                      observation=result['observation'].to(device))
        m['time'] = result.get('inference_time', float('nan'))
        per_image[img_id] = m
        logger.info(f"[{img_id}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))

    if per_image:
        aggregate = evaluator.compute()
        metrics = {'per_image': per_image, 'aggregate': aggregate}
        with open(exp_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info("aggregate: " + " ".join(f"{k}={v:.4f}" for k, v in aggregate.items()))


if __name__ == '__main__':
    main()
