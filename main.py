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
    # run_seed (default: seed) drives only the solver's randomness (anneal
    # init/re-noise); measurement generators always use `seed`, so independent
    # restarts on IDENTICAL measurements are `run_seed=1,2,...`
    torch.manual_seed(cfg.seed if cfg.run_seed is None else cfg.run_seed)
    device = torch.device(cfg.device)
    if device.type == 'cuda':
        # batched linalg (e.g. EKI's per-patch solves) crashes in the MAGMA
        # backend on some GPU generations; cuSOLVER handles all of them
        torch.backends.cuda.preferred_linalg_library('cusolver')

    exp_dir = Path(cfg.exp_root) / cfg.problem.name / cfg.algorithm.name / cfg.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(exp_dir)
    OmegaConf.save(cfg, exp_dir / 'config.yaml')

    op = instantiate(cfg.problem.operator)
    if 'noise' in cfg:
        # composable noise group (configs/noise/): the problem selects its
        # default pair in its defaults list; swap via `noise=<option>`
        noise = instantiate(cfg.noise.model)
        fid = instantiate(cfg.noise.fidelity)
    else:
        # legacy inline pair on the problem config
        noise = instantiate(cfg.problem.noise)
        fid = instantiate(cfg.problem.data_fidelity)
    # config sigma is quoted in each operator's standard convention;
    # op.noise_scale maps it into the [0,1] pipeline (see operators/base.py)
    for obj in (noise, fid):
        if hasattr(obj, 'sigma'):
            obj.sigma = obj.sigma * op.noise_scale
    dataset = instantiate(cfg.problem.data)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False)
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
        ids = list(batch['id'])
        targets = batch['target'].to(device)
        if hasattr(op, 'set_sample'):
            # per-sample operator state (e.g. MRI coil maps); must be set
            # before measuring, solving, and evaluating this batch
            assert cfg.batch_size == 1, \
                f"{op.name} carries per-sample state; run with batch_size=1"
            op.set_sample(batch)
        results = {}
        todo = []
        for i, img_id in enumerate(ids):
            if (exp_dir / f'result_{img_id}.pt').exists():
                results[img_id] = torch.load(exp_dir / f'result_{img_id}.pt',
                                             map_location=device, weights_only=False)
                logger.info(f"[{img_id}] loaded existing result")
            else:
                todo.append(i)

        if todo and cfg.inference:
            # measurements stay bit-identical to batch_size=1: one CPU
            # generator per image, seeded exactly as before
            ys = []
            for i in todo:
                gen = torch.Generator(device='cpu').manual_seed(
                    cfg.seed * 10000 + int(ids[i]))
                with torch.no_grad():
                    if getattr(op, 'measurement', 'simulate') == 'stored':
                        ys.append(op.stored_y())  # real measured data, no synthesis
                    else:
                        ys.append(noise.sample(op(targets[i:i + 1]), generator=gen))
            y = torch.cat(ys, dim=0)
            solver.history.clear()
            t0 = time.time()
            recon = solver.solve(y)
            elapsed = (time.time() - t0) / len(todo)
            extras = getattr(solver, 'extras', {})
            for j, i in enumerate(todo):
                img_id = ids[i]
                result = {
                    'observation': ys[j].cpu(), 'recon': recon[j:j + 1].detach().cpu(),
                    'target': targets[i:i + 1].cpu(), 'inference_time': elapsed,
                    'history': dict(solver.history)
                    if (cfg.save_history and len(todo) == 1) else None,
                }
                if len(todo) == 1:
                    result.update(extras)
                else:  # batched: keep only scalar extras (e.g. nfe)
                    result.update({k: v for k, v in extras.items()
                                   if not torch.is_tensor(v)})
                torch.save(result, exp_dir / f'result_{img_id}.pt')
                results[img_id] = result
            done = ",".join(ids[i] for i in todo)
            logger.info(f"[{done}] solved in {elapsed * len(todo):.1f}s "
                        f"({elapsed:.1f}s/img)")
        elif todo:
            for i in todo:
                logger.info(f"[{ids[i]}] no result and inference=false; skipping")

        for img_id in ids:
            if img_id not in results:
                continue
            result = results[img_id]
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
