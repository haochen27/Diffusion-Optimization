"""Aggregate exps/*/*/<exp>/metrics.json into a problem x algorithm matrix.

Usage: python scripts/summarize.py [exp_name] [metric]
Writes exps/summary.md and prints it.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROBLEMS = ['gaussian_blur', 'motion_blur', 'down_sampling', 'inpainting',
            'gaussian_blur_poisson', 'motion_blur_poisson', 'inpainting_poisson',
            'phase_retrieval', 'nonlinear_blur', 'hdr']
ALGOS = ['wiener', 'cg', 'gd', 'lbfgs', 'lm', 'pgd', 'fista', 'admm', 'rl', 'irls',
         'eki', 'mala']


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else 'default'
    metric = sys.argv[2] if len(sys.argv) > 2 else 'psnr'
    root = Path(__file__).resolve().parents[1] / 'exps'
    lines = [f"# Sweep summary — {metric} (exp_name={exp}, 5 FFHQ images)\n",
             "| algo \\ problem | " + " | ".join(PROBLEMS) + " |",
             "|---" * (len(PROBLEMS) + 1) + "|"]
    for a in ALGOS:
        row = [a]
        for p in PROBLEMS:
            f = root / p / a / exp / 'metrics.json'
            if f.exists():
                agg = json.loads(f.read_text())['aggregate']
                row.append(f"{agg[metric]:.2f}" if metric in agg else '?')
            else:
                row.append('–')
        lines.append("| " + " | ".join(row) + " |")
    out = "\n".join(lines) + "\n"
    (root / 'summary.md').write_text(out)
    print(out)


if __name__ == '__main__':
    main()
