import torch
import numpy as np
from utils.scheduler import Scheduler

class DiffusionSampler:
    """
        Diffusion sampler for reverse SDE or PF-ODE
    """

    def __init__(self, scheduler, solver='euler'):
        """
            Initializes the diffusion sampler with the given scheduler and solver.

            Parameters:
                scheduler (Scheduler): Scheduler instance for managing sigma and timesteps.
                solver (str): Solver method ('euler').
        """
        super().__init__()
        self.scheduler = scheduler
        self.solver = solver

    def sample(self, model, x_start, SDE=False, verbose=False):
        """
            Samples from the diffusion process using the specified model.

            Parameters:
                model (DiffusionModel): Diffusion model supports 'score' and 'tweedie'
                x_start (torch.Tensor): Initial state.
                SDE (bool): Whether to use Stochastic Differential Equations.
                record (bool): Whether to record the trajectory.
                verbose (bool): Whether to display progress bar.

            Returns:
                torch.Tensor: The final sampled state.
        """
        if self.solver == 'euler':
            return self._euler(model, x_start, SDE, verbose)
        elif self.solver == 'rk4':
            if SDE:
                raise NotImplementedError('rk4 integrates the PF-ODE only; use euler for SDE')
            return self._rk4(model, x_start)
        else:
            raise NotImplementedError

    def score(self, model, x, sigma):
        """
            Computes the score function for the given model.

            Parameters:
                model (DiffusionModel): Diffusion model.
                x (torch.Tensor): Input tensor.
                sigma (float): Sigma value.

            Returns:
                torch.Tensor: The computed score.
        """
        sigma = torch.as_tensor(sigma).to(x.device)
        d = model(x, sigma)
        return (d - x) / sigma**2
    
    def _euler(self, model, x_start, SDE=False, verbose=False):
        """
            Euler's method for sampling from the diffusion process.
        """
        pbar = range(self.scheduler.num_steps)

        x = x_start
        for step in pbar:
            sigma, factor, scaling_factor = self.scheduler.sigma_steps[step], self.scheduler.factor_steps[step], self.scheduler.scaling_factor[step]
            score = self.score(model, x / self.scheduler.scaling_steps[step], sigma) / self.scheduler.scaling_steps[step]
            if SDE:
                epsilon = torch.randn_like(x)
                x = x * scaling_factor + factor * score + np.sqrt(factor) * epsilon
            else:
                x = x * scaling_factor + factor * score * 0.5 
        return x

    def _rk4(self, model, x_start, eps=1e-6):
        """Fixed-step RK4 on the EDM PF-ODE dx/dsigma = (x - D(x, sigma))/sigma
        along the scheduler's sigma grid (4 model evals per interval; the
        InverseBench DAPS++ _rk4_pfode_sample integrator). Assumes unit
        scaling_steps (linear/EDM schedules); duplicate or non-monotone grid
        points are dropped so no zero-length step is taken.
        """
        sigmas = [float(s) for s in self.scheduler.sigma_steps]
        grid = [sigmas[0]]
        for s in sigmas[1:]:
            if s < grid[-1] - 1e-12:
                grid.append(s)

        def f(xv, sigma):
            s = max(sigma, eps)
            d = model(xv, torch.as_tensor(s).to(xv.device))
            return (xv - d) / s

        x = x_start
        for s0, s1 in zip(grid[:-1], grid[1:]):
            h = s1 - s0
            k1 = f(x, s0)
            k2 = f(x + 0.5 * h * k1, s0 + 0.5 * h)
            k3 = f(x + 0.5 * h * k2, s0 + 0.5 * h)
            k4 = f(x + h * k3, s1)
            x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def get_start(self, ref):
        """
            Generates a random initial state based on the reference tensor.

            Parameters:
                ref (torch.Tensor): Reference tensor for shape and device.

            Returns:
                torch.Tensor: Initial random state.
        """
        x_start = torch.randn_like(ref) * self.scheduler.sigma_max
        return x_start
    
