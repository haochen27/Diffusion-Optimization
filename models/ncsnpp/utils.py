"""Minimal stand-ins for score_sde's models/utils.py — just what ncsnpp.py
imports (the full upstream module drags in sde_lib and a training registry).
"""
import numpy as np


def register_model(cls=None, *, name=None):
    def wrapper(c):
        return c
    return wrapper if cls is None else cls


def get_sigmas(config):
    return np.exp(
        np.linspace(np.log(config.model.sigma_max), np.log(config.model.sigma_min),
                    config.model.num_scales))
