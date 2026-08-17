"""Vendored score_sde NCSN++ backbone (from gnobitab/RectifiedFlow, which is
unmodified score_sde model code). Changes from upstream: package-relative
imports, always-native upfirdn2d (no CUDA JIT), minimal utils stand-in.
"""
from .ncsnpp import NCSNpp
