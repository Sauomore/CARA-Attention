# -*- coding: utf-8 -*-
"""CARA — Code-Addressed Retrieval Attention."""
from .attention import (
    CARA_INIT_SEED,
    CARA_INIT_STRIDE,
    CaraAttention,
)
from .codes import (
    CODE_DIM,
    CaraCodeTable,
    hash_to_spin,
    param_directions,
)
from .config import CaraConfig

__version__ = "0.1.0"
__all__ = [
    "CaraAttention",
    "CaraConfig",
    "CaraCodeTable",
    "CODE_DIM",
    "CARA_INIT_SEED",
    "CARA_INIT_STRIDE",
    "hash_to_spin",
    "param_directions",
    "__version__",
]
