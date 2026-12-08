"""Global seeding for reproducibility across all random sources."""

from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ml.core.config import SeedConfig


def seed_everything(config: SeedConfig) -> None:
    """Set seeds for Python, NumPy, and PyTorch from config.

    Each component defaults to global_seed if its specific seed is None.
    Also sets PYTHONHASHSEED for hash reproducibility.
    """
    global_seed = config.global_seed
    np_seed = config.numpy_seed if config.numpy_seed is not None else global_seed
    torch_seed = config.torch_seed if config.torch_seed is not None else global_seed

    # Python stdlib
    random.seed(global_seed)
    os.environ["PYTHONHASHSEED"] = str(global_seed)

    # NumPy (optional import)
    try:
        import numpy as np

        np.random.seed(np_seed)
    except ImportError:
        pass

    # PyTorch (optional import)
    try:
        import torch

        torch.manual_seed(torch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(torch_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
