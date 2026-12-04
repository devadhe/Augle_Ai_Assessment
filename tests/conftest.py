"""Test bootstrap: lets the numpy-only geometry tests run without torch."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import torch  # noqa: F401
except ImportError:  # minimal stand-in so dataset.py can be imported
    torch = types.ModuleType("torch")
    torch.Tensor = object
    torch.from_numpy = lambda array: array
    utils = types.ModuleType("torch.utils")
    data = types.ModuleType("torch.utils.data")
    data.Dataset = object
    sys.modules.update({"torch": torch, "torch.utils": utils,
                        "torch.utils.data": data})
