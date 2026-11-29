"""Check project dependencies and run a small computation on the selected device."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import platform
from importlib.metadata import version

from router.common.config import script_config
from router.common.runs import start_run, write_json
from router.common.seed import set_seed

LOGGER = logging.getLogger(__name__)
DATA_MODULES = ("datasketch", "numpy", "pandas", "pyarrow", "yaml", "scipy", "pytest")
STACK_MODULES = (
    "matplotlib", "sklearn", "transformers", "sentence_transformers", "torch",
    "fastapi", "uvicorn", "httpx", "prometheus_client", "locust",
)


def main() -> None:
    """Run a no-download dependency check."""
    config = script_config(__doc__ or "")
    set_seed(config["seed"])
    smoke = config["smoke"]
    versions = {}
    # Import Locust without changing the networking behavior of this process.
    os.environ["LOCUST_SKIP_MONKEY_PATCH"] = "1"
    for name in DATA_MODULES + (STACK_MODULES if smoke["full_stack"] else ()):
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            raise RuntimeError(f"Cannot import {name}. Install the project dependencies with uv sync.") from error
        versions[name] = getattr(module, "__version__", None) or version(name)
    device = "CPU"
    memory_bytes = None
    torch_device = "cpu"
    cuda_version = None
    cuda_capability = None
    computation = None
    if importlib.util.find_spec("torch") is not None:
        import torch

        versions["torch"] = torch.__version__
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            device = gpu.name
            memory_bytes = gpu.total_memory
            torch_device = "cuda:0"
            cuda_capability = list(torch.cuda.get_device_capability(0))
        if smoke["require_cuda"] and torch_device == "cpu":
            raise RuntimeError("CUDA is required. Run this check inside a Slurm GPU allocation.")
        computation = torch.arange(1, 4, dtype=torch.float32, device=torch_device).square().sum().item()
        if computation != 14.0:
            raise RuntimeError(f"Unexpected PyTorch result on {torch_device}: {computation}")
    elif smoke["require_cuda"]:
        raise RuntimeError("CUDA is required, but PyTorch is missing from this environment.")
    summary = {
        "python": platform.python_version(),
        "device": device,
        "gpu_memory_bytes": memory_bytes,
        "cuda_version": cuda_version,
        "cuda_capability": cuda_capability,
        "torch_computation": computation,
        "dependencies": versions,
    }
    run = start_run("smoke", config)
    write_json(run / "summary.json", summary)
    LOGGER.info("Python %s, device %s, GPU memory (bytes) %s", summary["python"], device, memory_bytes)
    LOGGER.info("Imported %s", ", ".join(versions))
    if computation is not None:
        LOGGER.info("PyTorch computation on %s returned %.1f", torch_device, computation)
    LOGGER.info("Smoke check passed. Summary: %s", run / "summary.json")


if __name__ == "__main__":
    main()
