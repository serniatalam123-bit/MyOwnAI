"""Print the local environment so setup problems are easy to diagnose."""

from __future__ import annotations

import importlib.metadata as metadata
import platform
import shutil
import sys
from pathlib import Path


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def main() -> int:
    print("MyOwnAI environment check")
    print("-" * 52)
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Executable  : {sys.executable}")
    print(f"Platform    : {platform.platform()}")
    print(f"Machine     : {platform.machine()}")
    print()

    try:
        import torch
    except ImportError:
        print("PyTorch is NOT installed.")
        print("Install it with: python -m pip install -r requirements.txt")
        return 1

    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA build  : {torch.version.cuda or 'CPU-only build'}")
    print(f"CUDA avail  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
        print(f"GPU memory  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("GPU         : none (CPU training and smoke tests will be used)")
    print(f"CPU threads : {torch.get_num_threads()}")
    print()

    print("Packages")
    for name in (
        "numpy",
        "fastapi",
        "uvicorn",
        "pywebview",
        "pytest",
        "httpx",
        "tokenizers",
    ):
        print(f"  {name:<12}: {_package_version(name)}")
    print()

    free = shutil.disk_usage(Path.cwd()).free / 1e9
    print(f"Free disk   : {free:.1f} GB in {Path.cwd()}")
    print("-" * 52)
    print("Ready. Run: python -m pytest -q")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
