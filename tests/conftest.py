"""Pytest configuration capping PyTorch/OpenMP thread oversubscription under parallel workers."""

from __future__ import annotations

import os


def pytest_configure(config) -> None:
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    worker_id = os.environ.get("PYTEST_XDIST_WORKER")
    if worker_id is not None:
        # Prevent N_workers x N_cores OpenMP thrashing when running with `pytest -n 4`
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("MKL_NUM_THREADS", "2")
        os.environ.setdefault("RAYON_NUM_THREADS", "2")
        try:
            import torch

            torch.set_num_threads(2)
        except Exception:
            pass
