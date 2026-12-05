# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Batch-parallel CPU eigendecomposition.

On CPU, ``torch.linalg.eigh`` factorizes a batch one matrix at a time, and that
single stage is 70-80% of every GEVD/EVD map in ``spd_learn``. The call releases
the GIL, so splitting the batch across threads scales with cores, and each matrix
still goes through the same LAPACK routine.

This pays off when LAPACK itself runs one matrix on one core, as Apple Accelerate
does at these sizes (3x-6x on 8 threads). MKL on Linux already threads inside each
call, and the extra level of threads made it slower in CI, so ``spd_ops.enable()``
turns this on by default on macOS only.

Run ``python benchmarks/bench_parallel_eigh.py`` to print the speedup on this machine.
"""

from __future__ import annotations

import os
import threading

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

import torch

# Minimum ``batch * n**2`` worth threading. Serial eigh costs about 0.03 us per
# unit on Apple Silicon, so this is ~0.25 ms, where the thread hand-off (~0.1 ms)
# starts to pay off. Calibration knob: raise it on machines with slow thread wake-up.
MIN_WORK = 8000

_POOL: Optional[ThreadPoolExecutor] = None
_POOL_KEY: Tuple[int, int] = (-1, 0)  # (pid, workers)
_POOL_LOCK = threading.Lock()


def _pool(workers: int) -> ThreadPoolExecutor:
    global _POOL, _POOL_KEY
    with _POOL_LOCK:
        pid = os.getpid()
        # Threads do not survive fork(): a pool inherited by a DataLoader worker
        # would accept tasks and never run them, so key the pool on the pid.
        if _POOL is None or _POOL_KEY[0] != pid or _POOL_KEY[1] < workers:
            _POOL = ThreadPoolExecutor(workers, thread_name_prefix="spd_ops_eigh")
            _POOL_KEY = (pid, workers)
        return _POOL


def _chunks(C: torch.Tensor) -> int:
    """Number of chunks to split ``C`` into; ``1`` means run serially."""
    if (
        C.device.type != "cpu"
        or C.ndim < 3
        or C.dtype not in (torch.float32, torch.float64)
        # Differentiating through eigh is PyTorch's job; only take over when the
        # result is not tracked (inside an autograd.Function forward or no_grad).
        or (C.requires_grad and torch.is_grad_enabled())
        or torch.compiler.is_compiling()
    ):
        return 1
    n = C.shape[-1]
    batch = C.numel() // (n * n) if n else 0
    if batch * n * n < MIN_WORK:
        return 1
    return min(torch.get_num_threads(), batch)


def _map(fn: Callable, C: torch.Tensor, k: int) -> List:
    def untracked(chunk: torch.Tensor):
        # Grad mode is thread-local and starts enabled in pool threads.
        with torch.no_grad():
            return fn(chunk)

    n = C.shape[-1]
    return list(_pool(k).map(untracked, C.reshape(-1, n, n).chunk(k)))


def batched_eigh(C: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``torch.linalg.eigh`` with the batch split across the intra-op thread count."""
    k = _chunks(C)
    if k < 2:
        return torch.linalg.eigh(C)
    parts = _map(torch.linalg.eigh, C, k)
    lam = torch.cat([p[0] for p in parts]).reshape(C.shape[:-1])
    U = torch.cat([p[1] for p in parts]).reshape(C.shape)
    return lam, U


def batched_eigvalsh(C: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.eigvalsh`` with the batch split across the intra-op thread count."""
    k = _chunks(C)
    if k < 2:
        return torch.linalg.eigvalsh(C)
    return torch.cat(_map(torch.linalg.eigvalsh, C, k)).reshape(C.shape[:-1])
