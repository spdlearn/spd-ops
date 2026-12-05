# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Serial vs batch-parallel CPU ``eigh``: checks the results agree and prints the speedup."""

import time

import torch

from spd_ops._parallel import _chunks, batched_eigh, batched_eigvalsh


def median_ms(fn, reps: int = 30, warmup: int = 8) -> float:
    times = []
    for i in range(reps):
        t0 = time.perf_counter()
        fn()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return sorted(times)[len(times) // 2]


def main() -> None:
    print(f"torch {torch.__version__}, {torch.get_num_threads()} intra-op threads")
    gen = torch.Generator().manual_seed(0)
    for batch, n in ((16, 8), (64, 22), (16, 32), (256, 32), (32, 64), (16, 128)):
        X = torch.randn(batch, n, n, generator=gen)
        C = X @ X.mT + n * torch.eye(n)
        lam, U = batched_eigh(C)
        lam_ref, U_ref = torch.linalg.eigh(C)
        torch.testing.assert_close(lam, lam_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(batched_eigvalsh(C), lam_ref, rtol=1e-5, atol=1e-5)
        identical = torch.equal(lam, lam_ref) and torch.equal(U, U_ref)
        serial = median_ms(lambda: torch.linalg.eigh(C))
        fast = median_ms(lambda: batched_eigh(C))
        print(
            f"eigh ({batch:3d}, {n:3d}, {n:3d}): {serial:7.3f} -> {fast:7.3f} ms "
            f"({serial / fast:.2f}x, {_chunks(C)} chunks, bit-identical={identical})"
        )


if __name__ == "__main__":
    main()
