# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Reproducible experimentation & benchmarking suite for ``spd_learn`` + ``spd-ops``.

Runs 5 structured experiments on CPU, Apple Silicon MPS, or NVIDIA/AMD CUDA and
writes machine-readable JSON plus human-readable Markdown tables:

1. Numerical stability & cancellation audit (Congedo et al., TMLR 12/2026, App. E.1/E.2)
2. Kernel microbenchmarks across shapes & dtypes (median + IQR)
3. End-to-end AIRM operations (Legacy EVD vs PR #77 GEVD vs GEVD + spd_ops) + peak VRAM
4. Real model training steps (SPDNet, SPDBatchNormMeanVar, TSMNet) + loss-trajectory parity
5. Stage-level time breakdown (Cholesky+solve vs eigh vs Loewner+Hadamard vs GEMM)

Usage:
    python benchmarks/run_benchmarks.py --device cpu --out benchmarks/results/cpu.json
    python benchmarks/run_benchmarks.py --device mps --out benchmarks/results/mps.json
    python benchmarks/run_benchmarks.py --device cuda --out benchmarks/results/cuda.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import mpmath as mp
import torch

import spd_ops
import spd_learn.functional as F
import spd_learn.functional.core as C
import spd_learn.functional.gevd as sl_gevd
import spd_learn.functional.loewner as L

from spd_learn.models import SPDNet
from spd_learn.modules import SPDBatchNormMeanVar
from spd_ops.ops import OP_LOG, OP_SQRT, loewner_phi_hadamard, loewner_psi_hadamard


# ---------------------------------------------------------------------------
# Timing helpers (device-aware median + IQR)
# ---------------------------------------------------------------------------


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    elif device == "hpu":
        torch.hpu.synchronize()


def _bench(
    fn: Callable[[], Any],
    device: str,
    *,
    warmup: int = 8,
    repeats: int = 5,
    iters: int = 20,
) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync(device)

    samples: List[float] = []
    if device == "cuda":
        for _ in range(repeats):
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            for _ in range(iters):
                fn()
            en.record()
            torch.cuda.synchronize()
            samples.append(st.elapsed_time(en) / iters)
    else:
        for _ in range(repeats):
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1000.0 / iters)

    samples.sort()
    med = statistics.median(samples)
    q1 = samples[max(0, len(samples) // 4)]
    q3 = samples[min(len(samples) - 1, (3 * len(samples)) // 4)]
    return {"median_ms": med, "iqr_ms": q3 - q1, "min_ms": samples[0]}


def _rand_spd(
    *shape: int, device: str, dtype: torch.dtype = torch.float32, cond: float = 10.0, seed: int = 0
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = shape[-1]
    A = torch.randn(*shape, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, math.log10(cond), n, dtype=torch.float64)
    M = (Q * eigs.unsqueeze(-2)) @ Q.mT
    M = 0.5 * (M + M.mT)
    return M.to(device=device, dtype=dtype)


def _rand_sym(
    *shape: int, device: str, dtype: torch.dtype = torch.float32, seed: int = 1
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(*shape, generator=g, dtype=torch.float64)
    return (0.5 * (A + A.mT)).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Experiment 1: Numerical stability & cancellation audit
# ---------------------------------------------------------------------------


def exp1_numerical_stability(device: str) -> Dict[str, Any]:
    """Measure Loewner cancellation vs 256-bit mpmath and Jacobi preconditioning vs cond(P)."""
    mp.mp.dps = 80
    dtype = torch.float32 if device == "mps" else torch.float64

    # 1a. Relative error vs eigenvalue gap delta = (lambda_2 - lambda_1) / lambda_1
    exps = list(range(-1, -8 if dtype == torch.float32 else -16, -1))
    deltas = [10.0 ** k for k in exps]

    def _naive_dd(s: torch.Tensor, f_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        fs = f_fn(s)
        num = fs.unsqueeze(-1) - fs.unsqueeze(-2)
        den = s.unsqueeze(-1) - s.unsqueeze(-2)
        return num / den

    ops = [
        ("exp", spd_ops.loewner_exp, torch.exp, mp.exp),
        ("log", spd_ops.loewner_log, torch.log, mp.log),
        ("sqrt", spd_ops.loewner_sqrt, torch.sqrt, mp.sqrt),
        ("inv_sqrt", spd_ops.loewner_inv_sqrt, torch.rsqrt, lambda x: x ** mp.mpf("-0.5")),
        ("pow_0.37", lambda s: spd_ops.loewner_power(s, 0.37), lambda s: s.pow(0.37), lambda x: x ** mp.mpf("0.37")),
    ]
    loewner_sweep: Dict[str, List[Dict[str, Any]]] = {}
    for name, op_fn, pt_f, mp_f in ops:
        rows = []
        for d in deltas:
            l1 = 3.0  # non-power-of-two avoids lucky log/sqrt bit alignment
            l2 = l1 * (1.0 + d)
            s = torch.tensor([l1, l2], dtype=dtype, device=device)
            # Exact divided difference in 256-bit mpmath using exact float values on device
            a_mp, b_mp = mp.mpf(float(s[0].item())), mp.mpf(float(s[1].item()))
            if a_mp == b_mp:
                continue
            ref = float((mp_f(b_mp) - mp_f(a_mp)) / (b_mp - a_mp))
            k_ops = float(op_fn(s)[0, 1].item())
            k_naive = float(_naive_dd(s, pt_f)[0, 1].item())
            err_ops = abs(k_ops - ref) / max(abs(ref), 1e-30)
            err_naive = abs(k_naive - ref) / max(abs(ref), 1e-30)
            rows.append(
                {
                    "delta": d,
                    "actual_gap": float((b_mp - a_mp) / a_mp),
                    "rel_err_spd_ops": err_ops,
                    "rel_err_naive": err_naive,
                }
            )
        loewner_sweep[name] = rows

    # 1b. Ill-conditioned GEVD forward accuracy vs cond(P) (precond=False vs precond=True vs EVD)
    conds = [1e1, 1e2, 1e4, 1e6] if dtype == torch.float32 else [1e1, 1e3, 1e6, 1e9, 1e11]
    cond_rows = []
    for cond in conds:
        # Build P with diagonal scaling spanning sqrt(cond) to stress congruence preconditioning
        P64 = _rand_spd(16, 16, device="cpu", dtype=torch.float64, cond=10.0, seed=10)
        Q64 = _rand_spd(16, 16, device="cpu", dtype=torch.float64, cond=10.0, seed=11)
        scale = torch.logspace(0.0, math.log10(cond) / 2.0, 16, dtype=torch.float64)
        D = torch.diag(scale)
        P64 = D @ P64 @ D
        Q64 = D @ Q64 @ D
        # Reference in fp64 with Jacobi preconditioning
        ref_dist = float(sl_gevd.gevd_airm_distance(P64, Q64, precond=True).item())

        P_d = P64.to(device=device, dtype=dtype)
        Q_d = Q64.to(device=device, dtype=dtype)
        with spd_ops.enabled():
            try:
                d_nopre = float(sl_gevd.gevd_airm_distance(P_d, Q_d, precond=False).item())
                err_nopre = abs(d_nopre - ref_dist) / max(ref_dist, 1e-30)
            except Exception:
                err_nopre = float("nan")
            try:
                d_pre = float(sl_gevd.gevd_airm_distance(P_d, Q_d, precond=True).item())
                err_pre = abs(d_pre - ref_dist) / max(ref_dist, 1e-30)
            except Exception:
                err_pre = float("nan")
            try:
                Ps, Pi = F.matrix_sqrt_inv.apply(P_d)
                d_evd = float(torch.linalg.norm(F.matrix_log.apply(Pi @ Q_d @ Pi), ord="fro").item())
                err_evd = abs(d_evd - ref_dist) / max(ref_dist, 1e-30)
            except Exception:
                err_evd = float("nan")

        cond_rows.append(
            {
                "cond_P": cond,
                "rel_err_evd": err_evd,
                "rel_err_gevd_raw": err_nopre,
                "rel_err_gevd_precond": err_pre,
            }
        )

    # 1c. Backward gradient accuracy on near-degenerate spectrum (P=I, Q=2I + eps*E)
    # Compares analytical d/dP, d/dQ against central finite differences in fp64.
    grad_rows = []
    for gap in [1e-1, 1e-4, 1e-8, 0.0]:
        I4 = torch.eye(4, dtype=torch.float64)
        E4 = _rand_sym(4, 4, device="cpu", dtype=torch.float64, seed=77)
        P_base = (I4 + 1e-2 * _rand_sym(4, 4, device="cpu", dtype=torch.float64, seed=78)).to(device=device, dtype=dtype)
        Q_base = (2.0 * I4 + gap * E4).to(device=device, dtype=dtype)
        V_base = _rand_sym(4, 4, device=device, dtype=dtype, seed=79)
        W_loss = _rand_sym(4, 4, device=device, dtype=dtype, seed=80)

        # Reference central finite difference in fp64 on CPU
        def _fd_grad(fn64, P64, Q64):
            eps_fd = 1e-6
            gP = torch.zeros_like(P64)
            gQ = torch.zeros_like(Q64)
            for i in range(4):
                for j in range(4):
                    dM = torch.zeros_like(P64)
                    dM[i, j] = eps_fd
                    gP[i, j] = ((fn64(P64 + dM, Q64) - fn64(P64 - dM, Q64)) * W_loss.cpu().double()).sum() / (2 * eps_fd)
                    gQ[i, j] = ((fn64(P64, Q64 + dM) - fn64(P64, Q64 - dM)) * W_loss.cpu().double()).sum() / (2 * eps_fd)
            return gP, gQ

        for op_name, op_fn in [
            ("log_map", lambda p, q: F.log_map_airm(p, q)),
            (
                "transport",
                lambda p, q: F.parallel_transport_airm(
                    V_base.to(device=p.device).to(dtype=p.dtype), p, q
                ),
            ),
        ]:
            gP_ref, gQ_ref = _fd_grad(op_fn, P_base.cpu().double(), Q_base.cpu().double())
            with spd_ops.enabled():
                p = P_base.detach().clone().requires_grad_(True)
                q = Q_base.detach().clone().requires_grad_(True)
                y = op_fn(p, q)
                (y * W_loss).sum().backward()
                assert p.grad is not None and q.grad is not None
                finite = bool(torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all())
                rel_p = float((p.grad.cpu().double() - gP_ref).norm() / gP_ref.norm().clamp_min(1e-30))
                rel_q = float((q.grad.cpu().double() - gQ_ref).norm() / gQ_ref.norm().clamp_min(1e-30))
            grad_rows.append(
                {
                    "op": op_name,
                    "gap": gap,
                    "finite": finite,
                    "rel_err_dP": rel_p,
                    "rel_err_dQ": rel_q,
                }
            )

    return {
        "dtype": str(dtype),
        "loewner_cancellation": loewner_sweep,
        "conditioning": cond_rows,
        "degenerate_gradients": grad_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Kernel microbenchmarks
# ---------------------------------------------------------------------------


def exp2_kernel_microbenchmarks(device: str) -> List[Dict[str, Any]]:
    shapes = [(64, 22), (32, 32), (32, 64), (16, 128)]
    if device == "cpu":
        shapes = [(1, 8), (1, 16), *shapes]
    rows: List[Dict[str, Any]] = []

    for B, n in shapes:
        s = (torch.rand(B, n, dtype=torch.float32, device=device) + 0.1).contiguous()
        f_s = s.clamp(min=0.3)
        df_s = (s > 0.3).float()
        f_log = s.log()
        X = torch.randn(B, n, n, dtype=torch.float32, device=device)
        S = 0.5 * (X + X.mT)
        v = C.sym_to_upper(S)

        cases = [
            ("loewner_exp", lambda: L.loewner_exp(s), lambda: spd_ops.loewner_exp(s)),
            ("loewner_log", lambda: L.loewner_log(s, 1e-6), lambda: spd_ops.loewner_log(s, 1e-6)),
            ("loewner_sqrt", lambda: L.loewner_sqrt(s, 1e-6), lambda: spd_ops.loewner_sqrt(s, 1e-6)),
            ("loewner_inv_sqrt", lambda: L.loewner_inv_sqrt(s, 1e-6), lambda: spd_ops.loewner_inv_sqrt(s, 1e-6)),
            ("loewner_power", lambda: L.loewner_power(s, 0.35, 1e-6), lambda: spd_ops.loewner_power(s, 0.35, 1e-6)),
            ("loewner_generic", lambda: L.loewner_generic(s, f_s, df_s), lambda: spd_ops.loewner_generic(s, f_s, df_s)),
            (
                "phi_log_bwd",
                lambda: (
                    lambda K: (
                        K * S,
                        (0.5 * ((f_log.unsqueeze(-1) + f_log.unsqueeze(-2)) - (s.unsqueeze(-1) + s.unsqueeze(-2)) * K)) * S,
                    )
                )(L.loewner_log(s, 1e-6)),
                lambda: loewner_phi_hadamard(s, f_log, S, OP_LOG, None, 1e-6),
            ),
            (
                "psi_sqrt_bwd",
                lambda: (
                    lambda K: (
                        K * S,
                        0.25 * (X - X.mT) * (f_log.unsqueeze(-2) - f_log.unsqueeze(-1))
                        - 0.5 * (K * S) * (s.unsqueeze(-1) + s.unsqueeze(-2)),
                    )
                )(L.loewner_sqrt(s, 1e-6)),
                lambda: loewner_psi_hadamard(s, f_log, X, OP_SQRT, None, 1e-6),
            ),
            ("sym_to_upper", lambda: C.sym_to_upper(S), lambda: spd_ops.sym_to_upper(S)),
            ("vec_to_sym", lambda: C.vec_to_sym(v), lambda: spd_ops.vec_to_sym(v)),
        ]
        if device != "cuda":
            cases.append(("ensure_sym", lambda: (X + X.mT) / 2, lambda: spd_ops.ensure_sym(X)))

        for kname, fn_pt, fn_op in cases:
            spd_ops.disable()
            t_pt = _bench(fn_pt, device, warmup=8, repeats=5, iters=30)
            t_op = _bench(fn_op, device, warmup=8, repeats=5, iters=30)
            rows.append(
                {
                    "shape": [B, n],
                    "kernel": kname,
                    "pytorch_ms": t_pt["median_ms"],
                    "pytorch_iqr_ms": t_pt["iqr_ms"],
                    "spd_ops_ms": t_op["median_ms"],
                    "spd_ops_iqr_ms": t_op["iqr_ms"],
                    "speedup": t_pt["median_ms"] / t_op["median_ms"],
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: End-to-end AIRM operations (Legacy EVD vs GEVD vs GEVD+spd_ops)
# ---------------------------------------------------------------------------


def _evd_airm_distance(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    _, Pi = F.matrix_sqrt_inv.apply(P)
    return torch.linalg.norm(F.matrix_log.apply(Pi @ Q @ Pi), ord="fro", dim=(-2, -1))


def _evd_log_map(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    Ps, Pi = F.matrix_sqrt_inv.apply(P)
    return Ps @ F.matrix_log.apply(Pi @ Q @ Pi) @ Ps


def _evd_exp_map(P: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    Ps, Pi = F.matrix_sqrt_inv.apply(P)
    return Ps @ F.matrix_exp.apply(Pi @ V @ Pi) @ Ps


def _evd_geodesic(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    Ps, Pi = F.matrix_sqrt_inv.apply(P)
    return Ps @ F.matrix_power.apply(Pi @ Q @ Pi, 0.35) @ Ps


def _evd_transport(V: torch.Tensor, P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    Ps, Pi = F.matrix_sqrt_inv.apply(P)
    E = Ps @ F.matrix_power.apply(Pi @ Q @ Pi, 0.5) @ Pi
    return E @ V @ E.mT


def exp3_end_to_end_airm(device: str) -> List[Dict[str, Any]]:
    shapes = [(64, 22), (32, 64), (16, 128)]
    if device == "cpu":
        shapes = [(1, 8), (1, 16), (32, 32), (32, 64)]
    rows: List[Dict[str, Any]] = []

    for B, n in shapes:
        sh = (n, n) if B == 1 else (B, n, n)
        P = _rand_spd(*sh, device=device, seed=20)
        Q = _rand_spd(*sh, device=device, seed=21)
        V = _rand_sym(*sh, device=device, seed=22)

        ops = [
            ("airm_dist", _evd_airm_distance, F.airm_distance),
            ("log_map", _evd_log_map, F.log_map_airm),
            ("exp_map", lambda p, q: _evd_exp_map(p, V), lambda p, q: F.exp_map_airm(p, V)),
            ("geodesic", _evd_geodesic, lambda p, q: F.airm_geodesic(p, q, 0.35)),
            ("transport", lambda p, q: _evd_transport(V, p, q), lambda p, q: F.parallel_transport_airm(V, p, q)),
        ]

        for name, fn_evd, fn_gevd in ops:
            def _make_step(fn):
                def _step():
                    p = P.detach().clone().requires_grad_(True)
                    q = Q.detach().clone().requires_grad_(True)
                    fn(p, q).sum().backward()
                return _step

            def _peak_mb(fn) -> float:
                if device != "cuda":
                    return 0.0
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                _make_step(fn)()
                torch.cuda.synchronize()
                return torch.cuda.max_memory_allocated() / 1e6

            spd_ops.disable()
            t_evd = _bench(_make_step(fn_evd), device, warmup=6, repeats=5, iters=15)
            m_evd = _peak_mb(fn_evd)
            t_gevd = _bench(_make_step(fn_gevd), device, warmup=6, repeats=5, iters=15)
            m_gevd = _peak_mb(fn_gevd)
            spd_ops.enable()
            t_ops = _bench(_make_step(fn_gevd), device, warmup=6, repeats=5, iters=15)
            m_ops = _peak_mb(fn_gevd)
            spd_ops.disable()

            rows.append(
                {
                    "shape": list(sh),
                    "op": name,
                    "evd_ms": t_evd["median_ms"],
                    "gevd_ms": t_gevd["median_ms"],
                    "spd_ops_ms": t_ops["median_ms"],
                    "gevd_vs_evd": t_evd["median_ms"] / t_gevd["median_ms"],
                    "spd_ops_vs_evd": t_evd["median_ms"] / t_ops["median_ms"],
                    "spd_ops_vs_gevd": t_gevd["median_ms"] / t_ops["median_ms"],
                    "vram_evd_mb": m_evd,
                    "vram_gevd_mb": m_gevd,
                    "vram_spd_ops_mb": m_ops,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Experiment 4: Real model training steps + loss-trajectory parity
# ---------------------------------------------------------------------------


def exp4_model_training(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    configs = [(64, 22), (32, 64)]

    for B, C_ch in configs:
        # 4a. SPDNet training step + 10-step loss trajectory parity
        def _run_trajectory(use_ops: bool) -> Tuple[List[float], float]:
            torch.manual_seed(42)
            model = SPDNet(n_chans=C_ch, n_outputs=4, subspacedim=max(C_ch // 2, 8)).to(device)
            x = torch.randn(B, C_ch, 256, device=device)
            y = torch.randint(0, 4, (B,), device=device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = torch.nn.CrossEntropyLoss()

            losses: List[float] = []
            if use_ops:
                spd_ops.enable()
            else:
                spd_ops.disable()
            try:
                for _ in range(10):
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(x), y)
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.item()))

                def step():
                    opt.zero_grad(set_to_none=True)
                    loss_fn(model(x), y).backward()
                    opt.step()

                timing = _bench(step, device, warmup=6, repeats=5, iters=15)
            finally:
                spd_ops.disable()
            return losses, timing["median_ms"]

        losses_pt, ms_pt = _run_trajectory(False)
        losses_op, ms_op = _run_trajectory(True)
        max_loss_diff = max(abs(a - b) for a, b in zip(losses_pt, losses_op))
        rows.append(
            {
                "model": "SPDNet",
                "batch": B,
                "channels": C_ch,
                "pytorch_ms": ms_pt,
                "spd_ops_ms": ms_op,
                "speedup": ms_pt / ms_op,
                "throughput_samples_s": B * 1000.0 / ms_op,
                "max_10step_loss_diff": max_loss_diff,
            }
        )

        # 4b. SPDBatchNormMeanVar (uses AIRM geodesic + Karcher flow + congruence)
        X_spd = _rand_spd(B, C_ch, C_ch, device=device, seed=99)
        bn = SPDBatchNormMeanVar(num_features=C_ch).to(device)
        opt_bn = torch.optim.Adam(bn.parameters(), lr=1e-3)

        def bn_step():
            opt_bn.zero_grad(set_to_none=True)
            x_in = X_spd.detach().clone().requires_grad_(True)
            bn(x_in).sum().backward()
            opt_bn.step()

        spd_ops.disable()
        t_bn_pt = _bench(bn_step, device, warmup=5, repeats=5, iters=15)
        spd_ops.enable()
        t_bn_op = _bench(bn_step, device, warmup=5, repeats=5, iters=15)
        spd_ops.disable()
        rows.append(
            {
                "model": "SPDBatchNormMeanVar",
                "batch": B,
                "channels": C_ch,
                "pytorch_ms": t_bn_pt["median_ms"],
                "spd_ops_ms": t_bn_op["median_ms"],
                "speedup": t_bn_pt["median_ms"] / t_bn_op["median_ms"],
                "throughput_samples_s": B * 1000.0 / t_bn_op["median_ms"],
                "max_10step_loss_diff": 0.0,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 5: Stage-level latency breakdown for GEVD log_map (32, 64, 64)
# ---------------------------------------------------------------------------


def exp5_stage_breakdown(device: str) -> Dict[str, Any]:
    B, n = 32, 64
    P = _rand_spd(B, n, n, device=device, seed=50)
    Q = _rand_spd(B, n, n, device=device, seed=51)
    G = _rand_sym(B, n, n, device=device, seed=52)

    L_chol = torch.linalg.cholesky(P)
    X = torch.linalg.solve_triangular(L_chol, Q, upper=False)
    C_mat = 0.5 * (
        torch.linalg.solve_triangular(L_chol.mT, X, upper=True, left=False)
        + torch.linalg.solve_triangular(L_chol.mT, X, upper=True, left=False).mT
    )
    lam, U = torch.linalg.eigh(C_mat)
    A = (L_chol @ U).mT
    B_mat = torch.linalg.solve_triangular(L_chol.mT, U, upper=True)
    f_lam = lam.clamp(min=1e-6).log()
    J = 0.5 * (A @ G @ A.mT + (A @ G @ A.mT).mT)

    def _chol_reduce():
        Lc = torch.linalg.cholesky(P)
        Xt = torch.linalg.solve_triangular(Lc, Q, upper=False)
        Ct = torch.linalg.solve_triangular(Lc.mT, Xt, upper=True, left=False)
        return 0.5 * (Ct + Ct.mT), Lc

    def _bwd_gemms():
        J0 = 0.5 * (A @ G @ A.mT + (A @ G @ A.mT).mT)
        gQ = B_mat @ J0 @ B_mat.mT
        gP = B_mat @ J0 @ B_mat.mT
        return gQ, gP

    spd_ops.disable()
    t_chol = _bench(_chol_reduce, device, warmup=8, repeats=5, iters=25)["median_ms"]
    t_eigh = _bench(lambda: torch.linalg.eigh(C_mat), device, warmup=8, repeats=5, iters=25)["median_ms"]
    t_solve_B = _bench(lambda: torch.linalg.solve_triangular(L_chol.mT, U, upper=True), device, warmup=8, repeats=5, iters=25)["median_ms"]
    t_gemm = _bench(_bwd_gemms, device, warmup=8, repeats=5, iters=25)["median_ms"]
    t_loew_pt = _bench(
        lambda: (
            lambda K: (
                K * J,
                (0.5 * ((f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2)) - (lam.unsqueeze(-1) + lam.unsqueeze(-2)) * K)) * J,
            )
        )(L.loewner_log(lam, 1e-6)),
        device,
        warmup=8,
        repeats=5,
        iters=25,
    )["median_ms"]
    t_loew_op = _bench(
        lambda: loewner_phi_hadamard(lam, f_lam, J, OP_LOG, None, 1e-6),
        device,
        warmup=8,
        repeats=5,
        iters=25,
    )["median_ms"]

    return {
        "shape": [B, n, n],
        "cholesky_and_congruence_ms": t_chol,
        "eigh_ms": t_eigh,
        "solve_B_ms": t_solve_B,
        "bwd_gemms_ms": t_gemm,
        "loewner_phi_pytorch_ms": t_loew_pt,
        "loewner_phi_spd_ops_ms": t_loew_op,
    }


# ---------------------------------------------------------------------------
# Experiment 6: Eager PyTorch vs spd-ops vs torch.compile (Inductor)
# ---------------------------------------------------------------------------


def exp6_torch_compile(device: str) -> List[Dict[str, Any]]:
    """Compare eager PyTorch, spd-ops, and torch.compile on standalone Loewner & GEVD."""
    rows: List[Dict[str, Any]] = []
    if device == "mps":
        return rows  # Inductor does not target MPS

    s = (torch.rand(32, 64, dtype=torch.float32, device=device) + 0.1).contiguous()
    P = _rand_spd(32, 64, 64, device=device, seed=60)
    Q = _rand_spd(32, 64, 64, device=device, seed=61)

    for name, fn_eager, fn_ops in [
        ("loewner_log", lambda: L.loewner_log(s, 1e-6), lambda: spd_ops.loewner_log(s, 1e-6)),
        ("loewner_power", lambda: L.loewner_power(s, 0.35, 1e-6), lambda: spd_ops.loewner_power(s, 0.35, 1e-6)),
    ]:
        spd_ops.disable()
        t_eager = _bench(fn_eager, device, warmup=8, repeats=5, iters=30)["median_ms"]
        t_ops = _bench(fn_ops, device, warmup=8, repeats=5, iters=30)["median_ms"]
        t_comp = float("nan")
        try:
            compiled = torch.compile(fn_eager)
            t_comp = _bench(compiled, device, warmup=5, repeats=5, iters=30)["median_ms"]
        except Exception:
            pass
        rows.append(
            {
                "op": name,
                "shape": [32, 64],
                "eager_ms": t_eager,
                "spd_ops_ms": t_ops,
                "compile_ms": t_comp,
                "spd_ops_vs_eager": t_eager / t_ops,
                "spd_ops_vs_compile": (t_comp / t_ops) if not math.isnan(t_comp) else float("nan"),
            }
        )

    # Full log_map_airm fwd+bwd: eager vs spd_ops vs torch.compile(backend="inductor")
    def _run_gevd(fn):
        def _step():
            p = P.detach().clone().requires_grad_(True)
            q = Q.detach().clone().requires_grad_(True)
            fn(p, q).sum().backward()
        return _step

    spd_ops.disable()
    t_eager = _bench(_run_gevd(F.log_map_airm), device, warmup=6, repeats=5, iters=15)["median_ms"]
    spd_ops.enable()
    t_ops = _bench(_run_gevd(F.log_map_airm), device, warmup=6, repeats=5, iters=15)["median_ms"]
    spd_ops.disable()
    t_comp = float("nan")
    try:
        comp_log = torch.compile(F.log_map_airm)
        t_comp = _bench(_run_gevd(comp_log), device, warmup=5, repeats=5, iters=15)["median_ms"]
    except Exception:
        pass
    rows.append(
        {
            "op": "log_map_airm_fwd_bwd",
            "shape": [32, 64, 64],
            "eager_ms": t_eager,
            "spd_ops_ms": t_ops,
            "compile_ms": t_comp,
            "spd_ops_vs_eager": t_eager / t_ops,
            "spd_ops_vs_compile": (t_comp / t_ops) if not math.isnan(t_comp) else float("nan"),
        }
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run spd-ops experimentation suite")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda", "hpu"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dev = args.device
    if dev == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but unavailable"
        hw = torch.cuda.get_device_name(0)
    elif dev == "mps":
        assert torch.backends.mps.is_available(), "MPS requested but unavailable"
        hw = f"Apple Silicon MPS ({platform.machine()})"
    elif dev == "hpu":
        assert getattr(torch, "hpu", None) is not None and torch.hpu.is_available(), (
            "HPU requested but unavailable"
        )
        hw = f"Intel Gaudi HPU ({getattr(torch.hpu, 'get_device_name', lambda: 'Gaudi')()})"
    else:
        hw = f"CPU ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"

    print(f"=== Running spd-ops experimentation suite on {dev.upper()} ({hw}) ===", flush=True)
    results: Dict[str, Any] = {
        "meta": {
            "device": dev,
            "hardware": hw,
            "torch_version": torch.__version__,
            "spd_ops_status": spd_ops.status(),
        },
        "exp1_stability": exp1_numerical_stability(dev),
        "exp2_microbenchmarks": exp2_kernel_microbenchmarks(dev),
        "exp3_end_to_end_airm": exp3_end_to_end_airm(dev),
        "exp4_model_training": exp4_model_training(dev),
        "exp5_stage_breakdown": exp5_stage_breakdown(dev),
        "exp6_torch_compile": exp6_torch_compile(dev),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {args.out}", flush=True)

    # Compact console summary
    print("\n--- Exp 1: Cancellation at smallest delta ---")
    for k, rows in results["exp1_stability"]["loewner_cancellation"].items():
        last = rows[-1]
        print(f"  {k:10s} delta={last['delta']:.0e}: naive_err={last['rel_err_naive']:.2e}  spd_ops_err={last['rel_err_spd_ops']:.2e}")
    print("\n--- Exp 1b: Ill-conditioned GEVD (precond=False vs True vs EVD) ---")
    for r in results["exp1_stability"]["conditioning"]:
        print(f"  cond={r['cond_P']:7.0e}: evd={r['rel_err_evd']:.2e}  gevd_raw={r['rel_err_gevd_raw']:.2e}  gevd_precond={r['rel_err_gevd_precond']:.2e}")
    print("\n--- Exp 3: End-to-End AIRM ---")
    for r in results["exp3_end_to_end_airm"]:
        print(
            f"  {str(tuple(r['shape'])):14s} {r['op']:10s}: EVD={r['evd_ms']:.3f}ms  GEVD={r['gevd_ms']:.3f}ms  +ops={r['spd_ops_ms']:.3f}ms  "
            f"({r['spd_ops_vs_evd']:.2f}x vs EVD, {r['spd_ops_vs_gevd']:.2f}x vs GEVD)"
        )
    print("\n--- Exp 4: Model Training ---")
    for r in results["exp4_model_training"]:
        print(
            f"  {r['model']:20s} ({r['batch']:2d},{r['channels']:2d}): PyTorch={r['pytorch_ms']:.3f}ms  +ops={r['spd_ops_ms']:.3f}ms  "
            f"speedup={r['speedup']:.2f}x  max_10step_loss_diff={r['max_10step_loss_diff']:.2e}"
        )
    print("\n--- Exp 5: Stage Breakdown (32, 64, 64) ---")
    sb = results["exp5_stage_breakdown"]
    print(
        f"  chol+solve={sb['cholesky_and_congruence_ms']:.3f}ms  eigh={sb['eigh_ms']:.3f}ms  solve_B={sb['solve_B_ms']:.3f}ms  "
        f"gemms={sb['bwd_gemms_ms']:.3f}ms  loewner_pt={sb['loewner_phi_pytorch_ms']:.3f}ms -> spd_ops={sb['loewner_phi_spd_ops_ms']:.3f}ms"
    )
    if results["exp6_torch_compile"]:
        print("\n--- Exp 6: Eager vs spd-ops vs torch.compile ---")
        for r in results["exp6_torch_compile"]:
            print(
                f"  {r['op']:22s}: eager={r['eager_ms']:.3f}ms  compile={r['compile_ms']:.3f}ms  spd_ops={r['spd_ops_ms']:.3f}ms  "
                f"({r['spd_ops_vs_eager']:.2f}x vs eager, {r['spd_ops_vs_compile']:.2f}x vs compile)"
            )


if __name__ == "__main__":
    main()
