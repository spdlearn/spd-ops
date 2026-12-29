# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Native Intel Gaudi HPU backend for ``spd_ops`` (SynapseAI eager, ``hpu_backend`` compile & lazy).

Provides four HPU-specific accelerations:
1. Zero-scatter cached ``index_select`` kernels for ``sym_to_upper`` and ``vec_to_sym``
   (forward & backward), replacing per-call ``triu_indices``, ``masked_fill_``, and
   4 in-place 2-D scatter/index_put ops with 1-D TPC gathers.
2. ``hpu_backend``-fused single-recipe Loewner and Proposition 2/3 Hadamard pullbacks
   with ``bfloat16`` autocast protection (preventing 7-bit mantissa cancellation on
   eigenvalue differences ``lambda_i - lambda_j``).
3. Automatic 3-D batch flattening for 4-D/5-D SPD token tensors inside GEVD
   (preventing Synapse ``synStatus 30`` section-validation failures on high-rank
   Cholesky/triangular solves and hitting 3-D TPC ``jacobi_eigh`` / ``tri_solve`` fast paths).
4. Optional reversible auto-wiring of ``hpu_ops.enable()`` before first HPU use so
   Gaudi2 TPC ``liblinalg_tpc.so`` kernels register cleanly on ``GC_KERNEL_PATH``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
from math import sqrt
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

OP_EXP = 0
OP_LOG = 1
OP_SQRT = 2
OP_INV_SQRT = 3
OP_POWER = 4


def _detect_hpu() -> bool:
    try:
        hpu = getattr(torch, "hpu", None)
        return bool(
            hpu is not None
            and callable(getattr(hpu, "is_available", None))
            and hpu.is_available()
        )
    except Exception:  # pragma: no cover
        return False


HPU_AVAILABLE: bool = _detect_hpu()
HPU_OPS_INSTALLED: bool = importlib.util.find_spec("hpu_ops") is not None

# Test-only flag allowing CI CPU runners to exercise every HPU kernel path bit-for-bit.
_HPU_STANDIN_CPU: bool = False

_TRI_INDEX_CACHE: Dict[Tuple[torch.device, int, bool], Tuple[torch.Tensor, ...]] = {}
_TRI_SCALE_CACHE: Dict[
    Tuple[torch.device, torch.dtype, int, bool], Tuple[torch.Tensor, ...]
] = {}
_COMPILED_HPU_CACHE: Dict[Tuple[Any, ...], Callable[..., Any]] = {}


def is_hpu_tensor(t: torch.Tensor) -> bool:
    return t.device.type == "hpu" or (_HPU_STANDIN_CPU and t.device.type == "cpu")


def _no_hpu_autocast(device_type: str) -> contextlib.AbstractContextManager[None]:
    """Keep float32 precision inside spectral & GEVD math without Dynamo graph breaks."""
    if torch.compiler.is_compiling():
        return contextlib.nullcontext()
    if device_type == "hpu" and torch.is_autocast_enabled("hpu"):
        return torch.autocast("hpu", enabled=False)
    if _HPU_STANDIN_CPU and device_type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.autocast("cpu", enabled=False)
    return contextlib.nullcontext()


def maybe_enable_hpu_ops() -> Optional[Callable[[], None]]:
    """Enable ``hpu_ops`` if installed and not yet active; return its ``undo`` callable or ``None``."""
    if not (HPU_AVAILABLE and HPU_OPS_INSTALLED):
        return None
    if os.environ.get("SPD_OPS_DISABLE_HPU_OPS", "").lower() in ("1", "true", "yes"):
        return None
    try:
        import hpu_ops  # type: ignore[import-not-found]

        st = getattr(hpu_ops, "_STATE", None)
        if st is not None and getattr(st, "enabled", False):
            return None
        undo = hpu_ops.enable()
        return undo if callable(undo) else None
    except Exception:  # pragma: no cover
        return None


# ---------------------------------------------------------------------------
# 1. Cached zero-scatter 1-D index_select tables for sym_to_upper / vec_to_sym
# ---------------------------------------------------------------------------


def _get_tri_indices(
    device: torch.device, n: int, upper: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(tri_idx, trans_idx, gather_sym_idx, pad_bwd_idx, is_off_cpu)`` on ``device``."""
    key = (device, n, upper)
    cached = _TRI_INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    ixs = (
        torch.triu_indices(n, n, offset=0, device="cpu")
        if upper
        else torch.tril_indices(n, n, offset=0, device="cpu")
    )
    rows, cols = ixs[0], ixs[1]
    m = rows.numel()
    tri_idx_cpu = rows * n + cols
    trans_idx_cpu = cols * n + rows
    is_off_cpu = rows != cols

    grid_i = torch.arange(n, dtype=torch.long).unsqueeze(1).expand(n, n)
    grid_j = torch.arange(n, dtype=torch.long).unsqueeze(0).expand(n, n)
    if upper:
        r = torch.minimum(grid_i, grid_j)
        c = torch.maximum(grid_i, grid_j)
        k_sym = (r * (2 * n - r - 1)) // 2 + c
        in_tri = grid_i <= grid_j
        k_tri = (grid_i * (2 * n - grid_i - 1)) // 2 + grid_j
    else:
        r = torch.maximum(grid_i, grid_j)
        c = torch.minimum(grid_i, grid_j)
        k_sym = (r * (r + 1)) // 2 + c
        in_tri = grid_j <= grid_i
        k_tri = (grid_i * (grid_i + 1)) // 2 + grid_j

    gather_sym_cpu = k_sym.reshape(-1)
    pad_bwd_cpu = torch.where(in_tri, k_tri, torch.full_like(k_tri, m)).reshape(-1)

    res = (
        tri_idx_cpu.to(device=device),
        trans_idx_cpu.to(device=device),
        gather_sym_cpu.to(device=device),
        pad_bwd_cpu.to(device=device),
        is_off_cpu,
    )
    _TRI_INDEX_CACHE[key] = res
    return res


def _get_tri_scales(
    device: torch.device, dtype: torch.dtype, n: int, upper: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(fwd_scale, inv_scale, bwd_preserve_scale, bwd_raw_scale)`` on ``(device, dtype)``."""
    key = (device, dtype, n, upper)
    cached = _TRI_SCALE_CACHE.get(key)
    if cached is not None:
        return cached

    _, _, _, _, is_off_cpu = _get_tri_indices(device, n, upper)
    s2 = sqrt(2.0)
    inv_s2 = 1.0 / s2

    t_one = torch.tensor(1.0, dtype=dtype)
    t_half = torch.tensor(0.5, dtype=dtype)
    fwd_cpu = torch.where(is_off_cpu, torch.tensor(s2, dtype=dtype), t_one)
    inv_cpu = torch.where(is_off_cpu, torch.tensor(inv_s2, dtype=dtype), t_one)
    bwd_pres_cpu = torch.where(is_off_cpu, torch.tensor(inv_s2, dtype=dtype), t_half)
    bwd_raw_cpu = torch.where(is_off_cpu, t_one, t_half)

    res = (
        fwd_cpu.to(device=device),
        inv_cpu.to(device=device),
        bwd_pres_cpu.to(device=device),
        bwd_raw_cpu.to(device=device),
    )
    _TRI_SCALE_CACHE[key] = res
    return res


def sym_to_upper_hpu(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
    n = X.shape[-1]
    if n == 0 or X.numel() == 0:
        m = n * (n + 1) // 2
        return X.new_empty((*X.shape[:-2], m))
    with _no_hpu_autocast(X.device.type):
        tri_idx, _, _, _, _ = _get_tri_indices(X.device, n, upper)
        out = X.flatten(-2).index_select(-1, tri_idx)
        if preserve_norm:
            fwd_scale, _, _, _ = _get_tri_scales(X.device, X.dtype, n, upper)
            out = out * fwd_scale
        return out


def sym_to_upper_bwd_hpu(
    grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if n == 0 or grad_out.numel() == 0:
        return grad_out.new_zeros((*grad_out.shape[:-1], n, n))
    with _no_hpu_autocast(grad_out.device.type):
        _, _, _, pad_bwd_idx, _ = _get_tri_indices(grad_out.device, n, upper)
        vals = grad_out
        if preserve_norm:
            fwd_scale, _, _, _ = _get_tri_scales(grad_out.device, grad_out.dtype, n, upper)
            vals = vals * fwd_scale
        padded = F.pad(vals, (0, 1), value=0.0)
        return padded.index_select(-1, pad_bwd_idx).unflatten(-1, (n, n))


def vec_to_sym_hpu(
    v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if n == 0 or v.numel() == 0:
        return v.new_empty((*v.shape[:-1], n, n))
    with _no_hpu_autocast(v.device.type):
        _, _, gather_sym_idx, _, _ = _get_tri_indices(v.device, n, upper)
        vals = v
        if preserve_norm:
            _, inv_scale, _, _ = _get_tri_scales(v.device, v.dtype, n, upper)
            vals = vals * inv_scale
        return vals.index_select(-1, gather_sym_idx).unflatten(-1, (n, n))


def vec_to_sym_bwd_hpu(
    grad_X: torch.Tensor, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    n = grad_X.shape[-1]
    m = n * (n + 1) // 2
    if n == 0 or grad_X.numel() == 0:
        return grad_X.new_empty((*grad_X.shape[:-2], m))
    with _no_hpu_autocast(grad_X.device.type):
        tri_idx, trans_idx, _, _, _ = _get_tri_indices(grad_X.device, n, upper)
        _, _, bwd_pres, bwd_raw = _get_tri_scales(grad_X.device, grad_X.dtype, n, upper)
        gf = grad_X.flatten(-2)
        sym_sum = gf.index_select(-1, tri_idx) + gf.index_select(-1, trans_idx)
        return sym_sum * (bwd_pres if preserve_norm else bwd_raw)


# ---------------------------------------------------------------------------
# 2. Autocast-safe & hpu_backend-fusable Loewner & Proposition 2/3 pullbacks
# ---------------------------------------------------------------------------


def _divided_diff_tensor(
    s: torch.Tensor,
    op: int,
    f_pre: Optional[torch.Tensor],
    exp_t: Optional[torch.Tensor],
    scalar_exp: Optional[float],
    has_thresh: bool,
    thresh_val: float,
) -> torch.Tensor:
    """Zero-host-sync, bitwise-symmetric tensor Loewner core for HPU graph fusion."""
    a = s.unsqueeze(-1)
    b = s.unsqueeze(-2)
    is_nan = torch.isnan(a) | torch.isnan(b)
    hi = torch.maximum(a, b)
    lo = torch.minimum(a, b)

    if op == OP_EXP:
        d = lo - hi
        is_eq = d == 0
        safe_d = torch.where(is_eq, 1.0, d)
        es = f_pre if f_pre is not None else torch.exp(s)
        exp_hi = torch.maximum(es.unsqueeze(-1), es.unsqueeze(-2))
        K = torch.where(is_eq, exp_hi, exp_hi * (torch.expm1(safe_d) / safe_d))
        return torch.where(is_nan, a + b, K)

    s_c = s.clamp(min=thresh_val) if has_thresh else s
    hi_c = hi.clamp(min=thresh_val) if has_thresh else hi
    lo_c = lo.clamp(min=thresh_val) if has_thresh else lo
    diff = hi - lo
    diff_c = hi_c - lo_c
    is_eq = diff == 0
    safe_diff = torch.where(is_eq, 1.0, diff)

    if op == OP_SQRT or op == OP_INV_SQRT:
        rt = f_pre if (f_pre is not None and op == OP_SQRT) else s_c.sqrt()
        rt_i = rt.unsqueeze(-1)
        rt_j = rt.unsqueeze(-2)
        base = (
            1.0 / (rt_i + rt_j)
            if op == OP_SQRT
            else -1.0 / ((rt_i * rt_j) * (rt_i + rt_j))
        )
        if has_thresh:
            scale = (diff_c / safe_diff)
            scale = torch.where(lo > thresh_val, 1.0, scale)
            scale = torch.where(hi <= thresh_val, 0.0, scale)
            K = base * scale
        else:
            K = base
        return torch.where(is_nan, a + b, K)

    if op == OP_LOG:
        w = diff_c / lo_c
        w_fin = torch.isfinite(w)
        safe_w = torch.where(w_fin, w, 0.0)
        log_s = f_pre if f_pre is not None else s_c.log()
        fallback = (log_s.unsqueeze(-1) - log_s.unsqueeze(-2)).abs()
        num = torch.where(w_fin, torch.log1p(safe_w), fallback)
        K = torch.where(is_eq, (1.0 / hi_c), num / safe_diff)
        if has_thresh:
            K = torch.where(hi <= thresh_val, 0.0, K)
        return torch.where(is_nan, a + b, K)

    # OP_POWER
    if scalar_exp is not None:
        if scalar_exp == 0.0:
            return torch.where(is_nan, a + b, torch.zeros_like(hi))
        p_1d: Any = float(scalar_exp)
        p_2d: Any = float(scalar_exp)
    else:
        assert exp_t is not None
        p_1d = exp_t.reshape(*s.shape[:-1], 1) if exp_t.numel() > 1 else exp_t.reshape(())
        p_2d = p_1d.unsqueeze(-1) if isinstance(p_1d, torch.Tensor) and p_1d.ndim > 0 else p_1d

    s_pow = f_pre if f_pre is not None else s_c.pow(p_1d)
    sp_a = s_pow.unsqueeze(-1)
    sp_b = s_pow.unsqueeze(-2)
    a_ge_b = a >= b
    lo_pow = torch.where(a_ge_b, sp_b, sp_a)
    hi_pow = torch.where(a_ge_b, sp_a, sp_b)

    w = diff_c / lo_c
    w_fin = torch.isfinite(w)
    safe_w = torch.where(w_fin, w, 0.0)
    stable = (lo_pow * torch.expm1(p_2d * torch.log1p(safe_w))) / safe_diff
    use_stable = w_fin & torch.isfinite(stable)
    off = torch.where(use_stable, stable, (hi_pow - lo_pow) / safe_diff)
    diag = (p_1d * s_c.pow(p_1d - 1.0)).unsqueeze(-1)
    K = torch.where(is_eq, diag, off)
    if has_thresh:
        K = torch.where(hi <= thresh_val, 0.0, K)
    if scalar_exp is None:
        K = torch.where(p_2d == 0.0, 0.0, K)
    return torch.where(is_nan, a + b, K)


def _generic_divided_diff_tensor(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    a = s.unsqueeze(-1)
    b = s.unsqueeze(-2)
    den = a - b
    is_eq = den.abs() <= eps * torch.maximum(a.abs(), b.abs())
    num = s_modified.unsqueeze(-1) - s_modified.unsqueeze(-2)
    avg_deriv = 0.5 * (s_derivative.unsqueeze(-1) + s_derivative.unsqueeze(-2))
    safe_den = torch.where(is_eq, 1.0, den)
    return torch.where(is_eq, avg_deriv, num / safe_den)


def _maybe_hpu_fuse(key: Tuple[Any, ...], fn: Callable[..., Any], device_type: str) -> Callable[..., Any]:
    """Compile elementwise HPU pullback graphs into one Synapse TPC recipe when opt-in enabled.

    Defaults to off (``SPD_OPS_HPU_FUSE=0``) because wrapping inner custom-op / backward
    pullbacks in a nested ``torch.compile(..., backend="hpu_backend")`` adds graph-break
    and recipe-launch overhead inside an outer compiled model on Gaudi2. Set
    ``SPD_OPS_HPU_FUSE=1`` to opt in for uncompiled eager workloads.
    """
    if (
        device_type != "hpu"
        or os.environ.get("PT_HPU_LAZY_MODE", "0") != "0"
        or os.environ.get("SPD_OPS_HPU_FUSE", "0").lower() not in ("1", "true", "yes")
        or torch.compiler.is_compiling()
    ):
        return fn
    cached = _COMPILED_HPU_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        compiled = torch.compile(fn, backend="hpu_backend")
        _COMPILED_HPU_CACHE[key] = compiled
        return compiled
    except Exception:  # pragma: no cover
        _COMPILED_HPU_CACHE[key] = fn
        return fn


def loewner_matrix_hpu(
    s: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    scalar_exp: Optional[float] = None,
) -> torch.Tensor:
    if s.shape[-1] == 0 or s.numel() == 0:
        return s.new_empty((*s.shape, s.shape[-1]))
    with _no_hpu_autocast(s.device.type):
        return _divided_diff_tensor(
            s, op, None, exp_t, scalar_exp, has_thresh, thresh_val
        )


def loewner_generic_hpu(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if s.shape[-1] == 0 or s.numel() == 0:
        return s.new_empty((*s.shape, s.shape[-1]))
    runner = _maybe_hpu_fuse(
        ("generic", eps),
        lambda s_i, sm_i, sd_i: _generic_divided_diff_tensor(s_i, sm_i, sd_i, eps),
        s.device.type,
    )
    with _no_hpu_autocast(s.device.type):
        return runner(s, s_modified, s_derivative)


def loewner_generic_hadamard_hpu(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    G: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if s.shape[-1] == 0 or s.numel() == 0:
        return torch.empty_like(G)
    runner = _maybe_hpu_fuse(
        ("generic_hadamard", eps),
        lambda s_i, sm_i, sd_i, g_i: _generic_divided_diff_tensor(s_i, sm_i, sd_i, eps) * g_i,
        s.device.type,
    )
    with _no_hpu_autocast(s.device.type):
        return runner(s, s_modified, s_derivative, G)


def loewner_hadamard_hpu(
    s: torch.Tensor,
    G: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    scalar_exp: Optional[float] = None,
) -> torch.Tensor:
    if s.shape[-1] == 0 or s.numel() == 0:
        return torch.empty_like(G)

    def _impl(s_in: torch.Tensor, G_in: torch.Tensor, e_in: Optional[torch.Tensor]) -> torch.Tensor:
        K = _divided_diff_tensor(s_in, op, None, e_in, scalar_exp, has_thresh, thresh_val)
        return K * G_in

    key = ("hadamard", op, has_thresh, thresh_val, scalar_exp, exp_t is not None)
    runner = _maybe_hpu_fuse(key, _impl, s.device.type)
    with _no_hpu_autocast(s.device.type):
        return runner(s, G, exp_t)


def loewner_phi_hadamard_hpu(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    J: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    need_Q: bool,
    need_P: bool,
    scalar_exp: Optional[float] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if lam.shape[-1] == 0 or lam.numel() == 0 or (not need_Q and not need_P):
        return (
            torch.empty_like(J) if need_Q else None,
            torch.empty_like(J) if need_P else None,
        )

    def _impl(
        lam_in: torch.Tensor,
        flam_in: torch.Tensor,
        J_in: torch.Tensor,
        e_in: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        f_pre = None if op == OP_INV_SQRT else flam_in
        K = _divided_diff_tensor(
            lam_in, op, f_pre, e_in, scalar_exp, has_thresh, thresh_val
        )
        KJ = K * J_in if need_Q else None
        ZJ = None
        if need_P:
            Z_gen = 0.5 * (
                (flam_in.unsqueeze(-1) + flam_in.unsqueeze(-2))
                - (lam_in.unsqueeze(-1) + lam_in.unsqueeze(-2)) * K
            )
            if op == OP_SQRT:
                Z_exact = (flam_in.unsqueeze(-1) * flam_in.unsqueeze(-2)) * K
                if has_thresh:
                    lo = torch.minimum(lam_in.unsqueeze(-1), lam_in.unsqueeze(-2))
                    Z = torch.where(lo > thresh_val, Z_exact, Z_gen)
                else:
                    Z = Z_exact
            else:
                Z = Z_gen
            ZJ = Z * J_in
        return KJ, ZJ

    key = ("phi", op, has_thresh, thresh_val, need_Q, need_P, scalar_exp, exp_t is not None)
    runner = _maybe_hpu_fuse(key, _impl, lam.device.type)
    with _no_hpu_autocast(lam.device.type):
        return runner(lam, f_lam, J, exp_t)


def loewner_psi_hadamard_hpu(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    J: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    need_Q: bool,
    need_P: bool,
    scalar_exp: Optional[float] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if lam.shape[-1] == 0 or lam.numel() == 0 or (not need_Q and not need_P):
        return (
            torch.empty_like(J) if need_Q else None,
            torch.empty_like(J) if need_P else None,
        )

    def _impl(
        lam_in: torch.Tensor,
        flam_in: torch.Tensor,
        J_in: torch.Tensor,
        e_in: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        f_pre = None if op == OP_INV_SQRT else flam_in
        K = _divided_diff_tensor(
            lam_in, op, f_pre, e_in, scalar_exp, has_thresh, thresh_val
        )
        H = K * (0.5 * (J_in + J_in.mT))
        W = None
        if need_P:
            W = 0.25 * (J_in - J_in.mT) * (
                flam_in.unsqueeze(-2) - flam_in.unsqueeze(-1)
            ) - 0.5 * H * (lam_in.unsqueeze(-1) + lam_in.unsqueeze(-2))
        return (H if need_Q else None), W

    key = ("psi", op, has_thresh, thresh_val, need_Q, need_P, scalar_exp, exp_t is not None)
    runner = _maybe_hpu_fuse(key, _impl, lam.device.type)
    with _no_hpu_autocast(lam.device.type):
        return runner(lam, f_lam, J, exp_t)


# ---------------------------------------------------------------------------
# 3. 3-D Flattened HPU GEVD (prevents 4D/5D synStatus 30 & hits 3-D TPC eigh/tri_solve)
# ---------------------------------------------------------------------------


def hpu_cholesky(X: torch.Tensor) -> torch.Tensor:
    """Sync-free Cholesky on HPU via ``cholesky_ex(..., check_errors=False)``.

    Avoids the blocking ``aten::_linalg_check_errors`` device-to-host sync inside
    ``torch.linalg.cholesky`` on Gaudi2, routing directly to ``hpu_ops::cholesky_ex_card``.
    On non-HPU devices, delegates to ``torch.linalg.cholesky`` unchanged.
    """
    if is_hpu_tensor(X):
        L, _ = torch.linalg.cholesky_ex(X, check_errors=False)
        return L
    return torch.linalg.cholesky(X)


def _hpu_cholesky_reduce_3d(
    P_3d: torch.Tensor, Q_3d: torch.Tensor, *, precond: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Sync-free 3-D Cholesky congruence reduction on HPU."""
    from spd_learn.functional.numerical import get_epsilon

    P_sym = 0.5 * (P_3d + P_3d.mT)
    Q_sym = 0.5 * (Q_3d + Q_3d.mT)
    d = d_inv = None
    if precond:
        diag_floor = get_epsilon(P_sym.dtype, "eigval_sqrt")
        d_inv = P_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).sqrt()
        d = d_inv.reciprocal()
        scale = d.unsqueeze(-1) * d.unsqueeze(-2)
        P_work = P_sym * scale
        Q_work = Q_sym * scale
    else:
        P_work, Q_work = P_sym, Q_sym
    L = hpu_cholesky(P_work)
    n = L.shape[-1]
    eye = torch.eye(n, dtype=L.dtype, device=L.device).expand_as(L)
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)
    C = Linv @ Q_work @ Linv.mT
    C = 0.5 * (C + C.mT)
    return L, C, d, d_inv


def hpu_gevd_3d(
    P: torch.Tensor,
    Q: torch.Tensor,
    orig_gevd: Callable[..., Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    *,
    precond: bool = False,
    compute_B: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run sync-free GEVD on contiguous 3-D ``[N, n, n]`` batches on HPU with autocast disabled."""
    with _no_hpu_autocast(P.device.type):
        lead = torch.broadcast_shapes(P.shape[:-2], Q.shape[:-2])
        n = Q.shape[-1]
        if P.ndim == 2 and Q.ndim == 2:
            L, C, d, d_inv = _hpu_cholesky_reduce_3d(
                P.unsqueeze(0), Q.unsqueeze(0), precond=precond
            )
            lam, U = torch.linalg.eigh(C)
            A = (L @ U).mT
            if d_inv is not None:
                A = A * d_inv.unsqueeze(-2)
            B = None
            if compute_B:
                B = torch.linalg.solve_triangular(L.mT, U, upper=True)
                if d is not None:
                    B = d.unsqueeze(-1) * B
                B = B.squeeze(0)
            return lam.squeeze(0), A.squeeze(0), B

        P_3d = P.expand(*lead, n, n).reshape(-1, n, n)
        Q_3d = Q.expand(*lead, n, n).reshape(-1, n, n)
        L_3d, C_3d, d_3d, d_inv_3d = _hpu_cholesky_reduce_3d(P_3d, Q_3d, precond=precond)
        lam_3d, U_3d = torch.linalg.eigh(C_3d)
        A_3d = (L_3d @ U_3d).mT
        if d_inv_3d is not None:
            A_3d = A_3d * d_inv_3d.unsqueeze(-2)
        B = None
        if compute_B:
            B_3d = torch.linalg.solve_triangular(L_3d.mT, U_3d, upper=True)
            if d_3d is not None:
                B_3d = d_3d.unsqueeze(-1) * B_3d
            B = B_3d.reshape(*lead, n, n)
        lam = lam_3d.reshape(*lead, n)
        A = A_3d.reshape(*lead, n, n)
        return lam, A, B


def hpu_gevd_eigvals_3d(
    P: torch.Tensor,
    Q: torch.Tensor,
    orig_gevd_eigvals: Callable[..., torch.Tensor],
    *,
    precond: bool = False,
) -> torch.Tensor:
    """Run sync-free eigenvalue-only GEVD on contiguous 3-D ``[N, n, n]`` batches on HPU."""
    with _no_hpu_autocast(P.device.type):
        lead = torch.broadcast_shapes(P.shape[:-2], Q.shape[:-2])
        n = Q.shape[-1]
        if P.ndim == 2 and Q.ndim == 2:
            _, C, _, _ = _hpu_cholesky_reduce_3d(
                P.unsqueeze(0), Q.unsqueeze(0), precond=precond
            )
            return torch.linalg.eigvalsh(C).squeeze(0)
        P_3d = P.expand(*lead, n, n).reshape(-1, n, n)
        Q_3d = Q.expand(*lead, n, n).reshape(-1, n, n)
        _, C_3d, _, _ = _hpu_cholesky_reduce_3d(P_3d, Q_3d, precond=precond)
        return torch.linalg.eigvalsh(C_3d).reshape(*lead, n)


# ---------------------------------------------------------------------------
# 4. Zero-sync, 3-D flattened, out-of-place HPU Log-Cholesky (prevents synStatus 30)
# ---------------------------------------------------------------------------


class _CholeskyLogHPUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X: torch.Tensor, threshold: float) -> torch.Tensor:
        with _no_hpu_autocast(X.device.type):
            n = X.shape[-1]
            X_sym = 0.5 * (X + X.mT)
            if X_sym.ndim > 3:
                L = hpu_cholesky(X_sym.reshape(-1, n, n)).reshape_as(X_sym)
            else:
                L = hpu_cholesky(X_sym)
            diag_L = torch.diagonal(L, dim1=-2, dim2=-1)
            log_diag = diag_L.clamp(min=threshold).log()
            eye_mask = torch.eye(n, dtype=torch.bool, device=L.device)
            out = torch.where(eye_mask, torch.diag_embed(log_diag), L.tril(-1))
            ctx.save_for_backward(L)
            ctx.threshold = threshold
            return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (L,) = ctx.saved_tensors
        with _no_hpu_autocast(L.device.type):
            n = L.shape[-1]
            diag_L = torch.diagonal(L, dim1=-2, dim2=-1)
            grad_log_diag = torch.diagonal(grad_output, dim1=-2, dim2=-1)
            grad_diag_L = torch.where(
                diag_L > ctx.threshold,
                grad_log_diag / diag_L.clamp(min=ctx.threshold),
                0.0,
            )
            eye_mask = torch.eye(n, dtype=torch.bool, device=L.device)
            grad_L = torch.where(eye_mask, torch.diag_embed(grad_diag_L), grad_output.tril(-1))
            phi_raw = (L.mT @ grad_L).tril()
            Phi_S = torch.where(eye_mask, 0.5 * phi_raw, phi_raw)
            if L.ndim > 3:
                L_3d = L.reshape(-1, n, n)
                Phi_3d = Phi_S.reshape(-1, n, n)
                temp_3d = torch.linalg.solve_triangular(L_3d.mT, Phi_3d, upper=True)
                # Replace right-solve `temp @ L^{-1}` (`left=False`) with `left=True` on transpose:
                grad_3d = torch.linalg.solve_triangular(L_3d.mT, temp_3d.mT, upper=True).mT
                grad_X = grad_3d.reshape_as(L)
            else:
                temp = torch.linalg.solve_triangular(L.mT, Phi_S, upper=True)
                grad_X = torch.linalg.solve_triangular(L.mT, temp.mT, upper=True).mT
            return 0.5 * (grad_X + grad_X.mT), None


class _CholeskyExpHPUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Y: torch.Tensor) -> torch.Tensor:
        with _no_hpu_autocast(Y.device.type):
            n = Y.shape[-1]
            diag_L = torch.diagonal(Y, dim1=-2, dim2=-1).exp()
            eye_mask = torch.eye(n, dtype=torch.bool, device=Y.device)
            L = torch.where(eye_mask, torch.diag_embed(diag_L), Y.tril(-1))
            X = L @ L.mT
            ctx.save_for_backward(L, diag_L)
            return X

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        L, diag_L = ctx.saved_tensors
        with _no_hpu_autocast(L.device.type):
            n = L.shape[-1]
            grad_sym = 0.5 * (grad_output + grad_output.mT)
            grad_L = 2.0 * (grad_sym @ L)
            grad_diag_Y = torch.diagonal(grad_L, dim1=-2, dim2=-1) * diag_L
            eye_mask = torch.eye(n, dtype=torch.bool, device=L.device)
            return torch.where(eye_mask, torch.diag_embed(grad_diag_Y), grad_L.tril(-1))


def cholesky_log_hpu(X: torch.Tensor, threshold: float) -> torch.Tensor:
    return _CholeskyLogHPUFn.apply(X, threshold)


def cholesky_exp_hpu(Y: torch.Tensor) -> torch.Tensor:
    return _CholeskyExpHPUFn.apply(Y)
