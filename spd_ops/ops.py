# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Device-dispatched fused kernels (CPU C++ / Apple MPS Metal / CUDA Triton / PyTorch fallback)."""

from __future__ import annotations

from math import sqrt
from typing import Optional, Tuple, Union

import torch
from torch.autograd import Function

from ._cpu import get_cpu_ext
from .mps_kernels import (
    MPS_SHADER_AVAILABLE,
    ensure_sym_mps,
    loewner_generic_hadamard_mps,
    loewner_generic_mps,
    loewner_hadamard_mps,
    loewner_matrix_mps,
    loewner_phi_hadamard_mps,
    loewner_psi_hadamard_mps,
    sym_to_upper_bwd_mps,
    sym_to_upper_mps,
    vec_to_sym_bwd_mps,
    vec_to_sym_mps,
)
from .triton_kernels import (
    OP_EXP,
    OP_INV_SQRT,
    OP_LOG,
    OP_POWER,
    OP_SQRT,
    TRITON_AVAILABLE,
    loewner_generic_hadamard_triton,
    loewner_generic_triton,
    loewner_hadamard_triton,
    loewner_matrix_triton,
    loewner_phi_hadamard_triton,
    loewner_psi_hadamard_triton,
    sym_to_upper_bwd_triton,
    sym_to_upper_triton,
    vec_to_sym_bwd_triton,
    vec_to_sym_triton,
)

_NATIVE_DTYPES = (torch.float32, torch.float64)


def _unpack_threshold(
    threshold: Optional[Union[float, torch.Tensor]], device_type: str
) -> Tuple[bool, bool, float]:
    """Return ``(can_use_native, has_thresh, thresh_float)`` without GPU host sync."""
    if threshold is None:
        return True, False, 0.0
    if isinstance(threshold, torch.Tensor):
        if threshold.numel() != 1 or device_type != "cpu":
            return False, True, 0.0
        return True, True, float(threshold.item())
    return True, True, float(threshold)


def _can_run_cpu(t: torch.Tensor) -> bool:
    return (
        t.device.type == "cpu"
        and t.dtype in _NATIVE_DTYPES
        and not torch.compiler.is_compiling()
        and get_cpu_ext() is not None
    )


def _can_run_mps(t: torch.Tensor) -> bool:
    return (
        MPS_SHADER_AVAILABLE
        and t.device.type == "mps"
        and t.dtype == torch.float32
        and not torch.compiler.is_compiling()
    )


def _can_run_triton(t: torch.Tensor) -> bool:
    return (
        TRITON_AVAILABLE
        and t.device.type == "cuda"
        and t.dtype in _NATIVE_DTYPES
        and not torch.compiler.is_compiling()
    )


def _prep_power_args(
    s: torch.Tensor, exponent: Union[float, torch.Tensor]
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[float]]:
    """Return ``(s_broadcast, exp_tensor_or_None, scalar_exp_or_None)`` with zero GPU H2D copy for scalar floats."""
    if not isinstance(exponent, torch.Tensor):
        return s, None, float(exponent)
    p = exponent.to(dtype=s.dtype, device=s.device)
    if p.ndim == 0 or p.numel() == 1:
        return s, p.reshape(1), None
    p_1d = p if p.shape[-1] == 1 else p.unsqueeze(-1)
    s_b, p_b = torch.broadcast_tensors(s, p_1d)
    return s_b, p_b[..., 0].contiguous().reshape(-1), None


def _pytorch_loewner_fallback(
    op: int,
    s: torch.Tensor,
    exponent: Optional[Union[float, torch.Tensor]] = None,
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    from ._patch import get_original_loewner

    fn = get_original_loewner(op)
    if op == OP_EXP:
        return fn(s)
    if op == OP_POWER:
        assert exponent is not None
        return fn(s, exponent, threshold=threshold)
    return fn(s, threshold=threshold)


# ---------------------------------------------------------------------------
# 1. Exact & Generic Loewner matrices
# ---------------------------------------------------------------------------


def loewner_matrix(
    s: torch.Tensor,
    op: int,
    exponent: Optional[Union[float, torch.Tensor]] = None,
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Compute exact cancellation-free Loewner matrix on CPU / MPS / CUDA."""
    ok_thresh, has_thresh, thresh_val = _unpack_threshold(threshold, s.device.type)
    if ok_thresh:
        if op == OP_POWER:
            assert exponent is not None
            s_work, exp_t, sc_exp = _prep_power_args(s, exponent)
        else:
            s_work, exp_t, sc_exp = s, None, None

        if _can_run_cpu(s_work):
            ext = get_cpu_ext()
            assert ext is not None
            p_cpu = (
                torch.tensor([sc_exp], dtype=s_work.dtype)
                if sc_exp is not None
                else (exp_t if exp_t is not None else torch.empty(0, dtype=s_work.dtype))
            )
            return ext.loewner_matrix_cpu(s_work, op, p_cpu, has_thresh, thresh_val)
        if _can_run_mps(s_work):
            return loewner_matrix_mps(
                s_work, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
            )
        if _can_run_triton(s_work):
            return loewner_matrix_triton(
                s_work, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
            )

    return _pytorch_loewner_fallback(op, s, exponent=exponent, threshold=threshold)


def loewner_exp(s: torch.Tensor) -> torch.Tensor:
    return loewner_matrix(s, OP_EXP)


def loewner_log(
    s: torch.Tensor, threshold: Optional[Union[float, torch.Tensor]] = None
) -> torch.Tensor:
    return loewner_matrix(s, OP_LOG, threshold=threshold)


def loewner_sqrt(
    s: torch.Tensor, threshold: Optional[Union[float, torch.Tensor]] = None
) -> torch.Tensor:
    return loewner_matrix(s, OP_SQRT, threshold=threshold)


def loewner_inv_sqrt(
    s: torch.Tensor, threshold: Optional[Union[float, torch.Tensor]] = None
) -> torch.Tensor:
    return loewner_matrix(s, OP_INV_SQRT, threshold=threshold)


def loewner_power(
    s: torch.Tensor,
    exponent: Union[float, torch.Tensor],
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    return loewner_matrix(s, OP_POWER, exponent=exponent, threshold=threshold)


def loewner_generic(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
) -> torch.Tensor:
    """Fused generic Loewner matrix with pairwise ``eps^{1/3}`` cutoff."""
    if not s.is_complex() and s.dtype == s_modified.dtype == s_derivative.dtype:
        eps = (
            float(torch.finfo(s.dtype).eps ** (1.0 / 3.0))
            if epsilon is None
            else float(epsilon)
        )
        if _can_run_cpu(s):
            ext = get_cpu_ext()
            assert ext is not None
            return ext.loewner_generic_cpu(s, s_modified, s_derivative, eps)
        if _can_run_mps(s):
            return loewner_generic_mps(s, s_modified, s_derivative, eps)
        if _can_run_triton(s):
            return loewner_generic_triton(s, s_modified, s_derivative, eps)

    from ._patch import get_original_loewner_generic

    return get_original_loewner_generic()(
        s, s_modified, s_derivative, epsilon=epsilon
    )


# ---------------------------------------------------------------------------
# 2. Fused EVD & GEVD Hadamard pullbacks (zero K/Z materialization)
# ---------------------------------------------------------------------------


def loewner_hadamard(
    s: torch.Tensor,
    G: torch.Tensor,
    op: int,
    exponent: Optional[Union[float, torch.Tensor]] = None,
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Fused EVD ``K * G`` without materializing Loewner matrix ``K``."""
    ok_thresh, has_thresh, thresh_val = _unpack_threshold(threshold, s.device.type)
    if ok_thresh and s.dtype == G.dtype:
        if op == OP_POWER:
            assert exponent is not None
            s_w, exp_t, sc_exp = _prep_power_args(s, exponent)
            G_w = G.expand(*s_w.shape, s_w.shape[-1]) if s_w.shape != s.shape else G
        else:
            s_w, G_w, exp_t, sc_exp = s, G, None, None

        if _can_run_cpu(s_w):
            ext = get_cpu_ext()
            assert ext is not None
            p_cpu = (
                torch.tensor([sc_exp], dtype=s_w.dtype)
                if sc_exp is not None
                else (exp_t if exp_t is not None else torch.empty(0, dtype=s_w.dtype))
            )
            return ext.loewner_hadamard_cpu(s_w, G_w, op, p_cpu, has_thresh, thresh_val)
        if _can_run_mps(s_w):
            return loewner_hadamard_mps(
                s_w, G_w, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
            )
        if _can_run_triton(s_w):
            return loewner_hadamard_triton(
                s_w, G_w, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
            )

    return _pytorch_loewner_fallback(op, s, exponent=exponent, threshold=threshold) * G


def loewner_generic_hadamard(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    G: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
) -> torch.Tensor:
    """Fused generic ``K * G`` without materializing ``K``."""
    if (
        not s.is_complex()
        and s.dtype == s_modified.dtype == s_derivative.dtype == G.dtype
    ):
        eps = (
            float(torch.finfo(s.dtype).eps ** (1.0 / 3.0))
            if epsilon is None
            else float(epsilon)
        )
        if _can_run_cpu(s):
            ext = get_cpu_ext()
            assert ext is not None
            return ext.loewner_generic_hadamard_cpu(s, s_modified, s_derivative, G, eps)
        if _can_run_mps(s):
            return loewner_generic_hadamard_mps(s, s_modified, s_derivative, G, eps)
        if _can_run_triton(s):
            return loewner_generic_hadamard_triton(s, s_modified, s_derivative, G, eps)

    return loewner_generic(s, s_modified, s_derivative, epsilon=epsilon) * G


def loewner_phi_hadamard(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    J: torch.Tensor,
    op: int,
    exponent: Optional[Union[float, torch.Tensor]] = None,
    threshold: Optional[Union[float, torch.Tensor]] = None,
    need_Q: bool = True,
    need_P: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused Proposition 2 ``(K * J, Z * J)`` without materializing ``K`` or ``Z``."""
    if not need_Q and not need_P:
        return None, None

    ok_thresh, has_thresh, thresh_val = _unpack_threshold(threshold, lam.device.type)
    if ok_thresh and lam.dtype == J.dtype == f_lam.dtype:
        if op == OP_POWER:
            assert exponent is not None
            lam_w, exp_t, sc_exp = _prep_power_args(lam, exponent)
            if lam_w.shape != lam.shape:
                f_lam_w = f_lam.expand_as(lam_w)
                J_w = J.expand(*lam_w.shape, lam_w.shape[-1])
            else:
                f_lam_w, J_w = f_lam, J
        else:
            lam_w, f_lam_w, J_w, exp_t, sc_exp = lam, f_lam, J, None, None

        if _can_run_cpu(lam_w):
            ext = get_cpu_ext()
            assert ext is not None
            p_cpu = (
                torch.tensor([sc_exp], dtype=lam_w.dtype)
                if sc_exp is not None
                else (exp_t if exp_t is not None else torch.empty(0, dtype=lam_w.dtype))
            )
            KJ, ZJ = ext.loewner_phi_hadamard_cpu(
                lam_w, f_lam_w, J_w, op, p_cpu, has_thresh, thresh_val, need_Q, need_P
            )
            return (KJ if need_Q else None), (ZJ if need_P else None)
        if _can_run_mps(lam_w):
            return loewner_phi_hadamard_mps(
                lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
                scalar_exp=sc_exp,
            )
        if _can_run_triton(lam_w):
            return loewner_phi_hadamard_triton(
                lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
                scalar_exp=sc_exp,
            )

    K = _pytorch_loewner_fallback(op, lam, exponent=exponent, threshold=threshold)
    KJ = K * J if need_Q else None
    ZJ = None
    if need_P:
        Z_gen = 0.5 * (
            (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
            - (lam.unsqueeze(-1) + lam.unsqueeze(-2)) * K
        )
        if op == OP_SQRT:
            Z_exact = (f_lam.unsqueeze(-1) * f_lam.unsqueeze(-2)) * K
            if threshold is not None:
                lo = torch.minimum(lam.unsqueeze(-1), lam.unsqueeze(-2))
                Z = torch.where(lo > threshold, Z_exact, Z_gen)
            else:
                Z = Z_exact
        else:
            Z = Z_gen
        ZJ = Z * J
    return KJ, ZJ


def loewner_psi_hadamard(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    J: torch.Tensor,
    op: int,
    exponent: Optional[Union[float, torch.Tensor]] = None,
    threshold: Optional[Union[float, torch.Tensor]] = None,
    need_Q: bool = True,
    need_P: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused Proposition 3 ``(H, W)`` without materializing ``K``."""
    if not need_Q and not need_P:
        return None, None

    ok_thresh, has_thresh, thresh_val = _unpack_threshold(threshold, lam.device.type)
    if ok_thresh and lam.dtype == J.dtype == f_lam.dtype:
        if op == OP_POWER:
            assert exponent is not None
            lam_w, exp_t, sc_exp = _prep_power_args(lam, exponent)
            if lam_w.shape != lam.shape:
                f_lam_w = f_lam.expand_as(lam_w)
                J_w = J.expand(*lam_w.shape, lam_w.shape[-1])
            else:
                f_lam_w, J_w = f_lam, J
        else:
            lam_w, f_lam_w, J_w, exp_t, sc_exp = lam, f_lam, J, None, None

        if _can_run_cpu(lam_w):
            ext = get_cpu_ext()
            assert ext is not None
            p_cpu = (
                torch.tensor([sc_exp], dtype=lam_w.dtype)
                if sc_exp is not None
                else (exp_t if exp_t is not None else torch.empty(0, dtype=lam_w.dtype))
            )
            H, W = ext.loewner_psi_hadamard_cpu(
                lam_w, f_lam_w, J_w, op, p_cpu, has_thresh, thresh_val, need_Q, need_P
            )
            return (H if need_Q else None), (W if need_P else None)
        if _can_run_mps(lam_w):
            return loewner_psi_hadamard_mps(
                lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
                scalar_exp=sc_exp,
            )
        if _can_run_triton(lam_w):
            return loewner_psi_hadamard_triton(
                lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
                scalar_exp=sc_exp,
            )

    K = _pytorch_loewner_fallback(op, lam, exponent=exponent, threshold=threshold)
    H = K * (0.5 * (J + J.mT))
    W = None
    if need_P:
        W = 0.25 * (J - J.mT) * (
            f_lam.unsqueeze(-2) - f_lam.unsqueeze(-1)
        ) - 0.5 * H * (lam.unsqueeze(-1) + lam.unsqueeze(-2))
    return (H if need_Q else None), W


# ---------------------------------------------------------------------------
# 3. Autograd-safe ensure_sym, sym_to_upper, vec_to_sym
# ---------------------------------------------------------------------------


def _ensure_sym_raw(X: torch.Tensor) -> torch.Tensor:
    if _can_run_cpu(X):
        ext = get_cpu_ext()
        assert ext is not None
        return ext.ensure_sym_cpu(X)
    if _can_run_mps(X):
        return ensure_sym_mps(X)
    # On CUDA, PyTorch's C++ ATen `(X + X.mT) / 2` has lower launch overhead than Triton.
    return (X + X.mT) / 2


class _EnsureSymFn(Function):
    @staticmethod
    def forward(ctx, X: torch.Tensor) -> torch.Tensor:
        return _ensure_sym_raw(X)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return _ensure_sym_raw(grad_output)


def ensure_sym(matrix: torch.Tensor) -> torch.Tensor:
    """Single-pass autograd-safe ``0.5 * (X + X^T)`` on CPU and Apple MPS."""
    if not (_can_run_cpu(matrix) or _can_run_mps(matrix)):
        return (matrix + matrix.mT) / 2
    if torch.is_grad_enabled() and matrix.requires_grad:
        return _EnsureSymFn.apply(matrix)
    return _ensure_sym_raw(matrix)


def _sym_to_upper_raw(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
    if _can_run_cpu(X):
        ext = get_cpu_ext()
        assert ext is not None
        return ext.sym_to_upper_cpu(X, preserve_norm, upper)
    if _can_run_mps(X):
        return sym_to_upper_mps(X, preserve_norm, upper)
    if _can_run_triton(X):
        return sym_to_upper_triton(X, preserve_norm, upper)
    raise RuntimeError("No native backend available")


def _sym_to_upper_bwd_raw(
    grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if _can_run_cpu(grad_out):
        ext = get_cpu_ext()
        assert ext is not None
        return ext.sym_to_upper_bwd_cpu(grad_out, n, preserve_norm, upper)
    if _can_run_mps(grad_out):
        return sym_to_upper_bwd_mps(grad_out, n, preserve_norm, upper)
    if _can_run_triton(grad_out):
        return sym_to_upper_bwd_triton(grad_out, n, preserve_norm, upper)
    # Fallback in case backward tensor has a different dtype
    ixs = (
        torch.triu_indices(n, n, device=grad_out.device)
        if upper
        else torch.tril_indices(n, n, device=grad_out.device)
    )
    out = torch.zeros(
        (*grad_out.shape[:-1], n, n), dtype=grad_out.dtype, device=grad_out.device
    )
    vals = grad_out
    if preserve_norm:
        mult = torch.ones_like(ixs[0], dtype=grad_out.dtype)
        mult.masked_fill_(ixs[0] != ixs[1], sqrt(2))
        vals = vals * mult
    out[..., ixs[0], ixs[1]] = vals
    return out


class _SymToUpperFn(Function):
    @staticmethod
    def forward(ctx, X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
        ctx.n = X.shape[-1]
        ctx.preserve_norm = preserve_norm
        ctx.upper = upper
        return _sym_to_upper_raw(X, preserve_norm, upper)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return (
            _sym_to_upper_bwd_raw(grad_output, ctx.n, ctx.preserve_norm, ctx.upper),
            None,
            None,
        )


def sym_to_upper(
    X: torch.Tensor, preserve_norm: bool = True, upper: bool = True
) -> torch.Tensor:
    """Zero-index-allocation ``sym_to_upper`` on CPU / MPS / CUDA."""
    assert X.ndim >= 2
    assert X.shape[-1] == X.shape[-2]
    if _can_run_cpu(X) or _can_run_mps(X) or _can_run_triton(X):
        if torch.is_grad_enabled() and X.requires_grad:
            return _SymToUpperFn.apply(X, preserve_norm, upper)
        return _sym_to_upper_raw(X, preserve_norm, upper)
    from ._patch import get_original_sym_to_upper

    return get_original_sym_to_upper()(X, preserve_norm=preserve_norm, upper=upper)


def _vec_to_sym_raw(
    v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if _can_run_cpu(v):
        ext = get_cpu_ext()
        assert ext is not None
        return ext.vec_to_sym_cpu(v, n, preserve_norm, upper)
    if _can_run_mps(v):
        return vec_to_sym_mps(v, n, preserve_norm, upper)
    if _can_run_triton(v):
        return vec_to_sym_triton(v, n, preserve_norm, upper)
    raise RuntimeError("No native backend available")


def _vec_to_sym_bwd_raw(
    grad_X: torch.Tensor, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if _can_run_cpu(grad_X):
        ext = get_cpu_ext()
        assert ext is not None
        return ext.vec_to_sym_bwd_cpu(grad_X, preserve_norm, upper)
    if _can_run_mps(grad_X):
        return vec_to_sym_bwd_mps(grad_X, preserve_norm, upper)
    if _can_run_triton(grad_X):
        return vec_to_sym_bwd_triton(grad_X, preserve_norm, upper)
    n = grad_X.shape[-1]
    ixs = (
        torch.triu_indices(n, n, device=grad_X.device)
        if upper
        else torch.tril_indices(n, n, device=grad_X.device)
    )
    g_ij = grad_X[..., ixs[0], ixs[1]]
    g_ji = grad_X[..., ixs[1], ixs[0]]
    is_off = ixs[0] != ixs[1]
    off_val = (g_ij + g_ji) / sqrt(2) if preserve_norm else (g_ij + g_ji)
    return torch.where(is_off, off_val, g_ij)


class _VecToSymFn(Function):
    @staticmethod
    def forward(
        ctx, v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
    ) -> torch.Tensor:
        ctx.preserve_norm = preserve_norm
        ctx.upper = upper
        return _vec_to_sym_raw(v, n, preserve_norm, upper)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return (
            _vec_to_sym_bwd_raw(grad_output, ctx.preserve_norm, ctx.upper),
            None,
            None,
            None,
        )


def vec_to_sym(
    x_vec: torch.Tensor, preserve_norm: bool = True, upper: bool = True
) -> torch.Tensor:
    """Zero-index-allocation ``vec_to_sym`` on CPU / MPS / CUDA."""
    ndim_f = (sqrt(1 + 8 * x_vec.shape[-1]) - 1) / 2
    assert ndim_f == int(ndim_f)
    n = int(ndim_f)
    if _can_run_cpu(x_vec) or _can_run_mps(x_vec) or _can_run_triton(x_vec):
        if torch.is_grad_enabled() and x_vec.requires_grad:
            return _VecToSymFn.apply(x_vec, n, preserve_norm, upper)
        return _vec_to_sym_raw(x_vec, n, preserve_norm, upper)
    from ._patch import get_original_vec_to_sym

    return get_original_vec_to_sym()(x_vec, preserve_norm=preserve_norm, upper=upper)


# ---------------------------------------------------------------------------
# 4. Small-matrix CPU GEVD Cholesky + congruence reduction
# ---------------------------------------------------------------------------


def can_use_small_cpu_gevd(P: torch.Tensor) -> bool:
    """True when unblocked C++ Cholesky+congruence beats multi-threaded LAPACK dispatch."""
    if not _can_run_cpu(P):
        return False
    n = P.shape[-1]
    if n == 0 or n > 32:
        return False
    batch = P.numel() // (n * n)
    return batch <= 4


def small_gevd_reduce(
    P: torch.Tensor, Q: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused unblocked ``L = chol(P)``, ``C = sym(L^{-1} Q L^{-T})`` on CPU."""
    ext = get_cpu_ext()
    assert ext is not None
    return ext.small_gevd_reduce_cpu(P, Q)


def small_solve_lt(L: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """Unblocked backward solve ``B = L^{-T} U`` on CPU."""
    ext = get_cpu_ext()
    assert ext is not None
    return ext.small_solve_lt_cpu(L, U)


__all__ = [
    "OP_EXP",
    "OP_INV_SQRT",
    "OP_LOG",
    "OP_POWER",
    "OP_SQRT",
    "ensure_sym",
    "loewner_exp",
    "loewner_generic",
    "loewner_generic_hadamard",
    "loewner_hadamard",
    "loewner_inv_sqrt",
    "loewner_log",
    "loewner_matrix",
    "loewner_phi_hadamard",
    "loewner_power",
    "loewner_psi_hadamard",
    "loewner_sqrt",
    "small_gevd_reduce",
    "small_solve_lt",
    "sym_to_upper",
    "vec_to_sym",
]
