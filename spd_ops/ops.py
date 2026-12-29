# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Device-dispatched fused kernels (CPU C++ / Apple MPS Metal / CUDA Triton / Intel Gaudi HPU).

Includes ``torch.library.custom_op`` registrations (PyTorch >= 2.4) so ``torch.compile``
retains fused zero-materialization kernels without graph breaks, plus fused
``clamped_log_eig`` and ``O(T + S)`` pairwise SPD attention distance operators.
"""

from __future__ import annotations

from math import sqrt
from typing import Optional, Tuple, Union

import torch
from torch.autograd import Function

from ._cpu import get_cpu_ext
from .hpu_kernels import (
    _no_hpu_autocast,
    is_hpu_tensor,
    loewner_generic_hadamard_hpu,
    loewner_generic_hpu,
    loewner_hadamard_hpu,
    loewner_matrix_hpu,
    loewner_phi_hadamard_hpu,
    loewner_psi_hadamard_hpu,
    sym_to_upper_bwd_hpu,
    sym_to_upper_hpu,
    vec_to_sym_bwd_hpu,
    vec_to_sym_hpu,
)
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
_CUSTOM_OP_AVAILABLE = hasattr(torch, "library") and hasattr(torch.library, "custom_op")


def _unpack_threshold(
    threshold: Optional[Union[float, torch.Tensor]], device_type: str
) -> Tuple[bool, bool, float]:
    """Return ``(can_use_native, has_thresh, thresh_float)`` without GPU host sync."""
    if threshold is None:
        return True, False, 0.0
    if isinstance(threshold, torch.Tensor):
        if threshold.numel() != 1 or device_type != "cpu" or torch.compiler.is_compiling():
            return False, True, 0.0
        return True, True, float(threshold.item())
    return True, True, float(threshold)


def _has_native_backend(t: torch.Tensor) -> bool:
    """True when ``t`` has a native C++ / Metal / Triton / HPU kernel (ignoring compile state)."""
    if is_hpu_tensor(t):
        return t.dtype in _NATIVE_DTYPES
    dt = t.device.type
    if dt == "cpu":
        return t.dtype in _NATIVE_DTYPES and get_cpu_ext() is not None
    if dt == "mps":
        return MPS_SHADER_AVAILABLE and t.dtype == torch.float32
    if dt == "cuda":
        return TRITON_AVAILABLE and t.dtype in _NATIVE_DTYPES
    return False


def _can_run_hpu(t: torch.Tensor) -> bool:
    return (
        is_hpu_tensor(t)
        and t.dtype in _NATIVE_DTYPES
        and not torch.compiler.is_compiling()
    )


def _can_run_cpu(t: torch.Tensor) -> bool:
    return (
        t.device.type == "cpu"
        and not is_hpu_tensor(t)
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
# Direct native kernel runners (used both eagerly and inside custom_op)
# ---------------------------------------------------------------------------


def _run_loewner_hadamard_native(
    s_w: torch.Tensor,
    G_w: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_sc: bool,
    sc_val: float,
    has_thresh: bool,
    thresh_val: float,
) -> torch.Tensor:
    sc_exp = sc_val if has_sc else None
    if is_hpu_tensor(s_w):
        return loewner_hadamard_hpu(
            s_w, G_w, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
        )
    dt = s_w.device.type
    if dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        p_cpu = (
            torch.tensor([sc_val], dtype=s_w.dtype)
            if has_sc
            else (exp_t if exp_t is not None else torch.empty(0, dtype=s_w.dtype))
        )
        return ext.loewner_hadamard_cpu(s_w, G_w, op, p_cpu, has_thresh, thresh_val)
    if dt == "mps":
        return loewner_hadamard_mps(
            s_w, G_w, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
        )
    return loewner_hadamard_triton(
        s_w, G_w, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
    )


def _run_phi_hadamard_native(
    lam_w: torch.Tensor,
    f_lam_w: torch.Tensor,
    J_w: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_sc: bool,
    sc_val: float,
    has_thresh: bool,
    thresh_val: float,
    need_Q: bool,
    need_P: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sc_exp = sc_val if has_sc else None
    dt = lam_w.device.type
    if is_hpu_tensor(lam_w):
        KJ_o, ZJ_o = loewner_phi_hadamard_hpu(
            lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
            scalar_exp=sc_exp,
        )
        KJ = KJ_o if KJ_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
        ZJ = ZJ_o if ZJ_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
    elif dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        p_cpu = (
            torch.tensor([sc_val], dtype=lam_w.dtype)
            if has_sc
            else (exp_t if exp_t is not None else torch.empty(0, dtype=lam_w.dtype))
        )
        KJ, ZJ = ext.loewner_phi_hadamard_cpu(
            lam_w, f_lam_w, J_w, op, p_cpu, has_thresh, thresh_val, need_Q, need_P
        )
    elif dt == "mps":
        KJ_o, ZJ_o = loewner_phi_hadamard_mps(
            lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
            scalar_exp=sc_exp,
        )
        KJ = KJ_o if KJ_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
        ZJ = ZJ_o if ZJ_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
    else:
        KJ_o, ZJ_o = loewner_phi_hadamard_triton(
            lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
            scalar_exp=sc_exp,
        )
        KJ = KJ_o if KJ_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
        ZJ = ZJ_o if ZJ_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
    return KJ, ZJ


def _run_psi_hadamard_native(
    lam_w: torch.Tensor,
    f_lam_w: torch.Tensor,
    J_w: torch.Tensor,
    op: int,
    exp_t: Optional[torch.Tensor],
    has_sc: bool,
    sc_val: float,
    has_thresh: bool,
    thresh_val: float,
    need_Q: bool,
    need_P: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sc_exp = sc_val if has_sc else None
    dt = lam_w.device.type
    if is_hpu_tensor(lam_w):
        H_o, W_o = loewner_psi_hadamard_hpu(
            lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
            scalar_exp=sc_exp,
        )
        H = H_o if H_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
        W = W_o if W_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
    elif dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        p_cpu = (
            torch.tensor([sc_val], dtype=lam_w.dtype)
            if has_sc
            else (exp_t if exp_t is not None else torch.empty(0, dtype=lam_w.dtype))
        )
        H, W = ext.loewner_psi_hadamard_cpu(
            lam_w, f_lam_w, J_w, op, p_cpu, has_thresh, thresh_val, need_Q, need_P
        )
    elif dt == "mps":
        H_o, W_o = loewner_psi_hadamard_mps(
            lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
            scalar_exp=sc_exp,
        )
        H = H_o if H_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
        W = W_o if W_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
    else:
        H_o, W_o = loewner_psi_hadamard_triton(
            lam_w, f_lam_w, J_w, op, exp_t, has_thresh, thresh_val, need_Q, need_P,
            scalar_exp=sc_exp,
        )
        H = H_o if H_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
        W = W_o if W_o is not None else torch.empty(0, dtype=J_w.dtype, device=J_w.device)
    return H, W


def _run_sym_to_upper_native(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
    if is_hpu_tensor(X):
        return sym_to_upper_hpu(X, preserve_norm, upper)
    dt = X.device.type
    if dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        return ext.sym_to_upper_cpu(X, preserve_norm, upper)
    if dt == "mps":
        return sym_to_upper_mps(X, preserve_norm, upper)
    return sym_to_upper_triton(X, preserve_norm, upper)


def _run_sym_to_upper_bwd_native(
    grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if is_hpu_tensor(grad_out):
        return sym_to_upper_bwd_hpu(grad_out, n, preserve_norm, upper)
    dt = grad_out.device.type
    if dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        return ext.sym_to_upper_bwd_cpu(grad_out, n, preserve_norm, upper)
    if dt == "mps":
        return sym_to_upper_bwd_mps(grad_out, n, preserve_norm, upper)
    return sym_to_upper_bwd_triton(grad_out, n, preserve_norm, upper)


def _run_vec_to_sym_native(
    v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if is_hpu_tensor(v):
        return vec_to_sym_hpu(v, n, preserve_norm, upper)
    dt = v.device.type
    if dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        return ext.vec_to_sym_cpu(v, n, preserve_norm, upper)
    if dt == "mps":
        return vec_to_sym_mps(v, n, preserve_norm, upper)
    return vec_to_sym_triton(v, n, preserve_norm, upper)


def _run_vec_to_sym_bwd_native(
    grad_X: torch.Tensor, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if is_hpu_tensor(grad_X):
        return vec_to_sym_bwd_hpu(grad_X, preserve_norm, upper)
    dt = grad_X.device.type
    if dt == "cpu":
        ext = get_cpu_ext()
        assert ext is not None
        return ext.vec_to_sym_bwd_cpu(grad_X, preserve_norm, upper)
    if dt == "mps":
        return vec_to_sym_bwd_mps(grad_X, preserve_norm, upper)
    return vec_to_sym_bwd_triton(grad_X, preserve_norm, upper)


if _CUSTOM_OP_AVAILABLE:

    @torch.library.custom_op("spd_ops::loewner_hadamard", mutates_args=())
    def _co_loewner_hadamard(
        s_w: torch.Tensor,
        G_w: torch.Tensor,
        op: int,
        exp_t: torch.Tensor | None,
        has_sc: bool,
        sc_val: float,
        has_thresh: bool,
        thresh_val: float,
    ) -> torch.Tensor:
        return _run_loewner_hadamard_native(
            s_w, G_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val
        )

    @_co_loewner_hadamard.register_fake
    def _(s_w, G_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val):
        return torch.empty_like(G_w)

    @torch.library.custom_op("spd_ops::loewner_phi_hadamard", mutates_args=())
    def _co_phi_hadamard(
        lam_w: torch.Tensor,
        f_lam_w: torch.Tensor,
        J_w: torch.Tensor,
        op: int,
        exp_t: torch.Tensor | None,
        has_sc: bool,
        sc_val: float,
        has_thresh: bool,
        thresh_val: float,
        need_Q: bool,
        need_P: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_phi_hadamard_native(
            lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P
        )

    @_co_phi_hadamard.register_fake
    def _(lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P):
        kj = torch.empty_like(J_w) if need_Q else J_w.new_empty((0,))
        zj = torch.empty_like(J_w) if need_P else J_w.new_empty((0,))
        return kj, zj

    @torch.library.custom_op("spd_ops::loewner_psi_hadamard", mutates_args=())
    def _co_psi_hadamard(
        lam_w: torch.Tensor,
        f_lam_w: torch.Tensor,
        J_w: torch.Tensor,
        op: int,
        exp_t: torch.Tensor | None,
        has_sc: bool,
        sc_val: float,
        has_thresh: bool,
        thresh_val: float,
        need_Q: bool,
        need_P: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_psi_hadamard_native(
            lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P
        )

    @_co_psi_hadamard.register_fake
    def _(lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P):
        h = torch.empty_like(J_w) if need_Q else J_w.new_empty((0,))
        w = torch.empty_like(J_w) if need_P else J_w.new_empty((0,))
        return h, w

    @torch.library.custom_op("spd_ops::sym_to_upper", mutates_args=())
    def _co_sym_to_upper(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
        return _run_sym_to_upper_native(X, preserve_norm, upper)

    @_co_sym_to_upper.register_fake
    def _(X, preserve_norm, upper):
        n = X.shape[-1]
        m = n * (n + 1) // 2
        return X.new_empty((*X.shape[:-2], m))

    @torch.library.custom_op("spd_ops::sym_to_upper_bwd", mutates_args=())
    def _co_sym_to_upper_bwd(
        grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
    ) -> torch.Tensor:
        return _run_sym_to_upper_bwd_native(grad_out, n, preserve_norm, upper)

    @_co_sym_to_upper_bwd.register_fake
    def _(grad_out, n, preserve_norm, upper):
        return grad_out.new_empty((*grad_out.shape[:-1], n, n))

    @torch.library.custom_op("spd_ops::vec_to_sym", mutates_args=())
    def _co_vec_to_sym(v: torch.Tensor, n: int, preserve_norm: bool, upper: bool) -> torch.Tensor:
        return _run_vec_to_sym_native(v, n, preserve_norm, upper)

    @_co_vec_to_sym.register_fake
    def _(v, n, preserve_norm, upper):
        return v.new_empty((*v.shape[:-1], n, n))

    @torch.library.custom_op("spd_ops::vec_to_sym_bwd", mutates_args=())
    def _co_vec_to_sym_bwd(
        grad_X: torch.Tensor, preserve_norm: bool, upper: bool
    ) -> torch.Tensor:
        return _run_vec_to_sym_bwd_native(grad_X, preserve_norm, upper)

    @_co_vec_to_sym_bwd.register_fake
    def _(grad_X, preserve_norm, upper):
        n = grad_X.shape[-1]
        m = n * (n + 1) // 2
        return grad_X.new_empty((*grad_X.shape[:-2], m))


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

        if _can_run_hpu(s_work):
            return loewner_matrix_hpu(
                s_work, op, exp_t, has_thresh, thresh_val, scalar_exp=sc_exp
            )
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


def _resolve_loewner_cancellation_free(cancellation_free: Optional[bool]) -> bool:
    if cancellation_free is not None:
        return bool(cancellation_free)
    try:
        from spd_learn.functional.numerical import numerical_config

        return bool(numerical_config.loewner_cancellation_free)
    except (ImportError, AttributeError):
        return True


def _call_original_loewner_generic(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
    cancellation_free: Optional[bool] = None,
) -> torch.Tensor:
    from ._patch import get_original_loewner_generic

    orig = get_original_loewner_generic()
    try:
        return orig(
            s,
            s_modified,
            s_derivative,
            epsilon=epsilon,
            cancellation_free=cancellation_free,
        )
    except TypeError:
        return orig(s, s_modified, s_derivative, epsilon=epsilon)


def loewner_generic(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
    cancellation_free: Optional[bool] = None,
) -> torch.Tensor:
    """Fused generic Loewner matrix with pairwise ``eps^{1/3}`` cutoff."""
    use_relative = epsilon is not None or _resolve_loewner_cancellation_free(
        cancellation_free
    )
    if (
        use_relative
        and not s.is_complex()
        and s.dtype == s_modified.dtype == s_derivative.dtype
    ):
        eps = (
            float(torch.finfo(s.dtype).eps ** (1.0 / 3.0))
            if epsilon is None
            else float(epsilon)
        )
        if _can_run_hpu(s):
            return loewner_generic_hpu(s, s_modified, s_derivative, eps)
        if _can_run_cpu(s):
            ext = get_cpu_ext()
            assert ext is not None
            return ext.loewner_generic_cpu(s, s_modified, s_derivative, eps)
        if _can_run_mps(s):
            return loewner_generic_mps(s, s_modified, s_derivative, eps)
        if _can_run_triton(s):
            return loewner_generic_triton(s, s_modified, s_derivative, eps)

    return _call_original_loewner_generic(
        s,
        s_modified,
        s_derivative,
        epsilon=epsilon,
        cancellation_free=cancellation_free,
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
    if ok_thresh and s.dtype == G.dtype and _has_native_backend(s):
        if op == OP_POWER:
            assert exponent is not None
            s_w, exp_t, sc_exp = _prep_power_args(s, exponent)
            G_w = G.expand(*s_w.shape, s_w.shape[-1]) if s_w.shape != s.shape else G
        else:
            s_w, G_w, exp_t, sc_exp = s, G, None, None

        has_sc = sc_exp is not None
        sc_val = float(sc_exp) if sc_exp is not None else 0.0

        if not torch.compiler.is_compiling():
            return _run_loewner_hadamard_native(
                s_w, G_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val
            )
        if _CUSTOM_OP_AVAILABLE:
            return _co_loewner_hadamard(
                s_w, G_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val
            )

    return _pytorch_loewner_fallback(op, s, exponent=exponent, threshold=threshold) * G


def loewner_generic_hadamard(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    G: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
    cancellation_free: Optional[bool] = None,
) -> torch.Tensor:
    """Fused generic ``K * G`` without materializing ``K``."""
    use_relative = epsilon is not None or _resolve_loewner_cancellation_free(
        cancellation_free
    )
    if (
        use_relative
        and not s.is_complex()
        and s.dtype == s_modified.dtype == s_derivative.dtype == G.dtype
    ):
        eps = (
            float(torch.finfo(s.dtype).eps ** (1.0 / 3.0))
            if epsilon is None
            else float(epsilon)
        )
        if _can_run_hpu(s):
            return loewner_generic_hadamard_hpu(s, s_modified, s_derivative, G, eps)
        if _can_run_cpu(s):
            ext = get_cpu_ext()
            assert ext is not None
            return ext.loewner_generic_hadamard_cpu(s, s_modified, s_derivative, G, eps)
        if _can_run_mps(s):
            return loewner_generic_hadamard_mps(s, s_modified, s_derivative, G, eps)
        if _can_run_triton(s):
            return loewner_generic_hadamard_triton(s, s_modified, s_derivative, G, eps)

    return (
        loewner_generic(
            s,
            s_modified,
            s_derivative,
            epsilon=epsilon,
            cancellation_free=cancellation_free,
        )
        * G
    )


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
    if ok_thresh and lam.dtype == J.dtype == f_lam.dtype and _has_native_backend(lam):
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

        has_sc = sc_exp is not None
        sc_val = float(sc_exp) if sc_exp is not None else 0.0

        if not torch.compiler.is_compiling():
            KJ, ZJ = _run_phi_hadamard_native(
                lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P
            )
            return (KJ if need_Q else None), (ZJ if need_P else None)
        if _CUSTOM_OP_AVAILABLE:
            KJ, ZJ = _co_phi_hadamard(
                lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P
            )
            return (KJ if need_Q else None), (ZJ if need_P else None)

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
    if ok_thresh and lam.dtype == J.dtype == f_lam.dtype and _has_native_backend(lam):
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

        has_sc = sc_exp is not None
        sc_val = float(sc_exp) if sc_exp is not None else 0.0

        if not torch.compiler.is_compiling():
            H, W = _run_psi_hadamard_native(
                lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P
            )
            return (H if need_Q else None), (W if need_P else None)
        if _CUSTOM_OP_AVAILABLE:
            H, W = _co_psi_hadamard(
                lam_w, f_lam_w, J_w, op, exp_t, has_sc, sc_val, has_thresh, thresh_val, need_Q, need_P
            )
            return (H if need_Q else None), (W if need_P else None)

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
    # On CUDA / compiled graphs, ATen `(X + X.mT) / 2` fuses cleanly.
    return (X + X.mT) / 2


class _EnsureSymFn(Function):
    @staticmethod
    def forward(ctx, X: torch.Tensor) -> torch.Tensor:
        return _ensure_sym_raw(X)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return _ensure_sym_raw(grad_output)


def ensure_sym(matrix: torch.Tensor) -> torch.Tensor:
    """Single-pass autograd-safe ``0.5 * (X + X^T)`` on CPU, Apple MPS, and HPU."""
    if is_hpu_tensor(matrix):
        with _no_hpu_autocast(matrix.device.type):
            return 0.5 * (matrix + matrix.mT)
    if not (_can_run_cpu(matrix) or _can_run_mps(matrix)):
        return (matrix + matrix.mT) / 2
    if torch.is_grad_enabled() and matrix.requires_grad:
        # On CPU, Python autograd.Function frame transitions cost ~80us; for L1/L2-cached
        # matrices (< 256K elements), C++ ATen `(X + X.mT) * 0.5` is strictly faster.
        if matrix.device.type == "cpu" and matrix.numel() < 262144:
            return 0.5 * (matrix + matrix.mT)
        return _EnsureSymFn.apply(matrix)
    return _ensure_sym_raw(matrix)


def _sym_to_upper_raw(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
    if not torch.compiler.is_compiling():
        return _run_sym_to_upper_native(X, preserve_norm, upper)
    if _CUSTOM_OP_AVAILABLE:
        return _co_sym_to_upper(X, preserve_norm, upper)
    raise RuntimeError("No native backend available")


def _sym_to_upper_bwd_raw(
    grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if _has_native_backend(grad_out):
        if not torch.compiler.is_compiling():
            return _run_sym_to_upper_bwd_native(grad_out, n, preserve_norm, upper)
        if _CUSTOM_OP_AVAILABLE:
            return _co_sym_to_upper_bwd(grad_out, n, preserve_norm, upper)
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
    """Zero-index-allocation ``sym_to_upper`` on CPU / MPS / CUDA (eager + ``torch.compile``)."""
    assert X.ndim >= 2
    assert X.shape[-1] == X.shape[-2]
    if _has_native_backend(X) and (not torch.compiler.is_compiling() or _CUSTOM_OP_AVAILABLE):
        if torch.is_grad_enabled() and X.requires_grad:
            return _SymToUpperFn.apply(X, preserve_norm, upper)
        return _sym_to_upper_raw(X, preserve_norm, upper)
    from ._patch import get_original_sym_to_upper

    return get_original_sym_to_upper()(X, preserve_norm=preserve_norm, upper=upper)


def _vec_to_sym_raw(
    v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if not torch.compiler.is_compiling():
        return _run_vec_to_sym_native(v, n, preserve_norm, upper)
    if _CUSTOM_OP_AVAILABLE:
        return _co_vec_to_sym(v, n, preserve_norm, upper)
    raise RuntimeError("No native backend available")


def _vec_to_sym_bwd_raw(
    grad_X: torch.Tensor, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if _has_native_backend(grad_X):
        if not torch.compiler.is_compiling():
            return _run_vec_to_sym_bwd_native(grad_X, preserve_norm, upper)
        if _CUSTOM_OP_AVAILABLE:
            return _co_vec_to_sym_bwd(grad_X, preserve_norm, upper)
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
    """Zero-index-allocation ``vec_to_sym`` on CPU / MPS / CUDA (eager + ``torch.compile``)."""
    ndim_f = (sqrt(1 + 8 * x_vec.shape[-1]) - 1) / 2
    assert ndim_f == int(ndim_f)
    n = int(ndim_f)
    if _has_native_backend(x_vec) and (not torch.compiler.is_compiling() or _CUSTOM_OP_AVAILABLE):
        if torch.is_grad_enabled() and x_vec.requires_grad:
            return _VecToSymFn.apply(x_vec, n, preserve_norm, upper)
        return _vec_to_sym_raw(x_vec, n, preserve_norm, upper)
    from ._patch import get_original_vec_to_sym

    return get_original_vec_to_sym()(x_vec, preserve_norm=preserve_norm, upper=upper)


# ---------------------------------------------------------------------------
# 4. Small-matrix CPU GEVD Cholesky + congruence reduction
# ---------------------------------------------------------------------------


def can_use_small_cpu_gevd(P: torch.Tensor) -> bool:
    """True when stack-buffered unblocked C++ Cholesky+congruence beats LAPACK dispatch."""
    if not _can_run_cpu(P):
        return False
    n = P.shape[-1]
    if n == 0 or n > 32:
        return False
    batch = P.numel() // (n * n)
    return batch <= 16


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


# ---------------------------------------------------------------------------
# 5. Fused clamped spectral chains (ReEig + LogEig) & O(T) Pairwise Attention
# ---------------------------------------------------------------------------


class _ClampedLogMatrixFn(Function):
    @staticmethod
    def forward(ctx, X: torch.Tensor, thresh: float) -> torch.Tensor:
        with _no_hpu_autocast(X.device.type):
            X_sym = ensure_sym(X)
            if is_hpu_tensor(X_sym) and X_sym.ndim > 3:
                n = X_sym.shape[-1]
                s_3d, U_3d = torch.linalg.eigh(X_sym.reshape(-1, n, n))
                s = s_3d.reshape(*X_sym.shape[:-2], n)
                U = U_3d.reshape_as(X_sym)
            else:
                s, U = torch.linalg.eigh(X_sym)
            s_clamped = s.clamp(min=thresh)
            log_s = s_clamped.log()
            ctx.save_for_backward(s, U)
            ctx.thresh = thresh
            return ensure_sym((U * log_s.unsqueeze(-2)) @ U.mT)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        s, U = ctx.saved_tensors
        with _no_hpu_autocast(s.device.type):
            G = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
            LG = loewner_hadamard(s, G, OP_LOG, threshold=ctx.thresh)
            return ensure_sym(U @ LG @ U.mT), None


def clamped_log_eig(
    X: torch.Tensor,
    threshold: Optional[float] = None,
    *,
    vectorize: bool = False,
    preserve_norm: bool = True,
    upper: bool = True,
) -> torch.Tensor:
    """Single-EVD fused ``ReEig + matrix_log`` (+ optional ``sym_to_upper`` vectorization).

    Replaces the 2-EVD ``matrix_log(clamp_eigvals(X, eps))`` chain in MetaFormer and
    SPD attention blocks with a single eigendecomposition and fused ``loewner_hadamard``
    backward pass.
    """
    from spd_learn.functional.numerical import get_epsilon

    eps_log = float(get_epsilon(X.dtype, "eigval_log"))
    eff_thresh = eps_log if threshold is None else max(float(threshold), eps_log)
    Y = _ClampedLogMatrixFn.apply(X, eff_thresh)
    if vectorize:
        return sym_to_upper(Y, preserve_norm=preserve_norm, upper=upper)
    return Y


def pairwise_airm_distance(
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    squared: bool = False,
    eps: Optional[float] = None,
) -> torch.Tensor:
    """``O(T)`` pre-factored pairwise AIRM geodesic distances for Riemannian Self-Attention.

    Given query tokens ``P`` of shape ``(..., T, D, D)`` and key tokens ``Q`` of shape
    ``(..., S, D, D)``, factors ``L_i = chol(P_i)`` and ``L_i^{-1}`` in ``O(T)`` instead
    of broadcasting ``T * S`` Cholesky + triangular solves, then evaluates all ``(T, S)``
    congruence eigenvalues via batched GEMM + ``eigvalsh``. Differentiable wrt ``P`` and ``Q``.
    """
    from spd_learn.functional.numerical import get_epsilon

    with _no_hpu_autocast(P.device.type):
        P_sym = ensure_sym(P)
        Q_sym = ensure_sym(Q)
        n = P_sym.shape[-1]
        hpu_path = is_hpu_tensor(P_sym)
        if hpu_path and P_sym.ndim > 3:
            P_3d = P_sym.reshape(-1, n, n)
            L_3d = torch.linalg.cholesky(P_3d)
            eye_3d = torch.eye(n, dtype=L_3d.dtype, device=L_3d.device).expand_as(L_3d)
            Linv = torch.linalg.solve_triangular(L_3d, eye_3d, upper=False).reshape_as(P_sym)
        else:
            L = torch.linalg.cholesky(P_sym)
            eye = torch.eye(n, dtype=L.dtype, device=L.device).expand_as(L)
            Linv = torch.linalg.solve_triangular(L, eye, upper=False)
        # C_{..., i, j} = sym(Linv_{..., i} @ Q_{..., j} @ Linv_{..., i}^T)
        Linv_i = Linv.unsqueeze(-3)
        Q_j = Q_sym.unsqueeze(-4)
        C = ensure_sym(Linv_i @ Q_j @ Linv_i.mT)
        if hpu_path and C.ndim > 3:
            lam = torch.linalg.eigvalsh(C.reshape(-1, n, n)).reshape(*C.shape[:-2], n)
        else:
            lam = torch.linalg.eigvalsh(C)
        floor = float(get_epsilon(lam.dtype, "eigval_log")) if eps is None else float(eps)
        d_sq = lam.clamp(min=floor).log().square().sum(dim=-1)
        same = (P_sym.unsqueeze(-3) == Q_sym.unsqueeze(-4)).all(dim=(-2, -1))
        d_sq = torch.where(same, torch.zeros_like(d_sq), d_sq)
        if squared:
            return d_sq
        positive = d_sq > 0
        safe = torch.where(positive, d_sq, torch.ones_like(d_sq)).sqrt()
        return torch.where(positive, safe, torch.zeros_like(d_sq))


def pairwise_bures_distance(
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    squared: bool = True,
    eps: Optional[float] = None,
) -> torch.Tensor:
    """``O(T)`` pre-factored pairwise Bures-Wasserstein distances for ``GBWAtt`` / ``BWM`` attention.

    Precomputes ``P_i^{1/2}`` and ``tr(P_i)``, ``tr(Q_j)`` in ``O(T + S)`` instead of
    ``O(T * S)`` before evaluating the cross-fidelity trace ``tr((P_i^{1/2} Q_j P_i^{1/2})^{1/2})``.
    """
    from spd_learn.functional.core import matrix_sqrt
    from spd_learn.functional.numerical import get_epsilon

    with _no_hpu_autocast(P.device.type):
        orig_dtype = P.dtype
        P_sym = ensure_sym(P)
        Q_sym = ensure_sym(Q)
        n = P_sym.shape[-1]
        hpu_path = is_hpu_tensor(P_sym)
        floor = float(get_epsilon(orig_dtype, "eigval_sqrt")) if eps is None else float(eps)
        if P is Q:
            a = b = (
                matrix_sqrt.apply(P_sym.reshape(-1, n, n)).reshape_as(P_sym)
                if (hpu_path and P_sym.ndim > 3)
                else matrix_sqrt.apply(P_sym)
            )
        elif P_sym.shape == Q_sym.shape:
            cat = torch.cat([P_sym, Q_sym], dim=0)
            cat_rt = (
                matrix_sqrt.apply(cat.reshape(-1, n, n)).reshape_as(cat)
                if (hpu_path and cat.ndim > 3)
                else matrix_sqrt.apply(cat)
            )
            a, b = cat_rt.chunk(2, dim=0)
        else:
            a = (
                matrix_sqrt.apply(P_sym.reshape(-1, n, n)).reshape_as(P_sym)
                if (hpu_path and P_sym.ndim > 3)
                else matrix_sqrt.apply(P_sym)
            )
            b = (
                matrix_sqrt.apply(Q_sym.reshape(-1, n, n)).reshape_as(Q_sym)
                if (hpu_path and Q_sym.ndim > 3)
                else matrix_sqrt.apply(Q_sym)
            )

        if orig_dtype == torch.float32 and not hpu_path and P.device.type != "mps":
            a_w, b_w = a.double(), b.double()
            eig_floor = 0.0
        else:
            a_w, b_w = a, b
            eig_floor = floor * floor

        tr_P = a_w.square().sum(dim=(-2, -1)).unsqueeze(-1)
        tr_Q = b_w.square().sum(dim=(-2, -1)).unsqueeze(-2)
        q_clamped = ensure_sym(b_w @ b_w.mT)
        a_i = a_w.unsqueeze(-3)
        prod = ensure_sym(a_i @ q_clamped.unsqueeze(-4) @ a_i)
        if hpu_path and prod.ndim > 3:
            eig_prod = torch.linalg.eigvalsh(prod.reshape(-1, n, n)).reshape(*prod.shape[:-2], n)
        else:
            eig_prod = torch.linalg.eigvalsh(prod)
        same = (P_sym.unsqueeze(-3) == Q_sym.unsqueeze(-4)).all(dim=(-2, -1))
        # Guard eig_prod > 0 so backward through sqrt has finite derivative even when a_i*b_j is singular
        pos_eig = eig_prod > max(eig_floor, 1e-30)
        safe_eig = torch.where(pos_eig, eig_prod, torch.ones_like(eig_prod)).sqrt()
        cross_tr = torch.where(pos_eig, safe_eig, torch.zeros_like(eig_prod)).sum(dim=-1)
        d_sq = (tr_P + tr_Q - 2.0 * cross_tr).clamp_min(0.0)
        d_sq = torch.where(same, torch.zeros_like(d_sq), d_sq)
        if squared:
            return d_sq.to(dtype=orig_dtype)
        positive = d_sq > 0
        safe = torch.where(positive, d_sq, torch.ones_like(d_sq)).sqrt()
        return torch.where(positive, safe, torch.zeros_like(d_sq)).to(dtype=orig_dtype)


def pairwise_lem_distance(
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    squared: bool = False,
) -> torch.Tensor:
    """``O(T + S)`` isometric vectorized Log-Euclidean pairwise distance (zero 5-D matrix diff)."""
    from spd_learn.functional.core import matrix_log

    with _no_hpu_autocast(P.device.type):
        P_s = ensure_sym(P)
        n = P_s.shape[-1]
        if P is Q:
            log_P = log_Q = matrix_log.apply(
                P_s.reshape(-1, n, n) if (is_hpu_tensor(P_s) and P_s.ndim > 3) else P_s
            ).reshape_as(P_s)
        elif P.shape == Q.shape:
            Q_s = ensure_sym(Q)
            cat = torch.cat([P_s, Q_s], dim=0)
            cat_log = matrix_log.apply(
                cat.reshape(-1, n, n) if (is_hpu_tensor(cat) and cat.ndim > 3) else cat
            ).reshape_as(cat)
            log_P, log_Q = cat_log.chunk(2, dim=0)
        else:
            Q_s = ensure_sym(Q)
            log_P = matrix_log.apply(
                P_s.reshape(-1, n, n) if (is_hpu_tensor(P_s) and P_s.ndim > 3) else P_s
            ).reshape_as(P_s)
            log_Q = matrix_log.apply(
                Q_s.reshape(-1, n, n) if (is_hpu_tensor(Q_s) and Q_s.ndim > 3) else Q_s
            ).reshape_as(Q_s)

        v_p = sym_to_upper(log_P, preserve_norm=True, upper=True)
        v_q = sym_to_upper(log_Q, preserve_norm=True, upper=True)
        diff = v_p.unsqueeze(-2) - v_q.unsqueeze(-3)
        d_sq = diff.square().sum(dim=-1)
        if squared:
            return d_sq
        positive = d_sq > 0
        safe = torch.where(positive, d_sq, torch.ones_like(d_sq)).sqrt()
        return torch.where(positive, safe, torch.zeros_like(d_sq))


def pairwise_lcm_distance(
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    squared: bool = False,
) -> torch.Tensor:
    """``O(T + S)`` packed lower-triangular Log-Cholesky pairwise distance (zero 5-D matrix diff)."""
    from spd_learn.functional.metrics import cholesky_log

    with _no_hpu_autocast(P.device.type):
        P_s = ensure_sym(P)
        if P is Q:
            chol_P = chol_Q = cholesky_log.apply(P_s)
        elif P.shape == Q.shape:
            Q_s = ensure_sym(Q)
            cat = torch.cat([P_s, Q_s], dim=0)
            chol_P, chol_Q = cholesky_log.apply(cat).chunk(2, dim=0)
        else:
            Q_s = ensure_sym(Q)
            chol_P = cholesky_log.apply(P_s)
            chol_Q = cholesky_log.apply(Q_s)

        v_p = sym_to_upper(chol_P, preserve_norm=False, upper=False)
        v_q = sym_to_upper(chol_Q, preserve_norm=False, upper=False)
        diff = v_p.unsqueeze(-2) - v_q.unsqueeze(-3)
        d_sq = diff.square().sum(dim=-1)
        if squared:
            return d_sq
        positive = d_sq > 0
        safe = torch.where(positive, d_sq, torch.ones_like(d_sq)).sqrt()
        return torch.where(positive, safe, torch.zeros_like(d_sq))


__all__ = [
    "OP_EXP",
    "OP_INV_SQRT",
    "OP_LOG",
    "OP_POWER",
    "OP_SQRT",
    "clamped_log_eig",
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
    "pairwise_airm_distance",
    "pairwise_bures_distance",
    "pairwise_lcm_distance",
    "pairwise_lem_distance",
    "small_gevd_reduce",
    "small_solve_lt",
    "sym_to_upper",
    "vec_to_sym",
]
