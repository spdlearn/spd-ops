# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Reversible runtime hooks into ``spd_learn`` across CPU, Apple MPS, and CUDA."""

from __future__ import annotations

import sys
import threading

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

from ._cpu import cpu_ext_status, get_cpu_ext
from .mps_kernels import MPS_SHADER_AVAILABLE
from .ops import (
    OP_EXP,
    OP_INV_SQRT,
    OP_LOG,
    OP_POWER,
    OP_SQRT,
    can_use_small_cpu_gevd,
    ensure_sym,
    loewner_exp,
    loewner_generic,
    loewner_generic_hadamard,
    loewner_hadamard,
    loewner_inv_sqrt,
    loewner_log,
    loewner_phi_hadamard,
    loewner_power,
    loewner_psi_hadamard,
    loewner_sqrt,
    small_gevd_reduce,
    small_solve_lt,
    sym_to_upper,
    vec_to_sym,
)
from .triton_kernels import TRITON_AVAILABLE

_LOCK = threading.RLock()
_ENABLED = False
_SAVED: List[Tuple[Any, str, Any]] = []
_ORIG_LOEWNER: Dict[int, Callable[..., torch.Tensor]] = {}
_ORIG_LOEWNER_GENERIC: Optional[Callable[..., torch.Tensor]] = None
_ORIG_SYM_TO_UPPER: Optional[Callable[..., torch.Tensor]] = None
_ORIG_VEC_TO_SYM: Optional[Callable[..., torch.Tensor]] = None
_ORIG_ENSURE_SYM: Optional[Callable[..., torch.Tensor]] = None
_ACTIVE_HOOKS: List[str] = []
_ACTIVE_KWARGS: Dict[str, Any] = {}


def _ensure_originals() -> None:
    global _ORIG_LOEWNER_GENERIC, _ORIG_SYM_TO_UPPER, _ORIG_VEC_TO_SYM, _ORIG_ENSURE_SYM
    if _ORIG_LOEWNER:
        return
    from spd_learn.functional import core as sl_core
    from spd_learn.functional import loewner as sl_loewner
    from spd_learn.functional import utils as sl_utils

    _ORIG_LOEWNER[OP_EXP] = sl_loewner.loewner_exp
    _ORIG_LOEWNER[OP_LOG] = sl_loewner.loewner_log
    _ORIG_LOEWNER[OP_SQRT] = sl_loewner.loewner_sqrt
    _ORIG_LOEWNER[OP_INV_SQRT] = sl_loewner.loewner_inv_sqrt
    _ORIG_LOEWNER[OP_POWER] = sl_loewner.loewner_power
    _ORIG_LOEWNER_GENERIC = sl_loewner.loewner_generic
    _ORIG_SYM_TO_UPPER = sl_core.sym_to_upper
    _ORIG_VEC_TO_SYM = sl_core.vec_to_sym
    _ORIG_ENSURE_SYM = sl_utils.ensure_sym


def get_original_loewner(op: int) -> Callable[..., torch.Tensor]:
    _ensure_originals()
    return _ORIG_LOEWNER[op]


def get_original_loewner_generic() -> Callable[..., torch.Tensor]:
    _ensure_originals()
    assert _ORIG_LOEWNER_GENERIC is not None
    return _ORIG_LOEWNER_GENERIC


def get_original_sym_to_upper() -> Callable[..., torch.Tensor]:
    _ensure_originals()
    assert _ORIG_SYM_TO_UPPER is not None
    return _ORIG_SYM_TO_UPPER


def get_original_vec_to_sym() -> Callable[..., torch.Tensor]:
    _ensure_originals()
    assert _ORIG_VEC_TO_SYM is not None
    return _ORIG_VEC_TO_SYM


def _patch_attr(obj: Any, attr: str, value: Any) -> None:
    _SAVED.append((obj, attr, getattr(obj, attr)))
    setattr(obj, attr, value)


def _patch_all_spd_learn_refs(orig_fn: Any, new_fn: Any, attr_name: str) -> None:
    """Replace ``attr_name`` across every loaded ``spd_learn`` module pointing to ``orig_fn``."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not (
            mod_name == "spd_learn" or mod_name.startswith("spd_learn.")
        ):
            continue
        if vars(mod).get(attr_name) is orig_fn:
            _patch_attr(mod, attr_name, new_fn)


def _match_gevd_loewner(
    loewner_fn: Any,
    gevd_mod: Any,
    dtype: torch.dtype,
    get_epsilon: Callable[[torch.dtype, str], float],
) -> Optional[Tuple[int, Optional[float]]]:
    if loewner_fn is gevd_mod._loewner_log_clamped:
        return OP_LOG, get_epsilon(dtype, "eigval_log")
    if loewner_fn is gevd_mod._loewner_sqrt_clamped:
        return OP_SQRT, get_epsilon(dtype, "eigval_sqrt")
    if loewner_fn is _ORIG_LOEWNER.get(OP_EXP) or loewner_fn is loewner_exp:
        return OP_EXP, None
    if loewner_fn is _ORIG_LOEWNER.get(OP_LOG) or loewner_fn is loewner_log:
        return OP_LOG, None
    if loewner_fn is _ORIG_LOEWNER.get(OP_SQRT) or loewner_fn is loewner_sqrt:
        return OP_SQRT, None
    if loewner_fn is _ORIG_LOEWNER.get(OP_INV_SQRT) or loewner_fn is loewner_inv_sqrt:
        return OP_INV_SQRT, None
    return None


def _install_evd_backward_hooks(core_mod: Any, autograd_mod: Any) -> None:
    """Fuse ``K * grad_eigenbasis`` inside EVD spectral ops without materializing ``K``."""
    from spd_learn.functional.autograd import _matrix_log_threshold
    from spd_learn.functional.numerical import get_epsilon

    def _fused_modeig_backward(
        grad_eigenbasis, s, U, s_modified, derivative, *args, loewner_matrix=None
    ):
        if loewner_matrix is None:
            s_derivative = derivative(s, *args)
            LG = loewner_generic_hadamard(s, s_modified, s_derivative, grad_eigenbasis)
        else:
            LG = loewner_matrix * grad_eigenbasis
        return U @ LG @ U.mT

    orig_modeig_bwd = autograd_mod._modeig_backward
    _patch_all_spd_learn_refs(orig_modeig_bwd, _fused_modeig_backward, "_modeig_backward")

    @staticmethod
    def _matrix_log_bwd(ctx, grad_output):
        s, U, _, clamp_min = ctx.saved_tensors
        threshold = _matrix_log_threshold(s.dtype, clamp_min)
        G = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
        LG = loewner_hadamard(s, G, OP_LOG, threshold=threshold)
        return U @ LG @ U.mT, None

    @staticmethod
    def _matrix_exp_bwd(ctx, grad_output):
        s, U, _ = ctx.saved_tensors
        G = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
        LG = loewner_hadamard(s, G, OP_EXP)
        return U @ LG @ U.mT

    @staticmethod
    def _matrix_sqrt_bwd(ctx, grad_output):
        s, U, _ = ctx.saved_tensors
        threshold = get_epsilon(s.dtype, "eigval_sqrt")
        G = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
        LG = loewner_hadamard(s, G, OP_SQRT, threshold=threshold)
        return U @ LG @ U.mT

    @staticmethod
    def _matrix_inv_sqrt_bwd(ctx, grad_output):
        s, U, _ = ctx.saved_tensors
        threshold = get_epsilon(s.dtype, "eigval_inv_sqrt")
        G = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
        LG = loewner_hadamard(s, G, OP_INV_SQRT, threshold=threshold)
        return U @ LG @ U.mT

    @staticmethod
    def _matrix_sqrt_inv_bwd(ctx, grad_output_sqrt, grad_output_invsqrt):
        s, U, _, _ = ctx.saved_tensors
        total_eig = None
        if grad_output_sqrt is not None:
            G_s = U.mT @ ensure_sym(grad_output_sqrt.to(U.dtype)) @ U
            total_eig = loewner_hadamard(
                s, G_s, OP_SQRT, threshold=get_epsilon(s.dtype, "eigval_sqrt")
            )
        if grad_output_invsqrt is not None:
            G_i = U.mT @ ensure_sym(grad_output_invsqrt.to(U.dtype)) @ U
            term = loewner_hadamard(
                s, G_i, OP_INV_SQRT, threshold=get_epsilon(s.dtype, "eigval_inv_sqrt")
            )
            total_eig = term if total_eig is None else total_eig + term
        if total_eig is None:
            return None
        return U @ total_eig @ U.mT

    @staticmethod
    def _matrix_power_bwd(ctx, grad_output):
        s, U, s_modified, exponent = ctx.saved_tensors
        needs_grad_X, needs_grad_exponent = ctx.needs_input_grad
        grad_out = grad_output.to(U.dtype)
        grad_eigenbasis = (
            U.mT @ (ensure_sym(grad_out) if needs_grad_X else grad_out) @ U
        )
        threshold = get_epsilon(s.dtype, "eigval_power")
        grad_X = None
        if needs_grad_X:
            if exponent.ndim == 0 or exponent.shape[-1] == 1:
                LG = loewner_hadamard(
                    s, grad_eigenbasis, OP_POWER, exponent=exponent, threshold=threshold
                )
                grad_X = U @ LG @ U.mT
            else:
                grad_X = _fused_modeig_backward(
                    grad_eigenbasis,
                    s,
                    U,
                    s_modified,
                    core_mod.matrix_power.derivative,
                    exponent,
                )

        grad_exponent = None
        if needs_grad_exponent:
            diag_G = grad_eigenbasis.diagonal(dim1=-2, dim2=-1)
            exp_g = s_modified * torch.log(s.clamp(min=threshold))
            exp_g = torch.where(s > threshold, exp_g, 0.0)
            grad_exponent = (diag_G * exp_g).sum_to_size(exponent.shape)

        return grad_X, grad_exponent

    _patch_attr(core_mod.matrix_log, "backward", _matrix_log_bwd)
    _patch_attr(core_mod.matrix_exp, "backward", _matrix_exp_bwd)
    _patch_attr(core_mod.matrix_sqrt, "backward", _matrix_sqrt_bwd)
    _patch_attr(core_mod.matrix_inv_sqrt, "backward", _matrix_inv_sqrt_bwd)
    _patch_attr(core_mod.matrix_sqrt_inv, "backward", _matrix_sqrt_inv_bwd)
    _patch_attr(core_mod.matrix_power, "backward", _matrix_power_bwd)


def _install_gevd_backward_hooks(gevd_mod: Any) -> None:
    from spd_learn.functional.numerical import get_epsilon

    orig_phi_bwd = gevd_mod._GEVDPhi.backward
    orig_psi_bwd = gevd_mod._GEVDPsi.backward

    @staticmethod
    def _fused_phi_bwd(ctx, grad_output):
        lam, A, B, f_lam = ctx.saved_tensors
        spec = _match_gevd_loewner(ctx.loewner_fn, gevd_mod, lam.dtype, get_epsilon)
        if spec is None:
            return orig_phi_bwd(ctx, grad_output)
        op, thresh = spec
        need_P, need_Q = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        J = ensure_sym(A @ grad_output.to(A.dtype) @ A.mT)
        KJ, ZJ = loewner_phi_hadamard(
            lam, f_lam, J, op, None, thresh, need_Q=need_Q, need_P=need_P
        )
        grad_Q = (
            ensure_sym(B @ KJ @ B.mT).sum_to_size(ctx.Q_shape)
            if (need_Q and KJ is not None)
            else None
        )
        grad_P = (
            ensure_sym(B @ ZJ @ B.mT).sum_to_size(ctx.P_shape)
            if (need_P and ZJ is not None)
            else None
        )
        return grad_P, grad_Q, None, None, None, None, None

    @staticmethod
    def _fused_geo_bwd(ctx, grad_output):
        lam, A, B, f_lam, t_exp = ctx.saved_tensors
        needs_P, needs_Q, needs_t = ctx.needs_input_grad[:3]
        J = ensure_sym(A @ grad_output.to(A.dtype) @ A.mT)

        grad_P = grad_Q = None
        if needs_P or needs_Q:
            KJ, ZJ = loewner_phi_hadamard(
                lam,
                f_lam,
                J,
                OP_POWER,
                t_exp,
                ctx.threshold,
                need_Q=needs_Q,
                need_P=needs_P,
            )
            if needs_Q and KJ is not None:
                grad_Q = ensure_sym(B @ KJ @ B.mT).sum_to_size(ctx.Q_shape)
            if needs_P and ZJ is not None:
                grad_P = ensure_sym(B @ ZJ @ B.mT).sum_to_size(ctx.P_shape)

        grad_t = None
        if needs_t and ctx.t_is_tensor:
            diag_J = J.diagonal(dim1=-2, dim2=-1)
            log_lam = lam.clamp(min=ctx.threshold).log()
            term = torch.where(lam > ctx.threshold, f_lam * log_lam, 0.0)
            grad_t = (diag_J * term).sum(dim=-1).sum_to_size(ctx.t_orig_shape)

        return grad_P, grad_Q, grad_t, None

    @staticmethod
    def _fused_psi_bwd(ctx, grad_output):
        lam, A, B, f_lam = ctx.saved_tensors
        spec = _match_gevd_loewner(ctx.loewner_fn, gevd_mod, lam.dtype, get_epsilon)
        if spec is None:
            return orig_psi_bwd(ctx, grad_output)
        op, thresh = spec
        need_P, need_Q = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        J = A @ grad_output.to(A.dtype).mT @ B
        H, W = loewner_psi_hadamard(
            lam, f_lam, J, op, None, thresh, need_Q=need_Q, need_P=need_P
        )
        grad_Q = (
            ensure_sym(B @ H @ B.mT).sum_to_size(ctx.Q_shape)
            if (need_Q and H is not None)
            else None
        )
        grad_P = (
            ensure_sym(B @ W @ B.mT).sum_to_size(ctx.P_shape)
            if (need_P and W is not None)
            else None
        )
        return grad_P, grad_Q, None, None, None, None

    @staticmethod
    def _fused_pt_bwd(ctx, grad_output):
        lam, A, B, f_lam, E, V = ctx.saved_tensors
        needs_V, needs_P, needs_Q = ctx.needs_input_grad[:3]
        grad_out = grad_output.to(E.dtype)
        grad_V = (
            ensure_sym(E @ grad_out @ E.mT).sum_to_size(ctx.V_shape)
            if needs_V
            else None
        )
        grad_P = grad_Q = None
        if needs_P or needs_Q:
            E_bar = (ensure_sym(V) @ E @ (grad_out + grad_out.mT)).sum_to_size(E.shape)
            J = A @ E_bar.to(A.dtype).mT @ B
            H, W = loewner_psi_hadamard(
                lam,
                f_lam,
                J,
                OP_SQRT,
                None,
                ctx.threshold,
                need_Q=needs_Q,
                need_P=needs_P,
            )
            if needs_Q and H is not None:
                grad_Q = ensure_sym(B @ H @ B.mT).sum_to_size(ctx.Q_shape)
            if needs_P and W is not None:
                grad_P = ensure_sym(B @ W @ B.mT).sum_to_size(ctx.P_shape)
        return grad_V, grad_P, grad_Q, None

    _patch_attr(gevd_mod._GEVDPhi, "backward", _fused_phi_bwd)
    _patch_attr(gevd_mod._GEVDGeodesic, "backward", _fused_geo_bwd)
    _patch_attr(gevd_mod._GEVDPsi, "backward", _fused_psi_bwd)
    _patch_attr(gevd_mod._GEVDParallelTransport, "backward", _fused_pt_bwd)


def _compress_broadcast_batch(P: torch.Tensor) -> Optional[torch.Tensor]:
    """Detect zero-stride broadcast leading dimensions on ``P`` (from ``broadcast_tensors``).

    When ``P`` was broadcast across >= 4 batch/token elements (e.g. shared Fréchet mean
    ``(1, C, C)`` vs ``(B, C, C)`` in ``SPDBatchNormMeanVar`` / ``SPDRMLR``, or query
    tokens ``(B, H, T, 1, D, D)`` vs ``(B, H, 1, S, D, D)`` in ``GyroAtt``), returns the
    unbroadcast slice ``P_uniq`` so ``chol(P)`` and ``L^{-1}`` are computed once and
    applied via batched GEMM instead of ``B`` redundant Choleskys + triangular solves.
    """
    if P.ndim < 3 or P.shape[-1] == 0:
        return None
    strides = P.stride()
    ratio = 1
    slc: List[slice] = []
    for d in range(P.ndim - 2):
        if P.shape[d] > 1 and strides[d] == 0:
            ratio *= P.shape[d]
            slc.append(slice(0, 1))
        else:
            slc.append(slice(None))
    if ratio < 4:
        return None
    slc.extend((slice(None), slice(None)))
    return P[tuple(slc)]


def _install_small_cholesky_hooks(gevd_mod: Any, *, broadcast_gevd: bool = True) -> None:
    from spd_learn.functional.numerical import get_epsilon

    orig_gevd = gevd_mod._gevd
    orig_gevd_eigvals = gevd_mod._gevd_eigvals

    def _fast_gevd(
        P: torch.Tensor,
        Q: torch.Tensor,
        *,
        precond: bool = False,
        compute_B: bool = True,
    ):
        P_uniq = _compress_broadcast_batch(P) if broadcast_gevd else None
        if P_uniq is not None:
            n = P_uniq.shape[-1]
            P_u_sym = ensure_sym(P_uniq)
            Q_sym = ensure_sym(Q)
            d = d_inv = None
            if precond:
                diag_floor = get_epsilon(P_u_sym.dtype, "eigval_sqrt")
                d_inv = P_u_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).sqrt()
                d = d_inv.reciprocal()
                scale = d.unsqueeze(-1) * d.unsqueeze(-2)
                P_u_work = P_u_sym * scale
                Q_work = Q_sym * scale
            else:
                P_u_work, Q_work = P_u_sym, Q_sym

            L_u = torch.linalg.cholesky(P_u_work)
            eye = torch.eye(n, dtype=L_u.dtype, device=L_u.device).expand_as(L_u)
            Linv_u = torch.linalg.solve_triangular(L_u, eye, upper=False)
            C = ensure_sym(Linv_u @ Q_work @ Linv_u.mT)
            lam, U = torch.linalg.eigh(C)
            A = (L_u @ U).mT
            if d_inv is not None:
                A = A * d_inv.unsqueeze(-2)

            B = None
            if compute_B:
                B = Linv_u.mT @ U
                if d is not None:
                    B = d.unsqueeze(-1) * B
            return lam, A, B

        if not can_use_small_cpu_gevd(P):
            return orig_gevd(P, Q, precond=precond, compute_B=compute_B)

        P_sym = ensure_sym(P)
        Q_sym = ensure_sym(Q)
        if precond:
            diag_floor = get_epsilon(P_sym.dtype, "eigval_sqrt")
            d_inv = P_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).sqrt()
            d = d_inv.reciprocal()
            P_work = P_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
            Q_work = Q_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
        else:
            P_work, Q_work = P_sym, Q_sym

        L, C = small_gevd_reduce(P_work, Q_work)
        lam, U = torch.linalg.eigh(C)
        A = (L @ U).mT
        if precond:
            A = A * d_inv.unsqueeze(-2)

        B = None
        if compute_B:
            B = small_solve_lt(L, U)
            if precond:
                B = d.unsqueeze(-1) * B
        return lam, A, B

    def _fast_gevd_eigvals(
        P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
    ) -> torch.Tensor:
        P_uniq = _compress_broadcast_batch(P) if broadcast_gevd else None
        if P_uniq is not None:
            n = P_uniq.shape[-1]
            P_u_sym = ensure_sym(P_uniq)
            Q_sym = ensure_sym(Q)
            if precond:
                diag_floor = get_epsilon(P_u_sym.dtype, "eigval_sqrt")
                d = P_u_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).rsqrt()
                scale = d.unsqueeze(-1) * d.unsqueeze(-2)
                P_u_work = P_u_sym * scale
                Q_work = Q_sym * scale
            else:
                P_u_work, Q_work = P_u_sym, Q_sym

            L_u = torch.linalg.cholesky(P_u_work)
            eye = torch.eye(n, dtype=L_u.dtype, device=L_u.device).expand_as(L_u)
            Linv_u = torch.linalg.solve_triangular(L_u, eye, upper=False)
            C = ensure_sym(Linv_u @ Q_work @ Linv_u.mT)
            return torch.linalg.eigvalsh(C)

        if not can_use_small_cpu_gevd(P):
            return orig_gevd_eigvals(P, Q, precond=precond)

        P_sym = ensure_sym(P)
        Q_sym = ensure_sym(Q)
        if precond:
            diag_floor = get_epsilon(P_sym.dtype, "eigval_sqrt")
            d = P_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).rsqrt()
            P_work = P_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
            Q_work = Q_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
        else:
            P_work, Q_work = P_sym, Q_sym

        _, C = small_gevd_reduce(P_work, Q_work)
        return torch.linalg.eigvalsh(C)

    _patch_attr(gevd_mod, "_gevd", _fast_gevd)
    _patch_attr(gevd_mod, "_gevd_eigvals", _fast_gevd_eigvals)


def enable(
    *,
    loewner: bool = True,
    fused_evd_backward: bool = True,
    fused_gevd_backward: bool = True,
    small_cholesky: bool = True,
    broadcast_gevd: bool = True,
    sym_ops: bool = True,
    verbose: bool = False,
) -> Callable[[], None]:
    """Enable ``spd_ops`` native CPU (C++), Apple MPS (Metal), and CUDA (Triton) hooks.

    Returns a zero-argument callable that restores ``spd_learn`` to its exact
    unpatched state (equivalent to calling :func:`disable`).
    """
    global _ENABLED

    with _LOCK:
        if _ENABLED:
            disable()

        get_cpu_ext(verbose=verbose)
        _ensure_originals()

        import spd_learn.functional.autograd as sl_autograd
        import spd_learn.functional.core as sl_core
        import spd_learn.functional.gevd as sl_gevd

        if loewner:
            _patch_all_spd_learn_refs(_ORIG_LOEWNER[OP_EXP], loewner_exp, "loewner_exp")
            _patch_all_spd_learn_refs(_ORIG_LOEWNER[OP_LOG], loewner_log, "loewner_log")
            _patch_all_spd_learn_refs(_ORIG_LOEWNER[OP_SQRT], loewner_sqrt, "loewner_sqrt")
            _patch_all_spd_learn_refs(
                _ORIG_LOEWNER[OP_INV_SQRT], loewner_inv_sqrt, "loewner_inv_sqrt"
            )
            _patch_all_spd_learn_refs(
                _ORIG_LOEWNER[OP_POWER], loewner_power, "loewner_power"
            )
            _patch_all_spd_learn_refs(
                _ORIG_LOEWNER_GENERIC, loewner_generic, "loewner_generic"
            )
            _ACTIVE_HOOKS.append("loewner")

        if fused_evd_backward:
            _install_evd_backward_hooks(sl_core, sl_autograd)
            _ACTIVE_HOOKS.append("fused_evd_backward")

        if fused_gevd_backward:
            _install_gevd_backward_hooks(sl_gevd)
            _ACTIVE_HOOKS.append("fused_gevd_backward")

        if small_cholesky or broadcast_gevd:
            _install_small_cholesky_hooks(sl_gevd, broadcast_gevd=broadcast_gevd)
            if small_cholesky:
                _ACTIVE_HOOKS.append("small_cholesky")
            if broadcast_gevd:
                _ACTIVE_HOOKS.append("broadcast_gevd")

        if sym_ops:
            _patch_all_spd_learn_refs(_ORIG_ENSURE_SYM, ensure_sym, "ensure_sym")
            _patch_all_spd_learn_refs(_ORIG_SYM_TO_UPPER, sym_to_upper, "sym_to_upper")
            _patch_all_spd_learn_refs(_ORIG_VEC_TO_SYM, vec_to_sym, "vec_to_sym")
            _ACTIVE_HOOKS.append("sym_ops")

        _ACTIVE_KWARGS.clear()
        _ACTIVE_KWARGS.update(
            loewner=loewner,
            fused_evd_backward=fused_evd_backward,
            fused_gevd_backward=fused_gevd_backward,
            small_cholesky=small_cholesky,
            broadcast_gevd=broadcast_gevd,
            sym_ops=sym_ops,
            verbose=verbose,
        )
        _ENABLED = True
        return disable


def disable() -> None:
    """Restore all patched ``spd_learn`` symbols to their original implementations."""
    global _ENABLED

    with _LOCK:
        for obj, attr, orig in reversed(_SAVED):
            setattr(obj, attr, orig)
        _SAVED.clear()
        _ACTIVE_HOOKS.clear()
        _ACTIVE_KWARGS.clear()
        _ENABLED = False


@contextmanager
def enabled(**kwargs: Any) -> Iterator[None]:
    """Context manager that temporarily enables ``spd_ops`` and restores prior state."""
    was_enabled = _ENABLED
    prev_kwargs = dict(_ACTIVE_KWARGS)
    enable(**kwargs)
    try:
        yield
    finally:
        if was_enabled:
            enable(**prev_kwargs)
        else:
            disable()


def is_enabled() -> bool:
    return _ENABLED


def status() -> Dict[str, Any]:
    """Report active hooks and available CPU / Apple MPS / CUDA backends."""
    cpu_ok, cpu_err = cpu_ext_status()
    return {
        "enabled": _ENABLED,
        "hooks": list(_ACTIVE_HOOKS),
        "cpu_ext": cpu_ok,
        "cpu_ext_error": cpu_err,
        "mps_metal": MPS_SHADER_AVAILABLE,
        "triton": TRITON_AVAILABLE,
        "cuda": torch.cuda.is_available(),
    }
