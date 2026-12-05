# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Reversible runtime hooks into ``spd_learn`` across CPU, Apple MPS, CUDA, and Intel Gaudi HPU."""

from __future__ import annotations

import sys
import threading

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

from ._cpu import cpu_ext_status, get_cpu_ext
from .hpu_kernels import (
    HPU_AVAILABLE,
    HPU_OPS_INSTALLED,
    _no_hpu_autocast,
    cholesky_exp_hpu,
    cholesky_log_hpu,
    hpu_gevd_3d,
    hpu_gevd_eigvals_3d,
    is_hpu_tensor,
    maybe_enable_hpu_ops,
)
from ._parallel import _chunks, batched_eigh, batched_eigvalsh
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
    pairwise_bures_distance,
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
_HPU_OPS_UNDO: Optional[Callable[[], None]] = None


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
            E_bar = (
                ensure_sym(V.to(E.dtype)) @ E @ (grad_out + grad_out.mT)
            ).sum_to_size(E.shape)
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


def _install_small_cholesky_hooks(
    gevd_mod: Any, *, broadcast_gevd: bool = True, parallel_eigh: bool = True
) -> None:
    from spd_learn.functional.numerical import get_epsilon

    orig_gevd = gevd_mod._gevd
    orig_gevd_eigvals = gevd_mod._gevd_eigvals
    eigh = batched_eigh if parallel_eigh else torch.linalg.eigh
    eigvalsh = batched_eigvalsh if parallel_eigh else torch.linalg.eigvalsh

    def _parallel_gevd(P, Q, *, precond: bool = False, compute_B: bool = True):
        """``spd_learn``'s ``_gevd`` with the eigensolver split across threads."""
        L, C, d, d_inv = gevd_mod._cholesky_reduce(P, Q, precond=precond)
        lam, U = batched_eigh(C)
        with gevd_mod._no_autocast(L.device):
            A = (L @ U).mT
            if d_inv is not None:
                A = A * d_inv.unsqueeze(-2)
            B = None
            if compute_B:
                B = torch.linalg.solve_triangular(L.mT, U, upper=True)
                if d is not None:
                    B = d.unsqueeze(-1) * B
        return lam, A, B

    def _parallel_gevd_eigvals(P, Q, *, precond: bool = False):
        _, C, _, _ = gevd_mod._cholesky_reduce(P, Q, precond=precond)
        return batched_eigvalsh(C)

    if parallel_eigh:
        cpu_gevd, cpu_gevd_eigvals = _parallel_gevd, _parallel_gevd_eigvals
    else:
        cpu_gevd, cpu_gevd_eigvals = orig_gevd, orig_gevd_eigvals

    def _fast_gevd(
        P: torch.Tensor,
        Q: torch.Tensor,
        *,
        precond: bool = False,
        compute_B: bool = True,
    ):
        P_uniq = _compress_broadcast_batch(P) if broadcast_gevd else None
        if P_uniq is not None:
            with _no_hpu_autocast(P.device.type):
                n = P_uniq.shape[-1]
                hpu_path = is_hpu_tensor(P)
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

                if hpu_path and P_u_work.ndim > 3:
                    P_u_3d = P_u_work.reshape(-1, n, n)
                    L_u_3d = torch.linalg.cholesky(P_u_3d)
                    eye_3d = torch.eye(n, dtype=L_u_3d.dtype, device=L_u_3d.device).expand_as(L_u_3d)
                    Linv_u = torch.linalg.solve_triangular(L_u_3d, eye_3d, upper=False).reshape_as(
                        P_u_work
                    )
                    L_u = L_u_3d.reshape_as(P_u_work)
                else:
                    L_u = torch.linalg.cholesky(P_u_work)
                    eye = torch.eye(n, dtype=L_u.dtype, device=L_u.device).expand_as(L_u)
                    Linv_u = torch.linalg.solve_triangular(L_u, eye, upper=False)

                C = ensure_sym(Linv_u @ Q_work @ Linv_u.mT)
                if hpu_path and C.ndim > 3:
                    lam_3d, U_3d = torch.linalg.eigh(C.reshape(-1, n, n))
                    lam = lam_3d.reshape(*C.shape[:-2], n)
                    U = U_3d.reshape_as(C)
                else:
                    lam, U = eigh(C)

                A = (L_u @ U).mT
                if d_inv is not None:
                    A = A * d_inv.unsqueeze(-2)

                B = None
                if compute_B:
                    B = Linv_u.mT @ U
                    if d is not None:
                        B = d.unsqueeze(-1) * B
                return lam, A, B

        if is_hpu_tensor(P):
            return hpu_gevd_3d(P, Q, orig_gevd, precond=precond, compute_B=compute_B)

        if P.shape != Q.shape or not can_use_small_cpu_gevd(P):
            gevd = cpu_gevd if P.device.type == "cpu" else orig_gevd
            return gevd(P, Q, precond=precond, compute_B=compute_B)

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
        lam, U = eigh(C)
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
            with _no_hpu_autocast(P.device.type):
                n = P_uniq.shape[-1]
                hpu_path = is_hpu_tensor(P)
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

                if hpu_path and P_u_work.ndim > 3:
                    P_u_3d = P_u_work.reshape(-1, n, n)
                    L_u_3d = torch.linalg.cholesky(P_u_3d)
                    eye_3d = torch.eye(n, dtype=L_u_3d.dtype, device=L_u_3d.device).expand_as(L_u_3d)
                    Linv_u = torch.linalg.solve_triangular(L_u_3d, eye_3d, upper=False).reshape_as(
                        P_u_work
                    )
                else:
                    L_u = torch.linalg.cholesky(P_u_work)
                    eye = torch.eye(n, dtype=L_u.dtype, device=L_u.device).expand_as(L_u)
                    Linv_u = torch.linalg.solve_triangular(L_u, eye, upper=False)

                C = ensure_sym(Linv_u @ Q_work @ Linv_u.mT)
                if hpu_path and C.ndim > 3:
                    return torch.linalg.eigvalsh(C.reshape(-1, n, n)).reshape(*C.shape[:-2], n)
                return eigvalsh(C)

        if is_hpu_tensor(P):
            return hpu_gevd_eigvals_3d(P, Q, orig_gevd_eigvals, precond=precond)

        if P.shape != Q.shape or not can_use_small_cpu_gevd(P):
            gevd_eigvals = cpu_gevd_eigvals if P.device.type == "cpu" else orig_gevd_eigvals
            return gevd_eigvals(P, Q, precond=precond)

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
        return eigvalsh(C)

    _patch_attr(gevd_mod, "_gevd", _fast_gevd)
    _patch_attr(gevd_mod, "_gevd_eigvals", _fast_gevd_eigvals)


def _install_parallel_evd_hook(autograd_mod: Any) -> None:
    """Split the eigensolver of ``modeig_forward`` (ReEig, LogEig, ...) across threads."""
    orig_forward = autograd_mod.modeig_forward

    def _parallel_modeig_forward(X, applied_fct, *args):
        if _chunks(X) < 2:
            return orig_forward(X, applied_fct, *args)
        s, U = batched_eigh(X)
        s_modified = applied_fct(s, *args)
        output = (U * s_modified.to(dtype=X.dtype).unsqueeze(-2)) @ U.mT
        return output, s, U, s_modified

    _patch_all_spd_learn_refs(orig_forward, _parallel_modeig_forward, "modeig_forward")


def _is_unit_power(power: Any) -> bool:
    if isinstance(power, torch.Tensor):
        if power.requires_grad or power.numel() != 1 or torch.compiler.is_compiling():
            return False
        if power.device.type != "cpu":
            return False
        return abs(float(power.item()) - 1.0) < 1e-12
    return abs(float(power) - 1.0) < 1e-12


def _safe_sqrt_pos(d_sq: torch.Tensor) -> torch.Tensor:
    pos = d_sq > 0
    safe = torch.where(pos, d_sq, torch.ones_like(d_sq)).sqrt()
    return torch.where(pos, safe, torch.zeros_like(d_sq))


def _install_cholesky_hpu_hooks() -> None:
    """Eliminate HPU host sync, strided diagonal mutation, and 4D/5D synStatus 30 in Log-Cholesky."""
    try:
        from spd_learn.functional.metrics import log_cholesky as lc_mod
        from spd_learn.functional.numerical import get_epsilon
    except Exception:  # pragma: no cover
        return

    orig_log_cls = lc_mod.cholesky_log
    orig_exp_cls = lc_mod.cholesky_exp

    class _FastCholeskyLog:
        @staticmethod
        def apply(X: torch.Tensor) -> torch.Tensor:
            if is_hpu_tensor(X) and X.dtype in (torch.float32, torch.float64):
                return cholesky_log_hpu(X, float(get_epsilon(X.dtype, "eigval_log")))
            return orig_log_cls.apply(X)

    class _FastCholeskyExp:
        @staticmethod
        def apply(Y: torch.Tensor) -> torch.Tensor:
            if is_hpu_tensor(Y) and Y.dtype in (torch.float32, torch.float64):
                return cholesky_exp_hpu(Y)
            return orig_exp_cls.apply(Y)

    _patch_all_spd_learn_refs(orig_log_cls, _FastCholeskyLog, "cholesky_log")
    _patch_all_spd_learn_refs(orig_exp_cls, _FastCholeskyExp, "cholesky_exp")


def _install_attention_hooks() -> None:
    """Accelerate GBWAtt, GyroSPDAttention, and SymSPDAttention while preserving exact parity."""
    import math as _math

    from spd_learn.functional.core import (
        matrix_exp,
        matrix_inv_sqrt,
        matrix_log,
        matrix_power,
        matrix_sqrt,
        matrix_sqrt_inv,
    )
    from spd_learn.functional.numerical import numerical_config

    # 1. GBWAtt / generalized_bures_wasserstein hooks
    try:
        from spd_learn.functional.metrics import generalized_bures_wasserstein as gbw_fn_mod
        from spd_learn.modules import gbw as gbw_mod

        orig_gbw_chart = gbw_fn_mod.gbw_chart
        orig_gbw_inv_chart = gbw_fn_mod.gbw_inverse_chart
        orig_gbw_distance = gbw_fn_mod.gbw_distance
        orig_bw_att_mean = gbw_fn_mod.bw_attention_mean
        orig_gbw_mean = gbw_fn_mod.gbw_mean
        orig_gbw_att_fwd = gbw_mod.GBWAttention.forward

        def _use_strict_gbw(x: torch.Tensor, check_spd: Optional[bool]) -> bool:
            return (
                check_spd is True
                or bool(numerical_config.strict_spd_check)
                or x.dtype not in (torch.float32, torch.float64)
                or x.ndim < 2
                or x.shape[-1] != x.shape[-2]
                or x.shape[-1] < 1
                or x.numel() == 0
            )

        def _fast_gbw_chart(x: torch.Tensor, metric: torch.Tensor, power: Any = 1.0, *, check_spd: Optional[bool] = None) -> torch.Tensor:
            if _use_strict_gbw(x, check_spd) or _use_strict_gbw(metric, check_spd):
                return orig_gbw_chart(x, metric, power, check_spd=check_spd)
            gbw_fn_mod._positive_power(power, check_spd=False)
            with _no_hpu_autocast(x.device.type):
                whitening = ensure_sym(matrix_inv_sqrt.apply(ensure_sym(metric)))
                x_s = ensure_sym(x)
                powered = x_s if _is_unit_power(power) else ensure_sym(matrix_power.apply(x_s, power))
                return ensure_sym(whitening @ powered @ whitening)

        def _fast_gbw_inv_chart(x: torch.Tensor, metric: torch.Tensor, power: Any = 1.0, *, check_spd: Optional[bool] = None) -> torch.Tensor:
            if _use_strict_gbw(x, check_spd) or _use_strict_gbw(metric, check_spd):
                return orig_gbw_inv_chart(x, metric, power, check_spd=check_spd)
            gbw_fn_mod._positive_power(power, check_spd=False)
            with _no_hpu_autocast(x.device.type):
                root = ensure_sym(matrix_sqrt.apply(ensure_sym(metric)))
                cong = ensure_sym(root @ ensure_sym(x) @ root)
                return cong if _is_unit_power(power) else ensure_sym(matrix_power.apply(cong, 1.0 / power))

        def _fast_gbw_distance(
            x: torch.Tensor,
            y: torch.Tensor,
            metric: torch.Tensor,
            power: Any = 1.0,
            *,
            squared: bool = False,
            check_spd: Optional[bool] = None,
        ) -> torch.Tensor:
            if _use_strict_gbw(x, check_spd) or _use_strict_gbw(y, check_spd) or _use_strict_gbw(metric, check_spd):
                return orig_gbw_distance(x, y, metric, power, squared=squared, check_spd=check_spd)
            if x.ndim >= 4 and y.ndim == x.ndim and x.shape[-3] == 1 and y.shape[-4] == 1 and metric.ndim == 2:
                gbw_fn_mod._positive_power(power, check_spd=False)
                with _no_hpu_autocast(x.device.type):
                    whitening = ensure_sym(matrix_inv_sqrt.apply(ensure_sym(metric)))
                    xs, ys = ensure_sym(x.squeeze(-3)), ensure_sym(y.squeeze(-4))
                    if _is_unit_power(power):
                        px, py = xs, ys
                    elif xs.shape == ys.shape:
                        cat_p = ensure_sym(matrix_power.apply(torch.cat([xs, ys], dim=0), power))
                        px, py = cat_p.chunk(2, dim=0)
                    else:
                        px = ensure_sym(matrix_power.apply(xs, power))
                        py = ensure_sym(matrix_power.apply(ys, power))
                    cx = ensure_sym(whitening @ px @ whitening)
                    cy = ensure_sym(whitening @ py @ whitening)
                    val = pairwise_bures_distance(cx, cy, squared=True)
                    same = (x == y).all(dim=(-2, -1))
                    val = torch.where(same, torch.zeros_like(val), val)
                    scale = torch.as_tensor(power, dtype=val.dtype, device=val.device)
                    return val / (scale * scale) if squared else _safe_sqrt_pos(val) / scale
            return orig_gbw_distance(x, y, metric, power, squared=squared, check_spd=False)

        def _fast_bw_att_mean(
            values: torch.Tensor,
            weights: torch.Tensor,
            *,
            n_iter: int = 10,
            method: str = "fixed_point",
            check_spd: Optional[bool] = None,
        ) -> torch.Tensor:
            if (
                _use_strict_gbw(values, check_spd)
                or method not in {"fixed_point", "root"}
                or isinstance(n_iter, bool)
                or not isinstance(n_iter, int)
                or n_iter < 1
                or values.ndim < 3
                or weights.ndim < 2
                or weights.shape[-1] != values.shape[-3]
                or values.shape[-3] == 0
                or weights.dtype != values.dtype
                or weights.device != values.device
            ):
                return orig_bw_att_mean(values, weights, n_iter=n_iter, method=method, check_spd=check_spd)

            with _no_hpu_autocast(values.device.type):
                n = values.shape[-1]
                hpu_p = is_hpu_tensor(values)
                if method == "root":
                    vs = ensure_sym(values)
                    vrt = (
                        matrix_sqrt.apply(vs.reshape(-1, n, n)).reshape_as(vs)
                        if (hpu_p and vs.ndim > 3)
                        else matrix_sqrt.apply(vs)
                    )
                    mr = torch.einsum("...qk,...kij->...qij", weights, ensure_sym(vrt))
                    return ensure_sym(mr @ mr.mT)

                out_dtype = values.dtype
                if out_dtype == torch.float32 and values.device.type not in ("mps", "hpu") and not hpu_p:
                    v_w, w_w = ensure_sym(values.double()), weights.double()
                else:
                    v_w, w_w = ensure_sym(values), weights

                mean = ensure_sym(torch.einsum("...qk,...kij->...qij", w_w, v_w))
                for _ in range(n_iter):
                    if hpu_p and mean.ndim > 3:
                        rt_3d, inv_3d = matrix_sqrt_inv.apply(mean.reshape(-1, n, n))
                        root, inv = ensure_sym(rt_3d.reshape_as(mean)), ensure_sym(inv_3d.reshape_as(mean))
                    else:
                        rt_raw, inv_raw = matrix_sqrt_inv.apply(mean)
                        root, inv = ensure_sym(rt_raw), ensure_sym(inv_raw)
                    cross = ensure_sym(root.unsqueeze(-3) @ v_w.unsqueeze(-4) @ root.unsqueeze(-3))
                    c_sqrt = (
                        matrix_sqrt.apply(cross.reshape(-1, n, n)).reshape_as(cross)
                        if (hpu_p and cross.ndim > 3)
                        else matrix_sqrt.apply(cross)
                    )
                    total = torch.einsum("...qk,...qkij->...qij", w_w, ensure_sym(c_sqrt))
                    factor = inv @ total
                    mean = ensure_sym(factor @ factor.mT)
                return ensure_sym(mean.to(dtype=out_dtype))

        def _fast_gbw_mean(
            values: torch.Tensor,
            weights: torch.Tensor,
            metric: torch.Tensor,
            power: Any = 1.0,
            *,
            n_iter: int = 10,
            method: str = "fixed_point",
            check_spd: Optional[bool] = None,
        ) -> torch.Tensor:
            if _use_strict_gbw(values, check_spd) or _use_strict_gbw(metric, check_spd):
                return orig_gbw_mean(values, weights, metric, power, n_iter=n_iter, method=method, check_spd=check_spd)
            with _no_hpu_autocast(values.device.type):
                Ms, Mi = matrix_sqrt_inv.apply(ensure_sym(metric))
                Ms, Mi = ensure_sym(Ms), ensure_sym(Mi)
                vs = ensure_sym(values)
                vp = vs if _is_unit_power(power) else ensure_sym(matrix_power.apply(vs, power))
                charted = ensure_sym(Mi @ vp @ Mi)
                mean = _fast_bw_att_mean(charted, weights, n_iter=n_iter, method=method, check_spd=False)
                cong = ensure_sym(Ms @ mean @ Ms)
                return cong if _is_unit_power(power) else ensure_sym(matrix_power.apply(cong, 1.0 / power))

        def _fast_gbw_att_fwd(self: Any, x: torch.Tensor, *, return_weights: bool = False) -> Any:
            if (
                bool(numerical_config.strict_spd_check)
                or x.dtype not in (torch.float32, torch.float64)
                or x.ndim != 4
                or x.shape[1] == 0
                or x.shape[-2:] != (self.in_features, self.in_features)
            ):
                return orig_gbw_att_fwd(self, x, return_weights=return_weights)
            with _no_hpu_autocast(x.device.type):
                metric, power = self.geometry.metric, self.geometry.power
                Ms, Mi = matrix_sqrt_inv.apply(ensure_sym(metric))
                Ms, Mi = ensure_sym(Ms), ensure_sym(Mi)
                qkv = ensure_sym(torch.cat([self.q_trans(x), self.k_trans(x), self.v_trans(x)], dim=0))
                n = qkv.shape[-1]
                hpu_p = is_hpu_tensor(qkv)
                if _is_unit_power(power):
                    qkv_pow = qkv
                elif hpu_p and qkv.ndim > 3:
                    qkv_pow = ensure_sym(matrix_power.apply(qkv.reshape(-1, n, n), power).reshape_as(qkv))
                else:
                    qkv_pow = ensure_sym(matrix_power.apply(qkv, power))
                q, k, v = ensure_sym(Mi @ qkv_pow @ Mi).chunk(3, dim=0)
                d_sq = pairwise_bures_distance(q, k, squared=True)
                distance = _safe_sqrt_pos(d_sq) / power
                if self.temperature is not None:
                    distance = distance / self.temperature
                weights = (1.0 / (1.0 + torch.log1p(distance))).softmax(dim=-1)
                mean = _fast_bw_att_mean(v, weights, n_iter=self.n_iter, method=self.aggregation, check_spd=False)
                cong = ensure_sym(Ms @ mean @ Ms)
                if _is_unit_power(power):
                    output = cong
                elif hpu_p and cong.ndim > 3:
                    output = ensure_sym(matrix_power.apply(cong.reshape(-1, n, n), 1.0 / power).reshape_as(cong))
                else:
                    output = ensure_sym(matrix_power.apply(cong, 1.0 / power))
                return (output, weights) if return_weights else output

        _patch_all_spd_learn_refs(orig_gbw_chart, _fast_gbw_chart, "gbw_chart")
        _patch_all_spd_learn_refs(orig_gbw_inv_chart, _fast_gbw_inv_chart, "gbw_inverse_chart")
        _patch_all_spd_learn_refs(orig_gbw_distance, _fast_gbw_distance, "gbw_distance")
        _patch_all_spd_learn_refs(orig_bw_att_mean, _fast_bw_att_mean, "bw_attention_mean")
        _patch_all_spd_learn_refs(orig_gbw_mean, _fast_gbw_mean, "gbw_mean")
        _patch_attr(gbw_mod.GBWAttention, "forward", _fast_gbw_att_fwd)
    except Exception:  # pragma: no cover
        pass

    # 2. GyroSPDAttention & SymSPDAttention hooks
    try:
        from spd_learn.functional.batchnorm import spd_rebiasing
        from spd_learn.models import gyroatt as gyro_mod

        orig_gyro_fwd = gyro_mod.GyroSPDAttention.forward
        orig_sym_fwd = gyro_mod.SymSPDAttention.forward

        def _fast_gyro_fwd(self: Any, X: torch.Tensor) -> torch.Tensor:
            if X.dtype not in (torch.float32, torch.float64):
                return orig_gyro_fwd(self, X)
            with _no_hpu_autocast(X.device.type):
                Q, K, V = self.q_proj(X), self.k_proj(X), self.v_proj(X)
                qkv = torch.cat([Q, K, V], dim=0)
                n = qkv.shape[-1]
                hpu_p = is_hpu_tensor(qkv)
                scale = _math.sqrt(self.dim)
                if self.metric == "LEM":
                    log_qkv = (
                        matrix_log.apply(qkv.reshape(-1, n, n)).reshape_as(qkv)
                        if (hpu_p and qkv.ndim > 3)
                        else matrix_log.apply(qkv)
                    )
                    log_Q, log_K, log_V = log_qkv.chunk(3, dim=0)
                    vq = sym_to_upper(log_Q, preserve_norm=True, upper=True)
                    vk = sym_to_upper(log_K, preserve_norm=True, upper=True)
                    D = _safe_sqrt_pos((vq.unsqueeze(-2) - vk.unsqueeze(-3)).square().sum(dim=-1)) / scale
                    A = torch.nn.functional.softmax(1.0 / (1.0 + torch.log1p(D)), dim=-1)
                    w_log = torch.einsum("...ij,...jkl->...ikl", A, log_V)
                    bar_V = ensure_sym(
                        matrix_exp.apply(w_log.reshape(-1, n, n)).reshape_as(w_log)
                        if (hpu_p and w_log.ndim > 3)
                        else matrix_exp.apply(w_log)
                    )
                else:
                    chol_fn = gyro_mod.cholesky_log
                    cexp_fn = gyro_mod.cholesky_exp
                    chol_qkv = chol_fn.apply(qkv)
                    chol_Q, chol_K, chol_V = chol_qkv.chunk(3, dim=0)
                    vq = sym_to_upper(chol_Q, preserve_norm=False, upper=False)
                    vk = sym_to_upper(chol_K, preserve_norm=False, upper=False)
                    D = _safe_sqrt_pos((vq.unsqueeze(-2) - vk.unsqueeze(-3)).square().sum(dim=-1)) / scale
                    A = torch.nn.functional.softmax(1.0 / (1.0 + torch.log1p(D)), dim=-1)
                    bar_V = ensure_sym(cexp_fn.apply(torch.einsum("...ij,...jkl->...ikl", A, chol_V)))
                return spd_rebiasing(bar_V, matrix_sqrt.apply(self.bias))

        def _fast_sym_fwd(self: Any, X: torch.Tensor) -> torch.Tensor:
            rq, rk, rv = self.q_proj.rmlr, self.k_proj.rmlr, self.v_proj.rmlr
            if (
                X.dtype not in (torch.float32, torch.float64)
                or rq.input_tangent
                or rq.unidirectional
                or rq.in_channels != 1
                or self.q_proj.out_channels != 1
                or rq.act_power is not None
                or rq.alpha != 1.0
                or rq.beta != 0.0
            ):
                return orig_sym_fwd(self, X)

            with _no_hpu_autocast(X.device.type):
                met = self.metric
                n = X.shape[-1]
                hpu_p = is_hpu_tensor(X)
                P_stack = torch.stack([rq.reference, rk.reference, rv.reference], dim=0)

                if met == "LEM" or (met == "PEM" and rq.theta == 0.0):
                    X_log = (
                        matrix_log.apply(X.reshape(-1, n, n)).reshape_as(X)
                        if (hpu_p and X.ndim > 3)
                        else matrix_log.apply(X)
                    )
                    P_log = matrix_log.apply(P_stack)
                    Vq, Vk, Vv = X_log - P_log[0], X_log - P_log[1], X_log - P_log[2]
                elif met == "PEM":
                    th = rq.theta
                    X_p = (
                        matrix_power.apply(X.reshape(-1, n, n), th).reshape_as(X)
                        if (hpu_p and X.ndim > 3)
                        else matrix_power.apply(X, th)
                    )
                    P_p = matrix_power.apply(P_stack, th)
                    Vq, Vk, Vv = (X_p - P_p[0]) / th, (X_p - P_p[1]) / th, (X_p - P_p[2]) / th
                elif met == "LCM":
                    chol_fn = gyro_mod.cholesky_log
                    X_c = chol_fn.apply(X)
                    P_c = chol_fn.apply(P_stack)
                    Vq, Vk, Vv = X_c - P_c[0], X_c - P_c[1], X_c - P_c[2]
                elif met == "AIM":
                    P_isqrt = matrix_inv_sqrt.apply(P_stack)
                    X_exp = X.unsqueeze(0)
                    P_exp = P_isqrt.view(3, *([1] * (X.ndim - 2)), n, n)
                    cong = ensure_sym(P_exp @ X_exp @ P_exp)
                    logs = (
                        matrix_log.apply(cong.reshape(-1, n, n)).reshape_as(cong)
                        if (hpu_p and cong.ndim > 3)
                        else matrix_log.apply(cong)
                    )
                    Vq, Vk, Vv = logs[0], logs[1], logs[2]
                elif met == "BWM" and rq.theta in (0.5, 1.0):
                    P_sqrt, P_isqrt = matrix_sqrt_inv.apply(P_stack)
                    X_exp = X.unsqueeze(0)
                    Ps_e = P_sqrt.view(3, *([1] * (X.ndim - 2)), n, n)
                    Pi_e = P_isqrt.view(3, *([1] * (X.ndim - 2)), n, n)
                    P_e = P_stack.view(3, *([1] * (X.ndim - 2)), n, n)
                    inter = ensure_sym(Ps_e @ X_exp @ Ps_e)
                    inter_rt = (
                        matrix_sqrt.apply(inter.reshape(-1, n, n)).reshape_as(inter)
                        if (hpu_p and inter.ndim > 3)
                        else matrix_sqrt.apply(inter)
                    )
                    spx = Ps_e @ inter_rt @ Pi_e
                    V_all = spx + spx.mT - 2.0 * P_e
                    Vq, Vk, Vv = V_all[0], V_all[1], V_all[2]
                else:
                    return orig_sym_fwd(self, X)

                if met == "LCM":
                    vq_in = sym_to_upper(Vq, preserve_norm=False, upper=False)
                    vk_in = sym_to_upper(Vk, preserve_norm=False, upper=False)
                    vv_in = sym_to_upper(Vv, preserve_norm=False, upper=False)
                    zq, zk, zv = rq.linear(vq_in), rk.linear(vk_in), rv.linear(vv_in)
                    Q_tan = vec_to_sym(zq, preserve_norm=False, upper=False)
                    K_tan = vec_to_sym(zk, preserve_norm=False, upper=False)
                    V_tan = vec_to_sym(zv, preserve_norm=False, upper=False)
                    d_sq = (Q_tan.unsqueeze(-3) - K_tan.unsqueeze(-4)).square().sum(dim=(-2, -1))
                else:
                    vq_in = sym_to_upper(ensure_sym(Vq), preserve_norm=True, upper=True)
                    vk_in = sym_to_upper(ensure_sym(Vk), preserve_norm=True, upper=True)
                    vv_in = sym_to_upper(ensure_sym(Vv), preserve_norm=True, upper=True)
                    zq, zk, zv = rq.linear(vq_in), rk.linear(vk_in), rv.linear(vv_in)
                    # Isometric vech_iso norm: ||vec_to_sym(zq) - vec_to_sym(zk)||_F == ||zq - zk||_2!
                    d_sq = (zq.unsqueeze(-2) - zk.unsqueeze(-3)).square().sum(dim=-1)
                    V_tan = vec_to_sym(zv, preserve_norm=True, upper=True)

                D = _safe_sqrt_pos(d_sq) / _math.sqrt(self.out_features)
                logits = -torch.exp(self.alpha) * D - self.beta
                A = torch.nn.functional.softmax(logits, dim=-1)
                out_tan = ensure_sym(torch.einsum("...ij,...jkl->...ikl", A, V_tan))
                return (
                    matrix_exp.apply(out_tan.reshape(-1, self.out_features, self.out_features)).reshape_as(out_tan)
                    if (hpu_p and out_tan.ndim > 3)
                    else matrix_exp.apply(out_tan)
                )

        _patch_attr(gyro_mod.GyroSPDAttention, "forward", _fast_gyro_fwd)
        _patch_attr(gyro_mod.SymSPDAttention, "forward", _fast_sym_fwd)
    except Exception:  # pragma: no cover
        pass


def enable(
    *,
    loewner: bool = True,
    fused_evd_backward: bool = True,
    fused_gevd_backward: bool = True,
    small_cholesky: bool = True,
    broadcast_gevd: bool = True,
    parallel_eigh: Optional[bool] = None,
    sym_ops: bool = True,
    attention_ops: bool = True,
    hpu_ops_integration: bool = True,
    verbose: bool = False,
) -> Callable[[], None]:
    """Enable ``spd_ops`` native CPU (C++), Apple MPS (Metal), CUDA (Triton), and Gaudi HPU hooks.

    Returns a zero-argument callable that restores ``spd_learn`` to its exact
    unpatched state (equivalent to calling :func:`disable`).
    """
    global _ENABLED, _HPU_OPS_UNDO

    if parallel_eigh is None:
        # Measured faster only on Apple Accelerate. With MKL on Linux the LAPACK
        # calls already use the cores and a second level of threads slows them
        # down (0.65x-0.94x on GitHub's 2-core runners), so it is opt-in there.
        parallel_eigh = sys.platform == "darwin"

    with _LOCK:
        if _ENABLED:
            disable()

        if hpu_ops_integration:
            _HPU_OPS_UNDO = maybe_enable_hpu_ops()
            if _HPU_OPS_UNDO is not None:
                _ACTIVE_HOOKS.append("hpu_ops")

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

        if small_cholesky or broadcast_gevd or parallel_eigh:
            _install_small_cholesky_hooks(
                sl_gevd, broadcast_gevd=broadcast_gevd, parallel_eigh=parallel_eigh
            )
            if small_cholesky:
                _ACTIVE_HOOKS.append("small_cholesky")
            if broadcast_gevd:
                _ACTIVE_HOOKS.append("broadcast_gevd")

        if parallel_eigh:
            _install_parallel_evd_hook(sl_autograd)
            _ACTIVE_HOOKS.append("parallel_eigh")

        if sym_ops:
            _patch_all_spd_learn_refs(_ORIG_ENSURE_SYM, ensure_sym, "ensure_sym")
            _patch_all_spd_learn_refs(_ORIG_SYM_TO_UPPER, sym_to_upper, "sym_to_upper")
            _patch_all_spd_learn_refs(_ORIG_VEC_TO_SYM, vec_to_sym, "vec_to_sym")
            _ACTIVE_HOOKS.append("sym_ops")

        _install_cholesky_hpu_hooks()

        if attention_ops:
            _install_attention_hooks()
            _ACTIVE_HOOKS.append("attention_ops")

        _ACTIVE_KWARGS.clear()
        _ACTIVE_KWARGS.update(
            loewner=loewner,
            fused_evd_backward=fused_evd_backward,
            fused_gevd_backward=fused_gevd_backward,
            small_cholesky=small_cholesky,
            broadcast_gevd=broadcast_gevd,
            parallel_eigh=parallel_eigh,
            sym_ops=sym_ops,
            attention_ops=attention_ops,
            hpu_ops_integration=hpu_ops_integration,
            verbose=verbose,
        )
        _ENABLED = True
        return disable


def disable() -> None:
    """Restore all patched ``spd_learn`` symbols to their original implementations."""
    global _ENABLED, _HPU_OPS_UNDO

    with _LOCK:
        for obj, attr, orig in reversed(_SAVED):
            setattr(obj, attr, orig)
        _SAVED.clear()
        if _HPU_OPS_UNDO is not None:
            try:
                _HPU_OPS_UNDO()
            finally:
                _HPU_OPS_UNDO = None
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
    """Report active hooks and available CPU / Apple MPS / CUDA / Gaudi HPU backends."""
    cpu_ok, cpu_err = cpu_ext_status()
    return {
        "enabled": _ENABLED,
        "hooks": list(_ACTIVE_HOOKS),
        "cpu_ext": cpu_ok,
        "cpu_ext_error": cpu_err,
        "mps_metal": MPS_SHADER_AVAILABLE,
        "triton": TRITON_AVAILABLE,
        "cuda": torch.cuda.is_available(),
        "hpu": HPU_AVAILABLE,
        "hpu_ops": HPU_OPS_INSTALLED,
    }
