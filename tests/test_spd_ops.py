# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive accuracy, gradcheck, hook-reversibility, and edge-case tests for spd_ops."""

from __future__ import annotations

import mpmath as mp
import pytest
import torch

import spd_ops
import spd_learn.functional as sl_func
import spd_learn.functional.gevd as sl_gevd
import spd_learn.functional.loewner as sl_loewner

from spd_ops.ops import (
    OP_EXP,
    OP_INV_SQRT,
    OP_LOG,
    OP_POWER,
    OP_SQRT,
    loewner_phi_hadamard,
    loewner_psi_hadamard,
    small_gevd_reduce,
    small_solve_lt,
)


def _rand_spd(*shape: int, dtype=torch.float64, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = shape[-1]
    A = torch.randn(*shape, generator=g, dtype=dtype)
    return A @ A.mT + 0.5 * torch.eye(n, dtype=dtype)


def _rand_sym(*shape: int, dtype=torch.float64, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(*shape, generator=g, dtype=dtype)
    return 0.5 * (A + A.mT)


def _mp_loewner(s_vals, f_mp, df_mp) -> torch.Tensor:
    mp.mp.dps = 80
    n = len(s_vals)
    out = torch.empty((n, n), dtype=torch.float64)
    ms = [mp.mpf(float(v)) for v in s_vals]
    for i in range(n):
        for j in range(n):
            if ms[i] == ms[j]:
                out[i, j] = float(df_mp(ms[i]))
            else:
                out[i, j] = float((f_mp(ms[i]) - f_mp(ms[j])) / (ms[i] - ms[j]))
    return out


# ---------------------------------------------------------------------------
# 1. C++ Loewner kernels vs 256-bit mpmath + edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,fn,f_mp,df_mp,tol",
    [
        ("exp", spd_ops.loewner_exp, mp.exp, mp.exp, 1e-14),
        ("log", spd_ops.loewner_log, mp.log, lambda x: 1 / x, 1e-14),
        ("sqrt", spd_ops.loewner_sqrt, mp.sqrt, lambda x: mp.mpf("0.5") / mp.sqrt(x), 1e-14),
        (
            "inv_sqrt",
            spd_ops.loewner_inv_sqrt,
            lambda x: x ** mp.mpf("-0.5"),
            lambda x: mp.mpf("-0.5") * x ** mp.mpf("-1.5"),
            1e-14,
        ),
        (
            "pow_0.37",
            lambda s: spd_ops.loewner_power(s, 0.37),
            lambda x: x ** mp.mpf("0.37"),
            lambda x: mp.mpf("0.37") * x ** mp.mpf("-0.63"),
            1e-13,
        ),
        (
            "pow_-0.75",
            lambda s: spd_ops.loewner_power(s, -0.75),
            lambda x: x ** mp.mpf("-0.75"),
            lambda x: mp.mpf("-0.75") * x ** mp.mpf("-1.75"),
            1e-13,
        ),
    ],
)
def test_cpp_loewner_matches_mpmath_and_is_bitwise_symmetric(name, fn, f_mp, df_mp, tol):
    s = torch.tensor(
        [1e-6, 1.0, 1.0 + 1e-14, 1.0 + 1e-10, 1.0 + 1e-6, 2.0, 2.0, 1e3],
        dtype=torch.float64,
    )
    if name == "exp":
        s = torch.tensor([-5.0, 0.0, 1e-14, 1e-10, 1.0, 1.0, 3.0], dtype=torch.float64)

    K = fn(s)
    assert torch.equal(K, K.mT), f"{name} Loewner matrix is not bitwise symmetric"
    K_ref = _mp_loewner(s.tolist(), f_mp, df_mp)
    rel_err = ((K - K_ref).abs() / K_ref.abs().clamp_min(1e-30)).max().item()
    assert rel_err < tol, f"{name} max rel error {rel_err} >= {tol}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpp_loewner_matches_pytorch_clamped_and_extreme(dtype):
    thresh = 1e-3
    s = torch.tensor(
        [[1e-5, 1e-4, thresh, thresh * 1.0001, 0.5, 0.5, 5.0]],
        dtype=dtype,
    )
    atol = 1e-6 if dtype == torch.float32 else 1e-14
    rtol = 1e-5 if dtype == torch.float32 else 1e-13

    for cpp_fn, pt_fn in [
        (spd_ops.loewner_exp, sl_loewner.loewner_exp),
        (lambda x: spd_ops.loewner_log(x, threshold=thresh), lambda x: sl_loewner.loewner_log(x, threshold=thresh)),
        (lambda x: spd_ops.loewner_sqrt(x, threshold=thresh), lambda x: sl_loewner.loewner_sqrt(x, threshold=thresh)),
        (lambda x: spd_ops.loewner_inv_sqrt(x, threshold=thresh), lambda x: sl_loewner.loewner_inv_sqrt(x, threshold=thresh)),
        (lambda x: spd_ops.loewner_power(x, 0.3, threshold=thresh), lambda x: sl_loewner.loewner_power(x, 0.3, threshold=thresh)),
        (lambda x: spd_ops.loewner_power(x, 0.0, threshold=thresh), lambda x: sl_loewner.loewner_power(x, 0.0, threshold=thresh)),
    ]:
        K_cpp = cpp_fn(s)
        K_pt = pt_fn(s)
        assert torch.equal(K_cpp, K_cpp.mT)
        torch.testing.assert_close(K_cpp, K_pt, rtol=rtol, atol=atol)


def test_cpp_loewner_overflow_nan_broadcast_and_empty():
    # Extreme ratio hi / lo overflows float64 -> fallback to (log hi - log lo)/(hi - lo)
    s_ext = torch.tensor([1e-300, 1e300], dtype=torch.float64)
    K_log = spd_ops.loewner_log(s_ext)
    assert torch.isfinite(K_log).all()
    torch.testing.assert_close(K_log, sl_loewner.loewner_log(s_ext), rtol=1e-13, atol=0.0)

    K_pow = spd_ops.loewner_power(s_ext, 0.5)
    assert torch.isfinite(K_pow).all()
    torch.testing.assert_close(K_pow, sl_loewner.loewner_power(s_ext, 0.5), rtol=1e-13, atol=0.0)

    # NaN propagation (including p == 0)
    s_nan = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float64)
    for K in [
        spd_ops.loewner_exp(s_nan),
        spd_ops.loewner_log(s_nan),
        spd_ops.loewner_sqrt(s_nan),
        spd_ops.loewner_inv_sqrt(s_nan),
        spd_ops.loewner_power(s_nan, 0.5),
        spd_ops.loewner_power(s_nan, 0.0),
    ]:
        assert torch.isnan(K[1, :]).all() and torch.isnan(K[:, 1]).all()
        assert torch.isfinite(K[0, 0]) and torch.isfinite(K[2, 2])

    # Batched exponent broadcast against 1-D spectrum
    s_1d = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float64)
    p_b = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float64)
    torch.testing.assert_close(
        spd_ops.loewner_power(s_1d, p_b),
        sl_loewner.loewner_power(s_1d, p_b),
        rtol=1e-13,
        atol=1e-14,
    )

    # Empty tensors and bfloat16 fallback
    empty = torch.empty((2, 0), dtype=torch.float64)
    assert spd_ops.loewner_log(empty).shape == (2, 0, 0)
    s_bf16 = torch.tensor([0.5, 1.0, 2.0], dtype=torch.bfloat16)
    torch.testing.assert_close(spd_ops.loewner_log(s_bf16), sl_loewner.loewner_log(s_bf16))


# ---------------------------------------------------------------------------
# 2. Fused Proposition 2 & 3 Hadamard kernels + small_gevd_reduce
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op,f_fn,exp_val,thresh",
    [
        (OP_EXP, torch.exp, None, None),
        (OP_LOG, lambda x: x.clamp(min=1e-3).log(), None, 1e-3),
        (OP_SQRT, lambda x: x.clamp(min=1e-3).sqrt(), None, 1e-3),
        (OP_INV_SQRT, lambda x: x.clamp(min=1e-3).rsqrt(), None, 1e-3),
        (OP_POWER, lambda x: x.clamp(min=1e-3).pow(0.35), 0.35, 1e-3),
    ],
)
@pytest.mark.parametrize("need_Q,need_P", [(True, True), (True, False), (False, True)])
def test_fused_phi_and_psi_hadamard_parity(op, f_fn, exp_val, thresh, need_Q, need_P):
    lam = torch.tensor(
        [[1e-4, 1e-3, 1.0, 1.0 + 1e-11, 4.0], [0.2, 0.5, 0.5, 2.0, 8.0]],
        dtype=torch.float64,
    )
    if op == OP_EXP:
        lam = torch.tensor(
            [[-2.0, 0.0, 1e-11, 1.0, 2.0], [-1.0, 0.5, 0.5, 1.5, 3.0]],
            dtype=torch.float64,
        )
    f_lam = f_fn(lam)
    J_sym = _rand_sym(2, 5, 5, seed=11)
    J_gen = torch.randn(2, 5, 5, dtype=torch.float64)

    K_ref = spd_ops.loewner_matrix(lam, op, exponent=exp_val, threshold=thresh)

    # Proposition 2 (phi)
    KJ, ZJ = loewner_phi_hadamard(
        lam, f_lam, J_sym, op, exponent=exp_val, threshold=thresh, need_Q=need_Q, need_P=need_P
    )
    if need_Q:
        assert KJ is not None and torch.equal(KJ, KJ.mT)
        torch.testing.assert_close(KJ, K_ref * J_sym, rtol=1e-13, atol=1e-14)
    else:
        assert KJ is None

    if need_P:
        assert ZJ is not None and torch.equal(ZJ, ZJ.mT)
        Z_ref = 0.5 * (
            (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
            - (lam.unsqueeze(-1) + lam.unsqueeze(-2)) * K_ref
        )
        torch.testing.assert_close(ZJ, Z_ref * J_sym, rtol=1e-12, atol=1e-13)
    else:
        assert ZJ is None

    # Proposition 3 (psi)
    H, W = loewner_psi_hadamard(
        lam, f_lam, J_gen, op, exponent=exp_val, threshold=thresh, need_Q=need_Q, need_P=need_P
    )
    H_ref = K_ref * (0.5 * (J_gen + J_gen.mT))
    if need_Q:
        assert H is not None and torch.equal(H, H.mT)
        torch.testing.assert_close(H, H_ref, rtol=1e-13, atol=1e-14)
    else:
        assert H is None

    if need_P:
        assert W is not None and torch.equal(W, W.mT)
        W_ref = 0.25 * (J_gen - J_gen.mT) * (
            f_lam.unsqueeze(-2) - f_lam.unsqueeze(-1)
        ) - 0.5 * H_ref * (lam.unsqueeze(-1) + lam.unsqueeze(-2))
        torch.testing.assert_close(W, W_ref, rtol=1e-12, atol=1e-13)
    else:
        assert W is None


@pytest.mark.parametrize("shape", [(1, 1), (4, 4), (16, 16), (3, 8, 8), (4, 32, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_gevd_reduce_and_solve_lt_parity(shape, dtype):
    P = _rand_spd(*shape, dtype=dtype, seed=7)
    Q = _rand_sym(*shape, dtype=dtype, seed=8)
    L, C = small_gevd_reduce(P, Q)
    L_ref = torch.linalg.cholesky(P)
    X_ref = torch.linalg.solve_triangular(L_ref, Q, upper=False)
    C_ref = torch.linalg.solve_triangular(L_ref.mT, X_ref, upper=True, left=False)
    C_ref = 0.5 * (C_ref + C_ref.mT)

    tol = 1e-4 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(L, L_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(C, C_ref, rtol=tol, atol=tol)

    _, U = torch.linalg.eigh(C)
    B = small_solve_lt(L, U)
    B_ref = torch.linalg.solve_triangular(L_ref.mT, U, upper=True)
    torch.testing.assert_close(B, B_ref, rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# 3. Hook enable / disable / context manager reversibility
# ---------------------------------------------------------------------------


def test_enable_disable_reversibility_and_status():
    orig_log = sl_loewner.loewner_log
    orig_gevd = sl_gevd._gevd
    orig_phi_bwd = sl_gevd._GEVDPhi.backward

    assert not spd_ops.is_enabled()
    st0 = spd_ops.status()
    assert st0["enabled"] is False
    assert st0["cpu_ext"] is True

    undo = spd_ops.enable()
    assert spd_ops.is_enabled()
    assert sl_loewner.loewner_log is spd_ops.loewner_log
    assert sl_gevd._gevd is not orig_gevd
    assert sl_gevd._GEVDPhi.backward is not orig_phi_bwd

    # Idempotent re-enable
    spd_ops.enable(small_cholesky=False)
    assert "small_cholesky" not in spd_ops.status()["hooks"]

    # Nested context manager restores previous config
    with spd_ops.enabled(small_cholesky=True):
        assert "small_cholesky" in spd_ops.status()["hooks"]
    assert "small_cholesky" not in spd_ops.status()["hooks"]

    undo()
    assert not spd_ops.is_enabled()
    assert sl_loewner.loewner_log is orig_log
    assert sl_gevd._gevd is orig_gevd
    assert sl_gevd._GEVDPhi.backward is orig_phi_bwd


# ---------------------------------------------------------------------------
# 4. Full autograd gradcheck across spd_learn ops with spd_ops.enable()
# ---------------------------------------------------------------------------


def test_gradcheck_all_spd_learn_ops_with_spd_ops_enabled():
    P = _rand_spd(2, 4, 4, seed=20).requires_grad_(True)
    Q = _rand_spd(2, 4, 4, seed=21).requires_grad_(True)
    V = _rand_sym(2, 4, 4, seed=22).requires_grad_(True)
    t = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)

    def sym(x):
        return 0.5 * (x + x.mT)

    with spd_ops.enabled():
        # EVD spectral functions (via patched loewner_hadamard + loewner_generic_hadamard)
        assert torch.autograd.gradcheck(lambda x: sl_func.matrix_log.apply(sym(x)), (P,))
        assert torch.autograd.gradcheck(lambda x: sl_func.matrix_exp.apply(sym(x)), (V,))
        assert torch.autograd.gradcheck(lambda x: sl_func.matrix_sqrt.apply(sym(x)), (P,))
        assert torch.autograd.gradcheck(lambda x: sl_func.matrix_inv_sqrt.apply(sym(x)), (P,))
        assert torch.autograd.gradcheck(
            lambda x: sl_func.matrix_sqrt_inv.apply(sym(x))[0]
            + sl_func.matrix_sqrt_inv.apply(sym(x))[1],
            (P,),
        )
        assert torch.autograd.gradcheck(lambda x: sl_func.matrix_power.apply(sym(x), 0.4), (P,))
        assert torch.autograd.gradcheck(lambda x: sl_func.clamp_eigvals.apply(sym(x), 0.2), (P,))
        assert torch.autograd.gradcheck(lambda x: sl_func.matrix_softplus.apply(sym(x)), (V,))

        # Sym & triangular vectorization kernels (autograd-safe forward & backward)
        X_raw = torch.randn(2, 4, 4, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(sl_func.ensure_sym, (X_raw,))
        for upper in (True, False):
            for pn in (True, False):
                assert torch.autograd.gradcheck(
                    lambda x, pn=pn, upper=upper: sl_func.sym_to_upper(
                        x, preserve_norm=pn, upper=upper
                    ),
                    (X_raw,),
                )
                v_in = torch.randn(2, 10, dtype=torch.float64, requires_grad=True)
                assert torch.autograd.gradcheck(
                    lambda v, pn=pn, upper=upper: sl_func.vec_to_sym(
                        v, preserve_norm=pn, upper=upper
                    ),
                    (v_in,),
                )

        # AIRM GEVD functions (via fused phi/psi Hadamard + small_gevd_reduce)
        assert torch.autograd.gradcheck(sl_func.airm_distance, (P, Q))
        assert torch.autograd.gradcheck(sl_func.log_map_airm, (P, Q))
        assert torch.autograd.gradcheck(sl_func.exp_map_airm, (P, V))
        assert torch.autograd.gradcheck(sl_func.airm_geometric_mean, (P, Q))
        assert torch.autograd.gradcheck(lambda p, q, tt: sl_func.airm_geodesic(p, q, tt), (P, Q, t))
        assert torch.autograd.gradcheck(sl_func.parallel_transport_airm, (V, P, Q))

        # Preconditioned path
        assert torch.autograd.gradcheck(lambda p, q: sl_func.log_map_airm(p, q, precond=True), (P, Q))
        assert torch.autograd.gradcheck(
            lambda v, p, q: sl_func.parallel_transport_airm(v, p, q, precond=True),
            (V, P, Q),
        )

        # Degenerate spectra (P = I, Q = 2I)
        I4 = torch.eye(4, dtype=torch.float64).requires_grad_(True)
        two_I4 = (2.0 * torch.eye(4, dtype=torch.float64)).requires_grad_(True)
        V4 = _rand_sym(4, 4, seed=23).requires_grad_(True)
        assert torch.autograd.gradcheck(sl_func.log_map_airm, (I4, two_I4))
        assert torch.autograd.gradcheck(sl_func.airm_geometric_mean, (I4, two_I4))
        assert torch.autograd.gradcheck(sl_func.parallel_transport_airm, (V4, I4, two_I4))

        # Broadcasting P (4,4) with batched Q (3,4,4)
        P_s = _rand_spd(4, 4, seed=24).requires_grad_(True)
        Q_b = _rand_spd(3, 4, 4, seed=25).requires_grad_(True)
        assert torch.autograd.gradcheck(sl_func.log_map_airm, (P_s, Q_b))
        assert torch.autograd.gradcheck(sl_func.airm_geodesic, (P_s, Q_b, 0.25))


def test_torch_compile_eager_with_spd_ops_enabled():
    P = _rand_spd(2, 4, 4, dtype=torch.float32, seed=30).requires_grad_(True)
    Q = _rand_spd(2, 4, 4, dtype=torch.float32, seed=31).requires_grad_(True)
    V = _rand_sym(2, 4, 4, dtype=torch.float32, seed=32).requires_grad_(True)

    @torch.compile(backend="eager")
    def fn(p, q, v):
        return (
            sl_func.log_map_airm(p, q).sum()
            + sl_func.exp_map_airm(p, v).sum()
            + sl_func.parallel_transport_airm(v, p, q).sum()
        )

    with spd_ops.enabled():
        out = fn(P, Q, V)
        out.backward()
        assert P.grad is not None and torch.isfinite(P.grad).all()
        assert Q.grad is not None and torch.isfinite(Q.grad).all()
        assert V.grad is not None and torch.isfinite(V.grad).all()


# ---------------------------------------------------------------------------
# 5. Issue #1 optimizations: broadcast GEVD, pairwise attention, clamped_log_eig,
#    torch.compile custom_op, and multi-worker lock safety
# ---------------------------------------------------------------------------


def test_broadcast_shared_P_and_5d_attention_gevd_parity_and_gradcheck():
    P_shared = _rand_spd(1, 5, 5, seed=50).requires_grad_(True)
    Q_batch = _rand_spd(8, 5, 5, seed=51).requires_grad_(True)

    # Exact parity vs unpatched spd_learn across precond=False and precond=True
    for precond in (False, True):
        spd_ops.disable()
        p0 = P_shared.detach().clone().requires_grad_(True)
        q0 = Q_batch.detach().clone().requires_grad_(True)
        y_ref = sl_func.log_map_airm(p0, q0, precond=precond)
        d_ref = sl_func.airm_distance(p0, q0, precond=precond)
        (y_ref.sum() + d_ref.sum()).backward()

        with spd_ops.enabled():
            p1 = P_shared.detach().clone().requires_grad_(True)
            q1 = Q_batch.detach().clone().requires_grad_(True)
            y_opt = sl_func.log_map_airm(p1, q1, precond=precond)
            d_opt = sl_func.airm_distance(p1, q1, precond=precond)
            (y_opt.sum() + d_opt.sum()).backward()

        torch.testing.assert_close(y_opt, y_ref, rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(d_opt, d_ref, rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(p1.grad, p0.grad, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(q1.grad, q0.grad, rtol=1e-11, atol=1e-12)

    # Gradcheck on ratio >= 4 shared-P (1,4,4) vs (5,4,4) and 5D pairwise (2,4,1,3,3) vs (2,1,5,3,3)
    P_1 = _rand_spd(1, 4, 4, seed=52).requires_grad_(True)
    Q_5 = _rand_spd(5, 4, 4, seed=53).requires_grad_(True)
    P_tok = _rand_spd(2, 4, 1, 3, 3, seed=54).requires_grad_(True)
    Q_tok = _rand_spd(2, 1, 5, 3, 3, seed=55).requires_grad_(True)
    with spd_ops.enabled():
        assert torch.autograd.gradcheck(sl_func.log_map_airm, (P_1, Q_5))
        assert torch.autograd.gradcheck(
            lambda p, q: sl_func.log_map_airm(p, q, precond=True), (P_1, Q_5)
        )
        assert torch.autograd.gradcheck(sl_func.airm_distance, (P_tok, Q_tok))


def test_pairwise_attention_distances_and_clamped_log_eig():
    P = _rand_spd(2, 5, 4, 4, seed=60).requires_grad_(True)
    Q = _rand_spd(2, 6, 4, 4, seed=61).requires_grad_(True)

    d_airm_sq = spd_ops.pairwise_airm_distance(P, Q, squared=True)
    d_ref_sq = sl_func.airm_distance(P.unsqueeze(-3), Q.unsqueeze(-4)).square()
    torch.testing.assert_close(d_airm_sq, d_ref_sq, rtol=1e-11, atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda a, b: spd_ops.pairwise_airm_distance(a, b, squared=True), (P[:, :3], Q[:, :4])
    )

    # Bures-Wasserstein pairwise check: d_BW^2(P, P) == 0 on diagonal & symmetric
    d_bw = spd_ops.pairwise_bures_distance(P, P, squared=True)
    diag_bw = torch.diagonal(d_bw, dim1=-2, dim2=-1)
    torch.testing.assert_close(diag_bw, torch.zeros_like(diag_bw), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(d_bw, d_bw.mT, rtol=1e-11, atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda a, b: spd_ops.pairwise_bures_distance(a, b, squared=False), (P[:, :3], Q[:, :3])
    )

    # Fused single-EVD clamped_log_eig matches clamp_eigvals -> matrix_log -> sym_to_upper
    X = _rand_spd(3, 5, 5, seed=62)
    thresh = 0.25
    with spd_ops.enabled():
        x1 = X.clone().requires_grad_(True)
        x2 = X.clone().requires_grad_(True)
        y_fused = spd_ops.clamped_log_eig(x1, threshold=thresh, vectorize=True)
        y_chain = sl_func.sym_to_upper(
            sl_func.matrix_log.apply(sl_func.clamp_eigvals.apply(x2, thresh))
        )
        torch.testing.assert_close(y_fused, y_chain, rtol=1e-12, atol=1e-13)
        (y_fused.square().sum()).backward()
        (y_chain.square().sum()).backward()
        torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-11, atol=1e-12)
        assert torch.autograd.gradcheck(
            lambda m: spd_ops.clamped_log_eig(0.5 * (m + m.mT), threshold=0.2, vectorize=True),
            (X[:2, :4, :4].clone().requires_grad_(True),),
        )


def test_torch_compile_custom_ops_parity():
    X = _rand_spd(4, 6, 6, dtype=torch.float32, seed=70)
    P = _rand_spd(1, 6, 6, dtype=torch.float32, seed=71)

    def step_fn(p, x):
        z = sl_func.log_map_airm(p, x)
        v = sl_func.sym_to_upper(z)
        s = sl_func.vec_to_sym(v)
        return sl_func.matrix_exp.apply(s).sum()

    compiled_fn = torch.compile(step_fn, backend="eager")
    with spd_ops.enabled():
        p_e = P.clone().requires_grad_(True)
        x_e = X.clone().requires_grad_(True)
        out_e = step_fn(p_e, x_e)
        out_e.backward()

        p_c = P.clone().requires_grad_(True)
        x_c = X.clone().requires_grad_(True)
        out_c = compiled_fn(p_c, x_c)
        out_c.backward()

    torch.testing.assert_close(out_c, out_e, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p_c.grad, p_e.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_c.grad, x_e.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_metal_kernels_parity_and_gradients():
    assert spd_ops.status()["mps_metal"] is True
    P_cpu = _rand_spd(4, 12, 12, dtype=torch.float32, seed=40)
    Q_cpu = _rand_spd(4, 12, 12, dtype=torch.float32, seed=41)
    V_cpu = _rand_sym(4, 12, 12, dtype=torch.float32, seed=42)
    X_cpu = torch.randn(4, 12, 12, dtype=torch.float32)

    with spd_ops.enabled():
        # Verify ensure_sym, sym_to_upper, vec_to_sym forward + backward on Metal
        for upper in (True, False):
            for pn in (True, False):
                xm = X_cpu.to("mps").requires_grad_(True)
                xc = X_cpu.clone().requires_grad_(True)
                vm = sl_func.sym_to_upper(sl_func.ensure_sym(xm), preserve_norm=pn, upper=upper)
                vc = sl_func.sym_to_upper(sl_func.ensure_sym(xc), preserve_norm=pn, upper=upper)
                sm = sl_func.vec_to_sym(vm, preserve_norm=pn, upper=upper)
                sc = sl_func.vec_to_sym(vc, preserve_norm=pn, upper=upper)
                torch.testing.assert_close(vm.cpu(), vc, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(sm.cpu(), sc, rtol=1e-5, atol=1e-5)
                (sm * sm).sum().backward()
                (sc * sc).sum().backward()
                torch.testing.assert_close(xm.grad.cpu(), xc.grad, rtol=1e-4, atol=1e-4)

        # Verify EVD + ReEig + AIRM GEVD forward + backward on Metal
        P_m = P_cpu.to("mps").requires_grad_(True)
        Q_m = Q_cpu.to("mps").requires_grad_(True)
        V_m = V_cpu.to("mps").requires_grad_(True)
        P_c = P_cpu.clone().requires_grad_(True)
        Q_c = Q_cpu.clone().requires_grad_(True)
        V_c = V_cpu.clone().requires_grad_(True)

        def combined(p, q, v):
            return (
                sl_func.matrix_log.apply(sl_func.clamp_eigvals.apply(p, 1e-3))
                + sl_func.log_map_airm(p, q)
                + sl_func.exp_map_airm(p, v)
                + sl_func.airm_geodesic(p, q, 0.35)
                + sl_func.parallel_transport_airm(v, p, q)
            )

        y_m = combined(P_m, Q_m, V_m)
        y_c = combined(P_c, Q_c, V_c)
        y_m.sum().backward()
        y_c.sum().backward()

        torch.testing.assert_close(y_m.cpu(), y_c, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(P_m.grad.cpu(), P_c.grad, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(Q_m.grad.cpu(), Q_c.grad, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(V_m.grad.cpu(), V_c.grad, rtol=2e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# 6. Intel Gaudi HPU native backend (stand-in CPU verification + autocast guard)
# ---------------------------------------------------------------------------


def _hpu_standin_ctx():
    import contextlib
    import spd_ops.hpu_kernels as hk

    @contextlib.contextmanager
    def _ctx():
        prev = hk._HPU_STANDIN_CPU
        hk._HPU_STANDIN_CPU = True
        try:
            yield
        finally:
            hk._HPU_STANDIN_CPU = prev

    return _ctx()


def test_hpu_standin_sym_to_upper_and_vec_to_sym_parity_and_gradcheck():
    st = spd_ops.status()
    assert "hpu" in st and "hpu_ops" in st

    for shape in ((6, 6), (4, 7, 7), (2, 3, 5, 5), (2, 2, 3, 4, 4), (0, 5, 5), (3, 0, 0)):
        X = torch.randn(*shape, dtype=torch.float64)
        X_sym = 0.5 * (X + X.mT)
        for upper in (True, False):
            for pn in (True, False):
                spd_ops.disable()
                v_ref = sl_func.sym_to_upper(X_sym, preserve_norm=pn, upper=upper)
                s_ref = sl_func.vec_to_sym(v_ref, preserve_norm=pn, upper=upper)

                with _hpu_standin_ctx(), spd_ops.enabled():
                    v_hpu = sl_func.sym_to_upper(X_sym, preserve_norm=pn, upper=upper)
                    s_hpu = sl_func.vec_to_sym(v_hpu, preserve_norm=pn, upper=upper)

                assert v_hpu.shape == v_ref.shape
                assert s_hpu.shape == s_ref.shape
                if v_ref.numel() > 0:
                    torch.testing.assert_close(v_hpu, v_ref, rtol=1e-13, atol=1e-14)
                    torch.testing.assert_close(s_hpu, s_ref, rtol=1e-13, atol=1e-14)

    X_gc = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    v_gc = torch.randn(2, 3, 10, dtype=torch.float64, requires_grad=True)
    with _hpu_standin_ctx(), spd_ops.enabled():
        for upper in (True, False):
            for pn in (True, False):
                assert torch.autograd.gradcheck(
                    lambda m, _pn=pn, _u=upper: sl_func.sym_to_upper(
                        sl_func.ensure_sym(m), preserve_norm=_pn, upper=_u
                    ),
                    (X_gc,),
                )
                assert torch.autograd.gradcheck(
                    lambda v, _pn=pn, _u=upper: sl_func.vec_to_sym(
                        v, preserve_norm=_pn, upper=_u
                    ),
                    (v_gc,),
                )


def test_hpu_standin_loewner_and_hadamard_pullbacks_parity():
    from spd_ops.ops import (
        OP_EXP,
        OP_INV_SQRT,
        OP_LOG,
        OP_POWER,
        OP_SQRT,
        loewner_generic_hadamard,
        loewner_hadamard,
        loewner_phi_hadamard,
        loewner_psi_hadamard,
    )

    s = torch.tensor(
        [[1e-4, 0.2, 0.2, 1.5, 50.0], [1e-6, 1.0, 1.0 + 1e-12, 3.0, 1e4]],
        dtype=torch.float64,
    )
    G = torch.randn(2, 5, 5, dtype=torch.float64)
    G_sym = 0.5 * (G + G.mT)

    spd_ops.disable()
    ref_exp = sl_func.loewner_exp(s)
    ref_log = sl_func.loewner_log(s, threshold=1e-3)
    ref_sqrt = sl_func.loewner_sqrt(s, threshold=1e-3)
    ref_isqrt = sl_func.loewner_inv_sqrt(s, threshold=1e-3)
    ref_pow_sc = sl_func.loewner_power(s, 0.35, threshold=1e-3)
    ref_pow_zero = sl_func.loewner_power(s, 0.0, threshold=1e-3)
    p_3d = torch.tensor([[[0.25], [0.5], [-0.3]], [[0.0], [1.2], [0.75]]], dtype=torch.float64)
    s_3d = s.unsqueeze(1).expand(2, 3, 5).contiguous()
    ref_pow_3d = sl_func.loewner_power(s_3d, p_3d, threshold=1e-3)
    sm = s.clamp(min=1e-2)
    sd = (s > 1e-2).to(s.dtype)
    ref_gen = sl_func.loewner_generic(s, sm, sd)

    with _hpu_standin_ctx():
        k_exp = spd_ops.loewner_exp(s)
        k_log = spd_ops.loewner_log(s, threshold=1e-3)
        k_sqrt = spd_ops.loewner_sqrt(s, threshold=1e-3)
        k_isqrt = spd_ops.loewner_inv_sqrt(s, threshold=1e-3)
        k_pow_sc = spd_ops.loewner_power(s, 0.35, threshold=1e-3)
        k_pow_zero = spd_ops.loewner_power(s, 0.0, threshold=1e-3)
        k_pow_3d = spd_ops.loewner_power(s_3d, p_3d, threshold=1e-3)
        k_gen = spd_ops.loewner_generic(s, sm, sd)

        for k, r in (
            (k_exp, ref_exp),
            (k_log, ref_log),
            (k_sqrt, ref_sqrt),
            (k_isqrt, ref_isqrt),
            (k_pow_sc, ref_pow_sc),
            (k_pow_zero, ref_pow_zero),
            (k_pow_3d, ref_pow_3d),
            (k_gen, ref_gen),
        ):
            torch.testing.assert_close(k, r, rtol=1e-12, atol=1e-13)
            assert torch.equal(k, k.mT)

        # Hadamard, generic Hadamard, Prop 2 phi, Prop 3 psi, and NaN propagation
        torch.testing.assert_close(
            loewner_hadamard(s, G_sym, OP_LOG, threshold=1e-3),
            ref_log * G_sym,
            rtol=1e-12,
            atol=1e-13,
        )
        torch.testing.assert_close(
            loewner_generic_hadamard(s, sm, sd, G_sym),
            ref_gen * G_sym,
            rtol=1e-12,
            atol=1e-13,
        )
        s_exp = s.clamp(max=50.0)
        ref_exp_bdd = sl_func.loewner_exp(s_exp)
        for op, s_in, f_lam, k_ref in (
            (OP_EXP, s_exp, s_exp.exp(), ref_exp_bdd),
            (OP_LOG, s, s.clamp(min=1e-3).log(), ref_log),
            (OP_SQRT, s, s.clamp(min=1e-3).sqrt(), ref_sqrt),
            (OP_INV_SQRT, s, s.clamp(min=1e-3).rsqrt(), ref_isqrt),
            (OP_POWER, s, s.clamp(min=1e-3).pow(0.35), ref_pow_sc),
        ):
            thresh = None if op == OP_EXP else 1e-3
            exp_arg = 0.35 if op == OP_POWER else None
            kj, zj = loewner_phi_hadamard(s_in, f_lam, G_sym, op, exp_arg, thresh)
            h, w = loewner_psi_hadamard(s_in, f_lam, G, op, exp_arg, thresh)
            torch.testing.assert_close(kj, k_ref * G_sym, rtol=1e-12, atol=1e-13)
            z_ref = (
                (f_lam.unsqueeze(-1) * f_lam.unsqueeze(-2)) * k_ref
                if op == OP_SQRT
                else 0.5
                * (
                    (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
                    - (s_in.unsqueeze(-1) + s_in.unsqueeze(-2)) * k_ref
                )
            )
            if op == OP_SQRT:
                lo_ij = torch.minimum(s_in.unsqueeze(-1), s_in.unsqueeze(-2))
                z_gen = 0.5 * (
                    (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
                    - (s_in.unsqueeze(-1) + s_in.unsqueeze(-2)) * k_ref
                )
                z_ref = torch.where(lo_ij > 1e-3, z_ref, z_gen)
            torch.testing.assert_close(zj, z_ref * G_sym, rtol=1e-12, atol=1e-13)
            h_ref = k_ref * (0.5 * (G + G.mT))
            w_ref = 0.25 * (G - G.mT) * (
                f_lam.unsqueeze(-2) - f_lam.unsqueeze(-1)
            ) - 0.5 * h_ref * (s_in.unsqueeze(-1) + s_in.unsqueeze(-2))
            torch.testing.assert_close(h, h_ref, rtol=1e-12, atol=1e-13)
            torch.testing.assert_close(w, w_ref, rtol=1e-12, atol=1e-13)

        s_nan = torch.tensor([1.0, float("nan"), 2.0], dtype=torch.float64)
        k_nan = spd_ops.loewner_power(s_nan, 0.0)
        assert torch.isnan(k_nan[1]).all() and torch.isnan(k_nan[:, 1]).all()
        assert k_nan[0, 2].item() == 0.0


def test_hpu_standin_4d5d_gevd_attention_compile_and_bf16_autocast_guard():
    # 1. 4-D & 5-D token GEVD + Shared-P + Pairwise Attention + clamped_log_eig + gradcheck
    P_4d = _rand_spd(2, 2, 4, 4, seed=80)
    Q_4d = _rand_spd(2, 2, 4, 4, seed=81)
    V_4d = _rand_sym(2, 2, 4, 4, seed=82)
    P_sh = _rand_spd(2, 2, 3, 1, 3, 3, seed=83)
    Q_sh = _rand_spd(2, 2, 1, 4, 3, 3, seed=84)

    spd_ops.disable()
    p0, q0, v0 = (
        P_4d.clone().requires_grad_(True),
        Q_4d.clone().requires_grad_(True),
        V_4d.clone().requires_grad_(True),
    )
    y_ref = (
        sl_func.log_map_airm(p0, q0)
        + sl_func.parallel_transport_airm(v0, p0, q0)
        + sl_func.airm_geodesic(p0, q0, 0.4)
    )
    d_ref = sl_func.airm_distance(P_sh, Q_sh)
    y_ref.sum().backward()

    with _hpu_standin_ctx(), spd_ops.enabled():
        p1, q1, v1 = (
            P_4d.clone().requires_grad_(True),
            Q_4d.clone().requires_grad_(True),
            V_4d.clone().requires_grad_(True),
        )
        y_hpu = (
            sl_func.log_map_airm(p1, q1)
            + sl_func.parallel_transport_airm(v1, p1, q1)
            + sl_func.airm_geodesic(p1, q1, 0.4)
        )
        d_hpu = sl_func.airm_distance(P_sh, Q_sh)
        y_hpu.sum().backward()

        torch.testing.assert_close(y_hpu, y_ref, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(d_hpu, d_ref, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(p1.grad, p0.grad, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(q1.grad, q0.grad, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(v1.grad, v0.grad, rtol=1e-10, atol=1e-11)

        # 4-D token pairwise attention & clamped_log_eig gradchecks on HPU path
        P_tok = _rand_spd(2, 2, 3, 3, 3, seed=85).requires_grad_(True)
        Q_tok = _rand_spd(2, 2, 3, 3, 3, seed=86).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda a, b: spd_ops.pairwise_airm_distance(a, b, squared=True),
            (P_tok, Q_tok),
        )
        assert torch.autograd.gradcheck(
            lambda a, b: spd_ops.pairwise_bures_distance(a, b, squared=False),
            (P_tok, Q_tok),
        )
        assert torch.autograd.gradcheck(
            lambda m: spd_ops.clamped_log_eig(0.5 * (m + m.mT), threshold=0.2, vectorize=True),
            (P_4d[:1, :2, :3, :3].clone().requires_grad_(True),),
        )

        # 2. torch.compile custom_op parity on HPU stand-in path
        P_f32 = _rand_spd(1, 5, 5, dtype=torch.float32, seed=87)
        Q_f32 = _rand_spd(4, 5, 5, dtype=torch.float32, seed=88)

        def _step(p, q):
            return sl_func.vec_to_sym(sl_func.sym_to_upper(sl_func.log_map_airm(p, q))).sum()

        c_step = torch.compile(_step, backend="eager")
        pe, qe = P_f32.clone().requires_grad_(True), Q_f32.clone().requires_grad_(True)
        pc, qc = P_f32.clone().requires_grad_(True), Q_f32.clone().requires_grad_(True)
        oe = _step(pe, qe)
        oe.backward()
        oc = c_step(pc, qc)
        oc.backward()
        torch.testing.assert_close(oc, oe, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(pc.grad, pe.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(qc.grad, qe.grad, rtol=1e-4, atol=1e-4)

        # 3. bfloat16 autocast precision guard on close eigenvalues (1.0 vs 1.0 + 1e-4)
        s_close_f64 = torch.tensor([[1.0, 1.0 + 1e-4, 2.5]], dtype=torch.float64)
        s_close_f32 = s_close_f64.to(torch.float32)
        k_gt = sl_func.loewner_log(s_close_f64).to(torch.float32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            k_ac = spd_ops.loewner_log(s_close_f32)
            y_ac = spd_ops.pairwise_airm_distance(
                P_f32.unsqueeze(0), Q_f32.unsqueeze(0), squared=True
            )
        assert k_ac.dtype == torch.float32
        assert y_ac.dtype == torch.float32
        torch.testing.assert_close(k_ac, k_gt, rtol=2e-5, atol=2e-5)

        # 4. Zero Dynamo graph breaks in Shared-P log_map_airm & pairwise_airm_distance
        exp_gevd = torch._dynamo.explain(sl_func.log_map_airm)(P_f32, Q_f32)
        assert exp_gevd.graph_break_count == 0


def test_hpu_cholesky_log_exp_and_pairwise_lem_lcm_parity_and_gradcheck():
    P = _rand_spd(2, 3, 4, 4, seed=90)
    Q = _rand_spd(2, 4, 4, 4, seed=91)

    spd_ops.disable()
    d_lem_ref = sl_func.log_euclidean_distance(P.unsqueeze(-3), Q.unsqueeze(-4))
    d_lcm_ref = sl_func.log_cholesky_distance(P.unsqueeze(-3), Q.unsqueeze(-4))

    with _hpu_standin_ctx(), spd_ops.enabled():
        d_lem = spd_ops.pairwise_lem_distance(P, Q)
        d_lcm = spd_ops.pairwise_lcm_distance(P, Q)
        torch.testing.assert_close(d_lem, d_lem_ref, rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(d_lcm, d_lcm_ref, rtol=1e-12, atol=1e-13)

        # Coincident zero-distance & finite zero-subgradient check
        d_self = spd_ops.pairwise_lem_distance(P, P)
        diag_self = torch.diagonal(d_self, dim1=-2, dim2=-1)
        torch.testing.assert_close(diag_self, torch.zeros_like(diag_self), atol=1e-13, rtol=0.0)

        assert torch.autograd.gradcheck(
            lambda a, b: spd_ops.pairwise_lem_distance(a, b),
            (P[:, :2, :3, :3].clone().requires_grad_(True), Q[:, :3, :3, :3].clone().requires_grad_(True)),
        )
        assert torch.autograd.gradcheck(
            lambda a, b: spd_ops.pairwise_lcm_distance(a, b),
            (P[:, :2, :3, :3].clone().requires_grad_(True), Q[:, :3, :3, :3].clone().requires_grad_(True)),
        )

        # 5-D HPU cholesky_log + cholesky_exp roundtrip + gradcheck
        from spd_learn.functional import metrics as sl_met

        X_5d = _rand_spd(2, 2, 2, 3, 3, seed=92).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda m: sl_met.cholesky_exp.apply(sl_met.cholesky_log.apply(0.5 * (m + m.mT))),
            (X_5d,),
        )


def test_attention_hooks_gbwatt_gyroatt_symatt_parity_and_gradients():
    gbw_mod = pytest.importorskip("spd_learn.modules.gbw")
    gyro_mod = pytest.importorskip("spd_learn.models.gyroatt")
    import copy

    torch.manual_seed(2026)
    X = _rand_spd(4, 3, 6, 6, seed=95)

    models = [
        gbw_mod.GBWAttention(6, 6, power=1.5, n_iter=4, temperature=2.0).double(),
        gbw_mod.GBWAttention(6, 6, power=1.0, n_iter=4, temperature=2.0).double(),
        gbw_mod.GBWAttention(6, 6, power=1.5, n_iter=4, aggregation="root", temperature=2.0).double(),
        gyro_mod.GyroSPDAttention(dim=6, metric="LEM", dtype=torch.float64),
        gyro_mod.GyroSPDAttention(dim=6, metric="LCM", dtype=torch.float64),
        gyro_mod.SymSPDAttention(6, 5, metric="LEM", dtype=torch.float64),
        gyro_mod.SymSPDAttention(6, 5, metric="LCM", dtype=torch.float64),
        gyro_mod.SymSPDAttention(6, 5, metric="AIM", dtype=torch.float64),
        gyro_mod.SymSPDAttention(6, 5, metric="BWM", dtype=torch.float64),
        gyro_mod.SymSPDAttention(6, 5, metric="PEM", dtype=torch.float64),
    ]

    for base_mod in models:
        spd_ops.disable()
        m_ref = copy.deepcopy(base_mod)
        x_ref = X.clone().requires_grad_(True)
        y_ref = m_ref(x_ref)
        y_ref.mean().backward()

        for use_hpu_standin in (False, True):
            ctx = _hpu_standin_ctx() if use_hpu_standin else spd_ops.enabled()
            with ctx, spd_ops.enabled():
                m_opt = copy.deepcopy(base_mod)
                x_opt = X.clone().requires_grad_(True)
                y_opt = m_opt(x_opt)
                y_opt.mean().backward()

            torch.testing.assert_close(y_opt, y_ref, rtol=1e-10, atol=1e-11)
            torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-9, atol=1e-9)
            for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
                if p1.requires_grad:
                    assert p2.grad is not None, f"Missing grad for {type(base_mod).__name__}.{n1}"
                    torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-9, atol=1e-9)

    # Verify check_spd=True still strictly validates non-SPD matrices
    bad = -torch.eye(4, dtype=torch.float64)
    eye = torch.eye(4, dtype=torch.float64)
    with spd_ops.enabled():
        with pytest.raises(ValueError):
            gbw_mod.gbw_chart(bad, eye, 1.0, check_spd=True)


# ---------------------------------------------------------------------------
# 9. Batch-parallel CPU eigh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_eigh_matches_torch_and_falls_back(dtype):
    from spd_ops import _parallel

    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 1e-11, "atol": 1e-11}
    C = _rand_spd(2, 40, 16, 16, dtype=dtype, seed=90)  # 4-D batch, above MIN_WORK
    assert _parallel._chunks(C) == min(torch.get_num_threads(), 80)
    lam_ref, U_ref = torch.linalg.eigh(C)
    lam, U = _parallel.batched_eigh(C)
    assert lam.shape == lam_ref.shape and U.shape == U_ref.shape
    torch.testing.assert_close(lam, lam_ref, **tol)
    torch.testing.assert_close(U @ (lam.unsqueeze(-1) * U.mT), C, **tol)
    torch.testing.assert_close(_parallel.batched_eigvalsh(C), lam_ref, **tol)

    # Below the work threshold, single matrices, and tracked inputs stay serial.
    assert _parallel._chunks(C[0, :4]) == 1
    assert _parallel._chunks(C[0, 0]) == 1
    C_grad = C.clone().requires_grad_(True)
    assert _parallel._chunks(C_grad) == 1
    lam_g, _ = _parallel.batched_eigh(C_grad)
    assert lam_g.requires_grad

    # Untracked call on a tensor that requires grad: parallel, and nothing is recorded.
    with torch.no_grad():
        assert _parallel._chunks(C_grad) > 1 or torch.get_num_threads() == 1
        lam_ng, U_ng = _parallel.batched_eigh(C_grad)
    assert not lam_ng.requires_grad and not U_ng.requires_grad
    torch.testing.assert_close(lam_ng, lam_ref, **tol)


def test_batched_eigh_pool_is_rebuilt_after_fork(monkeypatch):
    from spd_ops import _parallel

    pool = _parallel._pool(2)
    assert _parallel._pool(2) is pool
    # A forked child sees the parent's pool object but none of its threads.
    monkeypatch.setattr(_parallel, "_POOL_KEY", (-1, _parallel._POOL_KEY[1]))
    assert _parallel._pool(2) is not pool


def test_parallel_eigh_hook_parity_and_reversibility():
    orig_forward = sl_func.autograd.modeig_forward
    P = _rand_spd(64, 22, 22, seed=91)
    Q = _rand_spd(64, 22, 22, seed=92)

    def run():
        p, q = P.clone().requires_grad_(True), Q.clone().requires_grad_(True)
        y = (
            sl_func.log_map_airm(p, q)
            + sl_func.parallel_transport_airm(q, p, q)
            + sl_func.matrix_log.apply(q)
        )
        d = sl_func.airm_distance(p, q, precond=True)
        (y.sum() + d.sum()).backward()
        return y.detach(), d.detach(), p.grad, q.grad

    with spd_ops.enabled(parallel_eigh=False):
        assert "parallel_eigh" not in spd_ops.status()["hooks"]
        ref = run()
    import sys

    with spd_ops.enabled():  # default: on for Apple Accelerate, opt-in elsewhere
        assert ("parallel_eigh" in spd_ops.status()["hooks"]) == (sys.platform == "darwin")
    with spd_ops.enabled(parallel_eigh=True):
        assert "parallel_eigh" in spd_ops.status()["hooks"]
        assert sl_func.autograd.modeig_forward is not orig_forward
        out = run()
        with torch.no_grad():
            d_ng = sl_func.airm_distance(P, Q)  # eigenvalue-only path
    assert sl_func.autograd.modeig_forward is orig_forward

    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(d_ng, sl_func.airm_distance(P, Q), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 10. loewner_generic cancellation_free compatibility & HPU fuse default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cancellation_free", [None, True, False])
def test_loewner_generic_cancellation_free_matches_spd_learn(dtype, cancellation_free):
    s = torch.tensor(
        [[1e-7, 1e-6, 1e-4, 1e-4 + 1e-7, 0.5, 0.5 + 1e-10, 2.0]],
        dtype=dtype,
    )
    thresh = 1e-4
    s_mod = s.clamp(min=thresh)
    s_der = (s > thresh).to(dtype)
    G = _rand_sym(1, s.shape[-1], s.shape[-1], dtype=dtype, seed=101)

    ref = sl_loewner.loewner_generic(
        s, s_mod, s_der, cancellation_free=cancellation_free
    )
    got = spd_ops.loewner_generic(
        s, s_mod, s_der, cancellation_free=cancellation_free
    )
    got_had = spd_ops.loewner_generic_hadamard(
        s, s_mod, s_der, G, cancellation_free=cancellation_free
    )
    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-12, "atol": 1e-13}
    torch.testing.assert_close(got, ref, **tol)
    torch.testing.assert_close(got_had, ref * G, **tol)


def test_reeig_backward_with_spd_ops_enabled():
    """ReEig (clamp_eigvals_eigen) calls loewner_generic(..., cancellation_free=False)."""
    from spd_learn.modules import ReEig

    X = _rand_spd(4, 12, 12, dtype=torch.float64, seed=102)
    layer = ReEig(threshold=0.5)

    x_ref = X.clone().requires_grad_(True)
    y_ref = layer(x_ref)
    y_ref.sum().backward()

    with spd_ops.enabled():
        x_got = X.clone().requires_grad_(True)
        y_got = layer(x_got)
        y_got.sum().backward()

    torch.testing.assert_close(y_got, y_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-11, atol=1e-12)


def test_hpu_fuse_defaults_to_opt_in(monkeypatch):
    from spd_ops import hpu_kernels

    monkeypatch.delenv("SPD_OPS_HPU_FUSE", raising=False)
    monkeypatch.setenv("PT_HPU_LAZY_MODE", "0")
    def fn(x):
        return x + 1
    assert hpu_kernels._maybe_hpu_fuse(("test_default_off",), fn, "hpu") is fn


def test_hpu_cholesky_uses_sync_free_cholesky_ex(monkeypatch):
    from spd_ops import hpu_kernels

    P = _rand_spd(3, 6, 6, dtype=torch.float64, seed=103)
    Q = _rand_spd(3, 6, 6, dtype=torch.float64, seed=104)
    ref_L = torch.linalg.cholesky(P)
    # On CPU (not HPU), behaves identically to torch.linalg.cholesky
    torch.testing.assert_close(hpu_kernels.hpu_cholesky(P), ref_L)

    # Stand-in HPU path: verify cholesky_ex(..., check_errors=False) is invoked
    calls = []
    orig_cholesky_ex = torch.linalg.cholesky_ex

    def spy_cholesky_ex(A, *, upper=False, check_errors=False):
        calls.append(check_errors)
        return orig_cholesky_ex(A, upper=upper, check_errors=check_errors)

    monkeypatch.setattr(hpu_kernels, "is_hpu_tensor", lambda t: True)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", spy_cholesky_ex)
    got_L = hpu_kernels.hpu_cholesky(P)
    assert calls == [False]
    torch.testing.assert_close(got_L, ref_L)

    # Verify hpu_gevd_3d & hpu_gevd_eigvals_3d match spd_learn _gevd
    lam_ref, A_ref, B_ref = sl_gevd._gevd(P, Q, precond=True, compute_B=True)
    lam_got, A_got, B_got = hpu_kernels.hpu_gevd_3d(P, Q, sl_gevd._gevd, precond=True, compute_B=True)
    lam_ev = hpu_kernels.hpu_gevd_eigvals_3d(P, Q, sl_gevd._gevd_eigvals, precond=True)
    torch.testing.assert_close(lam_got, lam_ref, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(lam_ev, lam_ref, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(A_got.mT @ (lam_got.unsqueeze(-1) * A_got), Q, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(B_got.mT @ P @ B_got, torch.eye(6, dtype=torch.float64).expand(3, 6, 6), rtol=1e-10, atol=1e-11)


