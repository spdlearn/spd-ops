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
