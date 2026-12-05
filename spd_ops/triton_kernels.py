# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Fused Triton GPU kernels for Loewner matrices and Proposition 2/3 Hadamard pullbacks.

Implements Appendix E.1 and Propositions 2 & 3 of Congedo, Bhatia & Bouchard
(TMLR 12/2026) and ``ChainRulesSPD.jl``. Exploits upper-triangular block symmetry
(`ti > tj` tile pruning + mirrored transpose stores) and diagonal-tile 1D
transcendental deduplication (`ti == tj`). Imports gracefully when Triton is
unavailable (e.g. macOS / CPU-only installs).
"""

from __future__ import annotations

import struct

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as _ld
    except ImportError:
        try:
            from triton.language.extra.cuda import libdevice as _ld
        except ImportError:
            from triton.language import libdevice as _ld  # type: ignore[attr-defined]

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU/macOS environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _ld = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

OP_EXP = 0
OP_LOG = 1
OP_SQRT = 2
OP_INV_SQRT = 3
OP_POWER = 4


def _pick_block(n: int) -> int:
    if n <= 16:
        return 16
    if n <= 32:
        return 32
    return 64


def _pack_f64(val: float) -> Tuple[int, int]:
    """Split an IEEE-754 float64 into two 32-bit halves for exact Triton passing."""
    bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    return int(bits & 0xFFFFFFFF), int(bits >> 32)


if TRITON_AVAILABLE:

    @triton.jit
    def _unpack_thresh(thresh_lo, thresh_hi, dtype):
        bits = (tl.cast(thresh_hi, tl.uint64) << 32) | (
            tl.cast(thresh_lo, tl.uint64) & 0xFFFFFFFF
        )
        return tl.cast(bits, tl.float64, bitcast=True).to(dtype)

    @triton.jit
    def _precompute_1d(x, p, thresh, OP: tl.constexpr, HAS_THRESH: tl.constexpr):
        if OP == 0:
            res = _ld.exp(x)
        else:
            xc = tl.maximum(x, thresh) if HAS_THRESH else x
            if OP == 1:
                res = _ld.log(xc)
            elif OP == 2 or OP == 3:
                res = _ld.sqrt(xc)
            else:
                res = _ld.pow(xc, p.to(xc.dtype))
        return res

    @triton.jit
    def _divided_diff_tile(
        a,
        b,
        fa,
        fb,
        p,
        thresh,
        OP: tl.constexpr,
        HAS_THRESH: tl.constexpr,
    ):
        """Bitwise-symmetric cancellation-free Loewner tile for (a[:, None], b[None, :])."""
        a_col = a[:, None]
        b_row = b[None, :]
        fa_col = fa[:, None]
        fb_row = fb[None, :]
        zero = tl.full((), 0.0, a.dtype)
        one = tl.full((), 1.0, a.dtype)

        is_nan = (a_col != a_col) | (b_row != b_row)
        a_ge_b = a_col >= b_row
        hi = tl.where(a_ge_b, a_col, b_row)
        lo = tl.where(a_ge_b, b_row, a_col)

        if OP == 0:
            d = lo - hi
            exp_hi = tl.where(a_ge_b, fa_col, fb_row)
            is_eq = d == zero
            safe_d = tl.where(is_eq, one, d)
            K = tl.where(is_eq, exp_hi, exp_hi * (_ld.expm1(safe_d) / safe_d))
        elif OP == 2 or OP == 3:
            rt_hi = tl.where(a_ge_b, fa_col, fb_row)
            rt_lo = tl.where(a_ge_b, fb_row, fa_col)
            if OP == 2:
                base = one / (rt_hi + rt_lo)
            else:
                base = (-one) / ((rt_hi * rt_lo) * (rt_hi + rt_lo))
            if HAS_THRESH:
                hi_c = tl.maximum(hi, thresh)
                lo_c = tl.maximum(lo, thresh)
                diff = hi - lo
                safe_diff = tl.where(diff == zero, one, diff)
                scale = (hi_c - lo_c) / safe_diff
                scale = tl.where(lo > thresh, one, scale)
                scale = tl.where(hi <= thresh, zero, scale)
                K = base * scale
            else:
                K = base
        elif OP == 1:
            hi_c = tl.maximum(hi, thresh) if HAS_THRESH else hi
            lo_c = tl.maximum(lo, thresh) if HAS_THRESH else lo
            diff = hi - lo
            diff_c = hi_c - lo_c
            is_eq = diff == zero
            safe_diff = tl.where(is_eq, one, diff)
            w = diff_c / lo_c
            w_fin = (w - w) == zero
            safe_w = tl.where(w_fin, w, zero)
            lhi = tl.where(a_ge_b, fa_col, fb_row)
            llo = tl.where(a_ge_b, fb_row, fa_col)
            num = tl.where(w_fin, _ld.log1p(safe_w), lhi - llo)
            K = tl.where(is_eq, one / hi_c, num / safe_diff)
            if HAS_THRESH:
                K = tl.where(hi <= thresh, zero, K)
        else:
            # OP == 4 (POWER)
            p_t = p.to(a.dtype)
            hi_c = tl.maximum(hi, thresh) if HAS_THRESH else hi
            lo_c = tl.maximum(lo, thresh) if HAS_THRESH else lo
            diff = hi - lo
            diff_c = hi_c - lo_c
            is_eq = diff == zero
            safe_diff = tl.where(is_eq, one, diff)
            hi_pow = tl.where(a_ge_b, fa_col, fb_row)
            lo_pow = tl.where(a_ge_b, fb_row, fa_col)
            w = diff_c / lo_c
            w_fin = (w - w) == zero
            safe_w = tl.where(w_fin, w, zero)
            stable = (lo_pow * _ld.expm1(p_t * _ld.log1p(safe_w))) / safe_diff
            s_fin = w_fin & ((stable - stable) == zero)
            off = tl.where(s_fin, stable, (hi_pow - lo_pow) / safe_diff)
            diag = p_t * _ld.pow(hi_c, p_t - one)
            K = tl.where(is_eq, diag, off)
            if HAS_THRESH:
                K = tl.where(hi <= thresh, zero, K)
            K = tl.where(p_t == zero, zero, K)

        return tl.where(is_nan, a_col + b_row, K)

    @triton.jit
    def _loewner_matrix_kernel(
        s_ptr,
        k_ptr,
        p_ptr,
        n,
        thresh_lo,
        thresh_hi,
        p_lo,
        p_hi,
        OP: tl.constexpr,
        HAS_THRESH: tl.constexpr,
        PER_BATCH_EXP: tl.constexpr,
        HAS_SCALAR_EXP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        if ti > tj:
            return
        b = tl.program_id(0)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        sb = s_ptr + b * n
        a = tl.load(sb + offs_i, mask=mask_i, other=1.0)
        thresh = _unpack_thresh(thresh_lo, thresh_hi, a.dtype) if HAS_THRESH else tl.full((), 0.0, a.dtype)

        if OP == 4:
            if HAS_SCALAR_EXP:
                p = _unpack_thresh(p_lo, p_hi, a.dtype)
            else:
                p = tl.load(p_ptr + (b if PER_BATCH_EXP else 0))
        else:
            p = tl.full((), 0.0, a.dtype)

        fa = _precompute_1d(a, p, thresh, OP, HAS_THRESH)
        if ti == tj:
            bv = a
            fb = fa
            offs_j = offs_i
            mask_j = mask_i
        else:
            offs_j = tj * BLOCK + tl.arange(0, BLOCK)
            mask_j = offs_j < n
            bv = tl.load(sb + offs_j, mask=mask_j, other=1.0)
            fb = _precompute_1d(bv, p, thresh, OP, HAS_THRESH)

        K = _divided_diff_tile(a, bv, fa, fb, p, thresh, OP, HAS_THRESH)

        kb = k_ptr + b * n * n
        out_offs = offs_i[:, None] * n + offs_j[None, :]
        mask_2d = mask_i[:, None] & mask_j[None, :]
        tl.store(kb + out_offs, K, mask=mask_2d)
        if ti < tj:
            out_offs_t = offs_j[:, None] * n + offs_i[None, :]
            mask_2d_t = mask_j[:, None] & mask_i[None, :]
            tl.store(kb + out_offs_t, tl.trans(K), mask=mask_2d_t)

    @triton.jit
    def _loewner_phi_hadamard_kernel(
        lam_ptr,
        flam_ptr,
        j_ptr,
        kj_ptr,
        zj_ptr,
        p_ptr,
        n,
        thresh_lo,
        thresh_hi,
        p_lo,
        p_hi,
        OP: tl.constexpr,
        HAS_THRESH: tl.constexpr,
        PER_BATCH_EXP: tl.constexpr,
        HAS_SCALAR_EXP: tl.constexpr,
        NEED_Q: tl.constexpr,
        NEED_P: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        if ti > tj:
            return
        b = tl.program_id(0)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        lb = lam_ptr + b * n
        fb = flam_ptr + b * n
        a = tl.load(lb + offs_i, mask=mask_i, other=1.0)
        fi = tl.load(fb + offs_i, mask=mask_i, other=1.0)
        thresh = _unpack_thresh(thresh_lo, thresh_hi, a.dtype) if HAS_THRESH else tl.full((), 0.0, a.dtype)

        if OP == 4:
            if HAS_SCALAR_EXP:
                p = _unpack_thresh(p_lo, p_hi, a.dtype)
            else:
                p = tl.load(p_ptr + (b if PER_BATCH_EXP else 0))
        else:
            p = tl.full((), 0.0, a.dtype)

        fpa = _precompute_1d(a, p, thresh, OP, HAS_THRESH) if OP == 3 else fi
        if ti == tj:
            offs_j = offs_i
            mask_j = mask_i
            bv = a
            fj = fi
            fpb = fpa
        else:
            offs_j = tj * BLOCK + tl.arange(0, BLOCK)
            mask_j = offs_j < n
            bv = tl.load(lb + offs_j, mask=mask_j, other=1.0)
            fj = tl.load(fb + offs_j, mask=mask_j, other=1.0)
            fpb = _precompute_1d(bv, p, thresh, OP, HAS_THRESH) if OP == 3 else fj

        mask_2d = mask_i[:, None] & mask_j[None, :]
        K = _divided_diff_tile(a, bv, fpa, fpb, p, thresh, OP, HAS_THRESH)

        base = b * n * n
        mat_offs = base + offs_i[:, None] * n + offs_j[None, :]
        J = tl.load(j_ptr + mat_offs, mask=mask_2d, other=0.0)

        if NEED_Q:
            KJ = K * J
            tl.store(kj_ptr + mat_offs, KJ, mask=mask_2d)
            if ti < tj:
                mat_offs_t = base + offs_j[:, None] * n + offs_i[None, :]
                mask_2d_t = mask_j[:, None] & mask_i[None, :]
                tl.store(kj_ptr + mat_offs_t, tl.trans(KJ), mask=mask_2d_t)

        if NEED_P:
            Z_gen = 0.5 * ((fi[:, None] + fj[None, :]) - (a[:, None] + bv[None, :]) * K)
            if OP == 2:
                Z_exact = (fi[:, None] * fj[None, :]) * K
                if HAS_THRESH:
                    unclamped = (a[:, None] > thresh) & (bv[None, :] > thresh)
                    Z = tl.where(unclamped, Z_exact, Z_gen)
                else:
                    Z = Z_exact
            else:
                Z = Z_gen
            ZJ = Z * J
            tl.store(zj_ptr + mat_offs, ZJ, mask=mask_2d)
            if ti < tj:
                mat_offs_t = base + offs_j[:, None] * n + offs_i[None, :]
                mask_2d_t = mask_j[:, None] & mask_i[None, :]
                tl.store(zj_ptr + mat_offs_t, tl.trans(ZJ), mask=mask_2d_t)

    @triton.jit
    def _loewner_psi_hadamard_kernel(
        lam_ptr,
        flam_ptr,
        j_ptr,
        h_ptr,
        w_ptr,
        p_ptr,
        n,
        thresh_lo,
        thresh_hi,
        p_lo,
        p_hi,
        OP: tl.constexpr,
        HAS_THRESH: tl.constexpr,
        PER_BATCH_EXP: tl.constexpr,
        HAS_SCALAR_EXP: tl.constexpr,
        NEED_Q: tl.constexpr,
        NEED_P: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        if ti > tj:
            return
        b = tl.program_id(0)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        lb = lam_ptr + b * n
        fb = flam_ptr + b * n
        a = tl.load(lb + offs_i, mask=mask_i, other=1.0)
        fi = tl.load(fb + offs_i, mask=mask_i, other=1.0)
        thresh = _unpack_thresh(thresh_lo, thresh_hi, a.dtype) if HAS_THRESH else tl.full((), 0.0, a.dtype)

        if OP == 4:
            if HAS_SCALAR_EXP:
                p = _unpack_thresh(p_lo, p_hi, a.dtype)
            else:
                p = tl.load(p_ptr + (b if PER_BATCH_EXP else 0))
        else:
            p = tl.full((), 0.0, a.dtype)

        fpa = _precompute_1d(a, p, thresh, OP, HAS_THRESH) if OP == 3 else fi
        if ti == tj:
            offs_j = offs_i
            mask_j = mask_i
            bv = a
            fj = fi
            fpb = fpa
        else:
            offs_j = tj * BLOCK + tl.arange(0, BLOCK)
            mask_j = offs_j < n
            bv = tl.load(lb + offs_j, mask=mask_j, other=1.0)
            fj = tl.load(fb + offs_j, mask=mask_j, other=1.0)
            fpb = _precompute_1d(bv, p, thresh, OP, HAS_THRESH) if OP == 3 else fj

        mask_2d = mask_i[:, None] & mask_j[None, :]
        K = _divided_diff_tile(a, bv, fpa, fpb, p, thresh, OP, HAS_THRESH)

        base = b * n * n
        offs_ij = base + offs_i[:, None] * n + offs_j[None, :]
        offs_ji = base + offs_j[None, :] * n + offs_i[:, None]
        J_ij = tl.load(j_ptr + offs_ij, mask=mask_2d, other=0.0)
        J_ji = tl.load(j_ptr + offs_ji, mask=mask_2d, other=0.0)

        H = K * (0.5 * (J_ij + J_ji))
        if NEED_Q:
            tl.store(h_ptr + offs_ij, H, mask=mask_2d)
            if ti < tj:
                offs_t = base + offs_j[:, None] * n + offs_i[None, :]
                mask_t = mask_j[:, None] & mask_i[None, :]
                tl.store(h_ptr + offs_t, tl.trans(H), mask=mask_t)

        if NEED_P:
            W = (
                0.25 * (J_ij - J_ji) * (fj[None, :] - fi[:, None])
                - 0.5 * H * (a[:, None] + bv[None, :])
            )
            tl.store(w_ptr + offs_ij, W, mask=mask_2d)
            if ti < tj:
                offs_t = base + offs_j[:, None] * n + offs_i[None, :]
                mask_t = mask_j[:, None] & mask_i[None, :]
                tl.store(w_ptr + offs_t, tl.trans(W), mask=mask_t)

    @triton.jit
    def _loewner_generic_kernel(
        s_ptr,
        f_ptr,
        df_ptr,
        g_ptr,
        out_ptr,
        n,
        eps_lo,
        eps_hi,
        FUSE_G: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        if (not FUSE_G) and (ti > tj):
            return
        b = tl.program_id(0)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        base = b * n
        a = tl.load(s_ptr + base + offs_i, mask=mask_i, other=0.0)
        fa = tl.load(f_ptr + base + offs_i, mask=mask_i, other=0.0)
        dfa = tl.load(df_ptr + base + offs_i, mask=mask_i, other=0.0)

        if ti == tj:
            offs_j = offs_i
            mask_j = mask_i
            bv = a
            fb = fa
            dfb = dfa
        else:
            offs_j = tj * BLOCK + tl.arange(0, BLOCK)
            mask_j = offs_j < n
            bv = tl.load(s_ptr + base + offs_j, mask=mask_j, other=0.0)
            fb = tl.load(f_ptr + base + offs_j, mask=mask_j, other=0.0)
            dfb = tl.load(df_ptr + base + offs_j, mask=mask_j, other=0.0)

        mask_2d = mask_i[:, None] & mask_j[None, :]
        eps = _unpack_thresh(eps_lo, eps_hi, a.dtype)
        one = tl.full((), 1.0, a.dtype)
        den = a[:, None] - bv[None, :]
        tol = eps * tl.maximum(tl.abs(a[:, None]), tl.abs(bv[None, :]))
        is_eq = tl.abs(den) <= tol
        safe_den = tl.where(is_eq, one, den)
        K = tl.where(
            is_eq,
            0.5 * (dfa[:, None] + dfb[None, :]),
            (fa[:, None] - fb[None, :]) / safe_den,
        )

        mat_base = b * n * n
        mat_offs = mat_base + offs_i[:, None] * n + offs_j[None, :]
        if FUSE_G:
            G = tl.load(g_ptr + mat_offs, mask=mask_2d, other=0.0)
            tl.store(out_ptr + mat_offs, K * G, mask=mask_2d)
        else:
            tl.store(out_ptr + mat_offs, K, mask=mask_2d)
            if ti < tj:
                mat_offs_t = mat_base + offs_j[:, None] * n + offs_i[None, :]
                mask_2d_t = mask_j[:, None] & mask_i[None, :]
                tl.store(out_ptr + mat_offs_t, tl.trans(K), mask=mask_2d_t)

    @triton.jit
    def _loewner_hadamard_kernel(
        s_ptr,
        g_ptr,
        out_ptr,
        p_ptr,
        n,
        thresh_lo,
        thresh_hi,
        p_lo,
        p_hi,
        OP: tl.constexpr,
        HAS_THRESH: tl.constexpr,
        PER_BATCH_EXP: tl.constexpr,
        HAS_SCALAR_EXP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        sb = s_ptr + b * n
        a = tl.load(sb + offs_i, mask=mask_i, other=1.0)
        thresh = _unpack_thresh(thresh_lo, thresh_hi, a.dtype) if HAS_THRESH else tl.full((), 0.0, a.dtype)

        if OP == 4:
            if HAS_SCALAR_EXP:
                p = _unpack_thresh(p_lo, p_hi, a.dtype)
            else:
                p = tl.load(p_ptr + (b if PER_BATCH_EXP else 0))
        else:
            p = tl.full((), 0.0, a.dtype)

        fa = _precompute_1d(a, p, thresh, OP, HAS_THRESH)
        if ti == tj:
            offs_j = offs_i
            mask_j = mask_i
            bv = a
            fb = fa
        else:
            offs_j = tj * BLOCK + tl.arange(0, BLOCK)
            mask_j = offs_j < n
            bv = tl.load(sb + offs_j, mask=mask_j, other=1.0)
            fb = _precompute_1d(bv, p, thresh, OP, HAS_THRESH)

        mask_2d = mask_i[:, None] & mask_j[None, :]
        K = _divided_diff_tile(a, bv, fa, fb, p, thresh, OP, HAS_THRESH)

        mat_offs = b * n * n + offs_i[:, None] * n + offs_j[None, :]
        G = tl.load(g_ptr + mat_offs, mask=mask_2d, other=0.0)
        tl.store(out_ptr + mat_offs, K * G, mask=mask_2d)

    @triton.jit
    def _sym_to_upper_kernel(
        x_ptr,
        out_ptr,
        n,
        m,
        s_lo,
        s_hi,
        PRESERVE_NORM: tl.constexpr,
        UPPER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        if UPPER and (ti > tj):
            return
        if (not UPPER) and (ti < tj):
            return

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        offs_j = tj * BLOCK + tl.arange(0, BLOCK)
        i2 = offs_i[:, None]
        j2 = offs_j[None, :]
        in_bounds = (i2 < n) & (j2 < n)
        tri = (i2 <= j2) if UPPER else (j2 <= i2)
        mask = in_bounds & tri

        val = tl.load(x_ptr + b * n * n + i2 * n + j2, mask=mask, other=0.0)
        if PRESERVE_NORM:
            scale = _unpack_thresh(s_lo, s_hi, val.dtype)
            val = tl.where(i2 != j2, val * scale, val)
        k = ((i2 * (2 * n - i2 - 1)) // 2 + j2) if UPPER else ((i2 * (i2 + 1)) // 2 + j2)
        tl.store(out_ptr + b * m + k, val, mask=mask)

    @triton.jit
    def _sym_to_upper_bwd_kernel(
        g_ptr,
        gx_ptr,
        n,
        m,
        s_lo,
        s_hi,
        PRESERVE_NORM: tl.constexpr,
        UPPER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        offs_j = tj * BLOCK + tl.arange(0, BLOCK)
        i2 = offs_i[:, None]
        j2 = offs_j[None, :]
        in_bounds = (i2 < n) & (j2 < n)
        tri = (i2 <= j2) if UPPER else (j2 <= i2)
        mask = in_bounds & tri

        k = ((i2 * (2 * n - i2 - 1)) // 2 + j2) if UPPER else ((i2 * (i2 + 1)) // 2 + j2)
        val = tl.load(g_ptr + b * m + k, mask=mask, other=0.0)
        if PRESERVE_NORM:
            scale = _unpack_thresh(s_lo, s_hi, val.dtype)
            val = tl.where(i2 != j2, val * scale, val)
        val = tl.where(tri, val, tl.full((), 0.0, val.dtype))
        tl.store(gx_ptr + b * n * n + i2 * n + j2, val, mask=in_bounds)

    @triton.jit
    def _vec_to_sym_kernel(
        v_ptr,
        x_ptr,
        n,
        m,
        s_lo,
        s_hi,
        PRESERVE_NORM: tl.constexpr,
        UPPER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        offs_j = tj * BLOCK + tl.arange(0, BLOCK)
        i2 = offs_i[:, None]
        j2 = offs_j[None, :]
        in_bounds = (i2 < n) & (j2 < n)

        r = tl.minimum(i2, j2) if UPPER else tl.maximum(i2, j2)
        c = tl.maximum(i2, j2) if UPPER else tl.minimum(i2, j2)
        k = ((r * (2 * n - r - 1)) // 2 + c) if UPPER else ((r * (r + 1)) // 2 + c)
        val = tl.load(v_ptr + b * m + k, mask=in_bounds, other=0.0)
        if PRESERVE_NORM:
            inv_scale = _unpack_thresh(s_lo, s_hi, val.dtype)
            val = tl.where(i2 != j2, val * inv_scale, val)
        tl.store(x_ptr + b * n * n + i2 * n + j2, val, mask=in_bounds)

    @triton.jit
    def _vec_to_sym_bwd_kernel(
        gx_ptr,
        gv_ptr,
        n,
        m,
        s_lo,
        s_hi,
        PRESERVE_NORM: tl.constexpr,
        UPPER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        if UPPER and (ti > tj):
            return
        if (not UPPER) and (ti < tj):
            return

        offs_i = ti * BLOCK + tl.arange(0, BLOCK)
        offs_j = tj * BLOCK + tl.arange(0, BLOCK)
        i2 = offs_i[:, None]
        j2 = offs_j[None, :]
        in_bounds = (i2 < n) & (j2 < n)
        tri = (i2 <= j2) if UPPER else (j2 <= i2)
        mask = in_bounds & tri

        base = b * n * n
        g_ij = tl.load(gx_ptr + base + i2 * n + j2, mask=mask, other=0.0)
        g_ji = tl.load(gx_ptr + base + j2 * n + i2, mask=mask, other=0.0)
        if PRESERVE_NORM:
            inv_scale = _unpack_thresh(s_lo, s_hi, g_ij.dtype)
            off_val = (g_ij + g_ji) * inv_scale
        else:
            off_val = g_ij + g_ji
        val = tl.where(i2 == j2, g_ij, off_val)
        k = ((i2 * (2 * n - i2 - 1)) // 2 + j2) if UPPER else ((i2 * (i2 + 1)) // 2 + j2)
        tl.store(gv_ptr + b * m + k, val, mask=mask)


_SQRT2_LO, _SQRT2_HI = _pack_f64(2.0 ** 0.5)
_INV_SQRT2_LO, _INV_SQRT2_HI = _pack_f64(2.0 ** -0.5)


def _triton_exp_args(
    op: int,
    exponent: Optional[torch.Tensor],
    scalar_exp: Optional[float],
    ref: torch.Tensor,
    batch: int,
) -> Tuple[torch.Tensor, bool, bool, int, int]:
    if op != OP_POWER:
        return ref, False, False, 0, 0
    if scalar_exp is not None:
        p_lo, p_hi = _pack_f64(scalar_exp)
        return ref, False, True, p_lo, p_hi
    assert exponent is not None
    exp_c = exponent.contiguous()
    return exp_c, (exp_c.numel() == batch), False, 0, 0


def loewner_matrix_triton(
    s: torch.Tensor,
    op: int,
    exponent: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    scalar_exp: Optional[float] = None,
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    s_c = s.contiguous()
    n = s_c.shape[-1]
    K = torch.empty((*s_c.shape, n), dtype=s_c.dtype, device=s_c.device)
    if n == 0 or s_c.numel() == 0:
        return K
    batch = s_c.numel() // n
    exp_c, per_batch, has_sc, p_lo, p_hi = _triton_exp_args(
        op, exponent, scalar_exp, s_c, batch
    )
    t_lo, t_hi = _pack_f64(thresh_val) if has_thresh else (0, 0)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _loewner_matrix_kernel[grid](
        s_c, K, exp_c, n, t_lo, t_hi, p_lo, p_hi,
        OP=op, HAS_THRESH=has_thresh, PER_BATCH_EXP=per_batch, HAS_SCALAR_EXP=has_sc,
        BLOCK=block,
    )
    return K


def loewner_generic_triton(
    s: torch.Tensor, s_modified: torch.Tensor, s_derivative: torch.Tensor, eps: float
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    s_c, f_c, df_c = s.contiguous(), s_modified.contiguous(), s_derivative.contiguous()
    n = s_c.shape[-1]
    K = torch.empty((*s_c.shape, n), dtype=s_c.dtype, device=s_c.device)
    if n == 0 or s_c.numel() == 0:
        return K
    batch = s_c.numel() // n
    e_lo, e_hi = _pack_f64(eps)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _loewner_generic_kernel[grid](
        s_c, f_c, df_c, K, K, n, e_lo, e_hi, FUSE_G=False, BLOCK=block
    )
    return K


def loewner_generic_hadamard_triton(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    G: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    s_c, f_c, df_c, G_c = (
        s.contiguous(), s_modified.contiguous(), s_derivative.contiguous(), G.contiguous()
    )
    n = s_c.shape[-1]
    out = torch.empty_like(G_c)
    if n == 0 or s_c.numel() == 0:
        return out
    batch = s_c.numel() // n
    e_lo, e_hi = _pack_f64(eps)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _loewner_generic_kernel[grid](
        s_c, f_c, df_c, G_c, out, n, e_lo, e_hi, FUSE_G=True, BLOCK=block
    )
    return out


def loewner_hadamard_triton(
    s: torch.Tensor,
    G: torch.Tensor,
    op: int,
    exponent: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    scalar_exp: Optional[float] = None,
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    s_c, G_c = s.contiguous(), G.contiguous()
    n = s_c.shape[-1]
    out = torch.empty_like(G_c)
    if n == 0 or s_c.numel() == 0:
        return out
    batch = s_c.numel() // n
    exp_c, per_batch, has_sc, p_lo, p_hi = _triton_exp_args(
        op, exponent, scalar_exp, s_c, batch
    )
    t_lo, t_hi = _pack_f64(thresh_val) if has_thresh else (0, 0)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _loewner_hadamard_kernel[grid](
        s_c, G_c, out, exp_c, n, t_lo, t_hi, p_lo, p_hi,
        OP=op, HAS_THRESH=has_thresh, PER_BATCH_EXP=per_batch, HAS_SCALAR_EXP=has_sc,
        BLOCK=block,
    )
    return out


def loewner_phi_hadamard_triton(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    J: torch.Tensor,
    op: int,
    exponent: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    need_Q: bool,
    need_P: bool,
    scalar_exp: Optional[float] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    lam_c, flam_c, J_c = lam.contiguous(), f_lam.contiguous(), J.contiguous()
    n = lam_c.shape[-1]
    KJ = torch.empty_like(J_c) if need_Q else J_c
    ZJ = torch.empty_like(J_c) if need_P else J_c
    if n == 0 or lam_c.numel() == 0 or (not need_Q and not need_P):
        return (KJ if need_Q else None), (ZJ if need_P else None)
    batch = lam_c.numel() // n
    exp_c, per_batch, has_sc, p_lo, p_hi = _triton_exp_args(
        op, exponent, scalar_exp, lam_c, batch
    )
    t_lo, t_hi = _pack_f64(thresh_val) if has_thresh else (0, 0)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _loewner_phi_hadamard_kernel[grid](
        lam_c, flam_c, J_c, KJ, ZJ, exp_c, n, t_lo, t_hi, p_lo, p_hi,
        OP=op, HAS_THRESH=has_thresh, PER_BATCH_EXP=per_batch, HAS_SCALAR_EXP=has_sc,
        NEED_Q=need_Q, NEED_P=need_P, BLOCK=block,
    )
    return (KJ if need_Q else None), (ZJ if need_P else None)


def loewner_psi_hadamard_triton(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    J: torch.Tensor,
    op: int,
    exponent: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    need_Q: bool,
    need_P: bool,
    scalar_exp: Optional[float] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    lam_c, flam_c, J_c = lam.contiguous(), f_lam.contiguous(), J.contiguous()
    n = lam_c.shape[-1]
    H = torch.empty_like(J_c) if need_Q else J_c
    W = torch.empty_like(J_c) if need_P else J_c
    if n == 0 or lam_c.numel() == 0 or (not need_Q and not need_P):
        return (H if need_Q else None), (W if need_P else None)
    batch = lam_c.numel() // n
    exp_c, per_batch, has_sc, p_lo, p_hi = _triton_exp_args(
        op, exponent, scalar_exp, lam_c, batch
    )
    t_lo, t_hi = _pack_f64(thresh_val) if has_thresh else (0, 0)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _loewner_psi_hadamard_kernel[grid](
        lam_c, flam_c, J_c, H, W, exp_c, n, t_lo, t_hi, p_lo, p_hi,
        OP=op, HAS_THRESH=has_thresh, PER_BATCH_EXP=per_batch, HAS_SCALAR_EXP=has_sc,
        NEED_Q=need_Q, NEED_P=need_P, BLOCK=block,
    )
    return (H if need_Q else None), (W if need_P else None)


def sym_to_upper_triton(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    X_c = X.contiguous()
    n = X_c.shape[-1]
    m = n * (n + 1) // 2
    out = torch.empty((*X_c.shape[:-2], m), dtype=X_c.dtype, device=X_c.device)
    if n == 0 or X_c.numel() == 0:
        return out
    batch = X_c.numel() // (n * n)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _sym_to_upper_kernel[grid](
        X_c, out, n, m, _SQRT2_LO, _SQRT2_HI,
        PRESERVE_NORM=preserve_norm, UPPER=upper, BLOCK=block,
    )
    return out


def sym_to_upper_bwd_triton(
    grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    g_c = grad_out.contiguous()
    grad_X = torch.empty((*g_c.shape[:-1], n, n), dtype=g_c.dtype, device=g_c.device)
    if n == 0 or g_c.numel() == 0:
        return grad_X
    m = n * (n + 1) // 2
    batch = g_c.numel() // m
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _sym_to_upper_bwd_kernel[grid](
        g_c, grad_X, n, m, _SQRT2_LO, _SQRT2_HI,
        PRESERVE_NORM=preserve_norm, UPPER=upper, BLOCK=block,
    )
    return grad_X


def vec_to_sym_triton(
    v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    v_c = v.contiguous()
    X = torch.empty((*v_c.shape[:-1], n, n), dtype=v_c.dtype, device=v_c.device)
    if n == 0 or v_c.numel() == 0:
        return X
    m = n * (n + 1) // 2
    batch = v_c.numel() // m
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _vec_to_sym_kernel[grid](
        v_c, X, n, m, _INV_SQRT2_LO, _INV_SQRT2_HI,
        PRESERVE_NORM=preserve_norm, UPPER=upper, BLOCK=block,
    )
    return X


def vec_to_sym_bwd_triton(
    grad_X: torch.Tensor, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    g_c = grad_X.contiguous()
    n = g_c.shape[-1]
    m = n * (n + 1) // 2
    grad_v = torch.empty((*g_c.shape[:-2], m), dtype=g_c.dtype, device=g_c.device)
    if n == 0 or g_c.numel() == 0:
        return grad_v
    batch = g_c.numel() // (n * n)
    block = _pick_block(n)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _vec_to_sym_bwd_kernel[grid](
        g_c, grad_v, n, m, _INV_SQRT2_LO, _INV_SQRT2_HI,
        PRESERVE_NORM=preserve_norm, UPPER=upper, BLOCK=block,
    )
    return grad_v
