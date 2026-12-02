# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Native Apple Metal (MPS) shaders via ``torch.mps.compile_shader``.

Accelerates all Loewner matrices, fused Proposition 2/3 & EVD Hadamard
pullbacks, ``ensure_sym``, ``sym_to_upper``, and ``vec_to_sym`` directly on
Apple Silicon GPUs in ``float32`` without external build tools.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

MPS_SHADER_AVAILABLE = bool(
    torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
)

OP_EXP = 0
OP_LOG = 1
OP_SQRT = 2
OP_INV_SQRT = 3
OP_POWER = 4

_SHADER_LIB: Any = None
_MPS_DUMMY_F32: Optional[torch.Tensor] = None


def _mps_dummy() -> torch.Tensor:
    global _MPS_DUMMY_F32
    if _MPS_DUMMY_F32 is None:
        _MPS_DUMMY_F32 = torch.zeros(1, dtype=torch.float32, device="mps")
    return _MPS_DUMMY_F32

_MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant float SQRT2_F = 1.4142135623730951f;
constant float INV_SQRT2_F = 0.7071067811865476f;

inline float expm1_exact(float x) {
    float ax = fabs(x);
    if (ax < 1e-4f) {
        return fma(x * x, fma(x, fma(x, 1.0f / 24.0f, 1.0f / 6.0f), 0.5f), x);
    }
    float u = exp(x);
    if (u == 1.0f) return x;
    if (!isfinite(u)) return u - 1.0f;
    return (u - 1.0f) * (x / log(u));
}

inline float log1p_exact(float x) {
    float ax = fabs(x);
    if (ax < 1e-4f) {
        return fma(x * x, fma(x, fma(x, -0.25f, 1.0f / 3.0f), -0.5f), x);
    }
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    if (!isfinite(u)) return log(x);
    return log(u) * (x / (u - 1.0f));
}

inline float divided_diff_f32(
    uint op,
    float a,
    float b,
    float p,
    uint has_thresh,
    float thresh)
{
    if (isnan(a) || isnan(b)) {
        return a + b;
    }
    bool a_ge_b = (a >= b);
    float hi = a_ge_b ? a : b;
    float lo = a_ge_b ? b : a;

    if (op == 0u) {
        float d = lo - hi;
        float exp_hi = exp(hi);
        return (d == 0.0f) ? exp_hi : exp_hi * (expm1_exact(d) / d);
    }

    if (has_thresh && hi <= thresh) {
        return 0.0f;
    }

    float hi_c = (has_thresh && hi < thresh) ? thresh : hi;
    float lo_c = (has_thresh && lo < thresh) ? thresh : lo;
    float diff = hi - lo;
    float diff_c = hi_c - lo_c;

    if (op == 2u) {
        float base = 1.0f / (sqrt(hi_c) + sqrt(lo_c));
        if (!has_thresh || lo > thresh) return base;
        return base * (diff_c / diff);
    }

    if (op == 3u) {
        float rt_hi = sqrt(hi_c);
        float rt_lo = sqrt(lo_c);
        float base = -1.0f / ((rt_hi * rt_lo) * (rt_hi + rt_lo));
        if (!has_thresh || lo > thresh) return base;
        return base * (diff_c / diff);
    }

    if (op == 1u) {
        if (diff == 0.0f) return 1.0f / hi_c;
        float w = diff_c / lo_c;
        if (isfinite(w)) return log1p_exact(w) / diff;
        return (log(hi_c) - log(lo_c)) / diff;
    }

    // op == 4u (POWER)
    if (p == 0.0f) return 0.0f;
    if (diff == 0.0f) return p * pow(hi_c, p - 1.0f);
    float lo_pow = pow(lo_c, p);
    float w = diff_c / lo_c;
    if (isfinite(w)) {
        float val = (lo_pow * expm1_exact(p * log1p_exact(w))) / diff;
        if (isfinite(val)) return val;
    }
    return (pow(hi_c, p) - lo_pow) / diff;
}

kernel void loewner_matrix_f32(
    device const float* s [[buffer(0)]],
    device float* K [[buffer(1)]],
    device const float* p_buf [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& op [[buffer(4)]],
    constant uint& has_thresh [[buffer(5)]],
    constant float& thresh [[buffer(6)]],
    constant uint& exp_mode [[buffer(7)]],
    constant float& p_scalar [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    float a = s[b * n + i];
    float bv = s[b * n + j];
    float p = (op == 4u) ? (exp_mode == 2u ? p_scalar : p_buf[exp_mode ? b : 0u]) : 0.0f;
    K[b * n * n + i * n + j] = divided_diff_f32(op, a, bv, p, has_thresh, thresh);
}

kernel void loewner_generic_f32(
    device const float* s [[buffer(0)]],
    device const float* f [[buffer(1)]],
    device const float* df [[buffer(2)]],
    device float* K [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    float a = s[b * n + i];
    float bv = s[b * n + j];
    float den = a - bv;
    float tol = eps * fmax(fabs(a), fabs(bv));
    float val;
    if (fabs(den) <= tol) {
        val = 0.5f * (df[b * n + i] + df[b * n + j]);
    } else {
        val = (f[b * n + i] - f[b * n + j]) / den;
    }
    K[b * n * n + i * n + j] = val;
}

kernel void loewner_hadamard_f32(
    device const float* s [[buffer(0)]],
    device const float* G [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const float* p_buf [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& op [[buffer(5)]],
    constant uint& has_thresh [[buffer(6)]],
    constant float& thresh [[buffer(7)]],
    constant uint& exp_mode [[buffer(8)]],
    constant float& p_scalar [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    float a = s[b * n + i];
    float bv = s[b * n + j];
    float p = (op == 4u) ? (exp_mode == 2u ? p_scalar : p_buf[exp_mode ? b : 0u]) : 0.0f;
    float kij = divided_diff_f32(op, a, bv, p, has_thresh, thresh);
    uint idx = b * n * n + i * n + j;
    out[idx] = kij * G[idx];
}

kernel void loewner_generic_hadamard_f32(
    device const float* s [[buffer(0)]],
    device const float* f [[buffer(1)]],
    device const float* df [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    float a = s[b * n + i];
    float bv = s[b * n + j];
    float den = a - bv;
    float tol = eps * fmax(fabs(a), fabs(bv));
    float kij = (fabs(den) <= tol)
        ? 0.5f * (df[b * n + i] + df[b * n + j])
        : (f[b * n + i] - f[b * n + j]) / den;
    uint idx = b * n * n + i * n + j;
    out[idx] = kij * G[idx];
}

kernel void loewner_phi_hadamard_f32(
    device const float* lam [[buffer(0)]],
    device const float* flam [[buffer(1)]],
    device const float* J [[buffer(2)]],
    device float* KJ [[buffer(3)]],
    device float* ZJ [[buffer(4)]],
    device const float* p_buf [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& op [[buffer(7)]],
    constant uint& has_thresh [[buffer(8)]],
    constant float& thresh [[buffer(9)]],
    constant uint& exp_mode [[buffer(10)]],
    constant float& p_scalar [[buffer(11)]],
    constant uint& need_Q [[buffer(12)]],
    constant uint& need_P [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    float li = lam[b * n + i];
    float lj = lam[b * n + j];
    float fi = flam[b * n + i];
    float fj = flam[b * n + j];
    float p = (op == 4u) ? (exp_mode == 2u ? p_scalar : p_buf[exp_mode ? b : 0u]) : 0.0f;
    float kij = divided_diff_f32(op, li, lj, p, has_thresh, thresh);
    uint idx = b * n * n + i * n + j;
    float jij = J[idx];
    if (need_Q) {
        KJ[idx] = kij * jij;
    }
    if (need_P) {
        float zij;
        if (op == 2u && (!has_thresh || (li > thresh && lj > thresh))) {
            zij = (fi * fj) * kij;
        } else {
            zij = 0.5f * ((fi + fj) - (li + lj) * kij);
        }
        ZJ[idx] = zij * jij;
    }
}

kernel void loewner_psi_hadamard_f32(
    device const float* lam [[buffer(0)]],
    device const float* flam [[buffer(1)]],
    device const float* J [[buffer(2)]],
    device float* H [[buffer(3)]],
    device float* W [[buffer(4)]],
    device const float* p_buf [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& op [[buffer(7)]],
    constant uint& has_thresh [[buffer(8)]],
    constant float& thresh [[buffer(9)]],
    constant uint& exp_mode [[buffer(10)]],
    constant float& p_scalar [[buffer(11)]],
    constant uint& need_Q [[buffer(12)]],
    constant uint& need_P [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    float li = lam[b * n + i];
    float lj = lam[b * n + j];
    float fi = flam[b * n + i];
    float fj = flam[b * n + j];
    float p = (op == 4u) ? (exp_mode == 2u ? p_scalar : p_buf[exp_mode ? b : 0u]) : 0.0f;
    float kij = divided_diff_f32(op, li, lj, p, has_thresh, thresh);
    uint base = b * n * n;
    float jij = J[base + i * n + j];
    float jji = J[base + j * n + i];
    float hij = kij * (0.5f * (jij + jji));
    if (need_Q) {
        H[base + i * n + j] = hij;
    }
    if (need_P) {
        W[base + i * n + j] = 0.25f * (jij - jji) * (fj - fi) - 0.5f * hij * (li + lj);
    }
}

kernel void ensure_sym_f32(
    device const float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    uint base = b * n * n;
    Y[base + i * n + j] = 0.5f * (X[base + i * n + j] + X[base + j * n + i]);
}

kernel void sym_to_upper_f32(
    device const float* X [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& preserve_norm [[buffer(3)]],
    constant uint& upper [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    uint m = (n * (n + 1u)) / 2u;
    uint k;
    if (upper) {
        if (i > j) return;
        k = (i * (2u * n - i - 1u)) / 2u + j;
    } else {
        if (j > i) return;
        k = (i * (i + 1u)) / 2u + j;
    }
    float v = X[b * n * n + i * n + j];
    if (preserve_norm && i != j) v *= SQRT2_F;
    out[b * m + k] = v;
}

kernel void sym_to_upper_bwd_f32(
    device const float* grad_out [[buffer(0)]],
    device float* grad_X [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& preserve_norm [[buffer(3)]],
    constant uint& upper [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    uint m = (n * (n + 1u)) / 2u;
    bool active = upper ? (i <= j) : (j <= i);
    float val = 0.0f;
    if (active) {
        uint k = upper ? ((i * (2u * n - i - 1u)) / 2u + j) : ((i * (i + 1u)) / 2u + j);
        val = grad_out[b * m + k];
        if (preserve_norm && i != j) val *= SQRT2_F;
    }
    grad_X[b * n * n + i * n + j] = val;
}

kernel void vec_to_sym_f32(
    device const float* v [[buffer(0)]],
    device float* X [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& preserve_norm [[buffer(3)]],
    constant uint& upper [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    uint m = (n * (n + 1u)) / 2u;
    uint r = upper ? min(i, j) : max(i, j);
    uint c = upper ? max(i, j) : min(i, j);
    uint k = upper ? ((r * (2u * n - r - 1u)) / 2u + c) : ((r * (r + 1u)) / 2u + c);
    float val = v[b * m + k];
    if (preserve_norm && i != j) val *= INV_SQRT2_F;
    X[b * n * n + i * n + j] = val;
}

kernel void vec_to_sym_bwd_f32(
    device const float* grad_X [[buffer(0)]],
    device float* grad_v [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& preserve_norm [[buffer(3)]],
    constant uint& upper [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (i >= n || j >= n) return;
    uint m = (n * (n + 1u)) / 2u;
    uint k;
    if (upper) {
        if (i > j) return;
        k = (i * (2u * n - i - 1u)) / 2u + j;
    } else {
        if (j > i) return;
        k = (i * (i + 1u)) / 2u + j;
    }
    uint base = b * n * n;
    float g;
    if (i == j) {
        g = grad_X[base + i * n + i];
    } else {
        g = grad_X[base + i * n + j] + grad_X[base + j * n + i];
        if (preserve_norm) g *= INV_SQRT2_F;
    }
    grad_v[b * m + k] = g;
}
"""


def get_mps_lib() -> Any:
    """Compile (once) and cache the native Metal shader library."""
    global _SHADER_LIB
    if _SHADER_LIB is None:
        if not MPS_SHADER_AVAILABLE:
            raise RuntimeError("PyTorch Metal shader compilation is not available")
        _SHADER_LIB = torch.mps.compile_shader(_MSL_SOURCE)
    return _SHADER_LIB


def _mps_exp_args(
    op: int, exponent: Optional[torch.Tensor], scalar_exp: Optional[float], batch: int
) -> Tuple[torch.Tensor, int, float]:
    if op != OP_POWER:
        return _mps_dummy(), 0, 0.0
    if scalar_exp is not None:
        return _mps_dummy(), 2, float(scalar_exp)
    assert exponent is not None
    exp_c = exponent.contiguous()
    exp_mode = 1 if exp_c.numel() == batch else 0
    return exp_c, exp_mode, 0.0


def loewner_matrix_mps(
    s: torch.Tensor,
    op: int,
    exponent: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    scalar_exp: Optional[float] = None,
) -> torch.Tensor:
    s_c = s.contiguous()
    n = s_c.shape[-1]
    K = torch.empty((*s_c.shape, n), dtype=s_c.dtype, device=s_c.device)
    if n == 0 or s_c.numel() == 0:
        return K
    batch = s_c.numel() // n
    exp_c, exp_mode, p_sc = _mps_exp_args(op, exponent, scalar_exp, batch)
    get_mps_lib().loewner_matrix_f32(
        s_c, K, exp_c, n, op, int(has_thresh), float(thresh_val), exp_mode, p_sc,
        threads=(n, n, batch),
    )
    return K


def loewner_generic_mps(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    s_c = s.contiguous()
    f_c = s_modified.contiguous()
    df_c = s_derivative.contiguous()
    n = s_c.shape[-1]
    K = torch.empty((*s_c.shape, n), dtype=s_c.dtype, device=s_c.device)
    if n == 0 or s_c.numel() == 0:
        return K
    batch = s_c.numel() // n
    get_mps_lib().loewner_generic_f32(
        s_c, f_c, df_c, K, n, float(eps), threads=(n, n, batch)
    )
    return K


def loewner_hadamard_mps(
    s: torch.Tensor,
    G: torch.Tensor,
    op: int,
    exponent: Optional[torch.Tensor],
    has_thresh: bool,
    thresh_val: float,
    scalar_exp: Optional[float] = None,
) -> torch.Tensor:
    s_c = s.contiguous()
    G_c = G.contiguous()
    n = s_c.shape[-1]
    out = torch.empty_like(G_c)
    if n == 0 or s_c.numel() == 0:
        return out
    batch = s_c.numel() // n
    exp_c, exp_mode, p_sc = _mps_exp_args(op, exponent, scalar_exp, batch)
    get_mps_lib().loewner_hadamard_f32(
        s_c, G_c, out, exp_c, n, op, int(has_thresh), float(thresh_val), exp_mode, p_sc,
        threads=(n, n, batch),
    )
    return out


def loewner_generic_hadamard_mps(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    G: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    s_c = s.contiguous()
    f_c = s_modified.contiguous()
    df_c = s_derivative.contiguous()
    G_c = G.contiguous()
    n = s_c.shape[-1]
    out = torch.empty_like(G_c)
    if n == 0 or s_c.numel() == 0:
        return out
    batch = s_c.numel() // n
    get_mps_lib().loewner_generic_hadamard_f32(
        s_c, f_c, df_c, G_c, out, n, float(eps), threads=(n, n, batch)
    )
    return out


def loewner_phi_hadamard_mps(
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
    lam_c = lam.contiguous()
    flam_c = f_lam.contiguous()
    J_c = J.contiguous()
    n = lam_c.shape[-1]
    dummy = _mps_dummy()
    KJ = torch.empty_like(J_c) if need_Q else dummy
    ZJ = torch.empty_like(J_c) if need_P else dummy
    if n == 0 or lam_c.numel() == 0 or (not need_Q and not need_P):
        return (KJ if need_Q else None), (ZJ if need_P else None)
    batch = lam_c.numel() // n
    exp_c, exp_mode, p_sc = _mps_exp_args(op, exponent, scalar_exp, batch)
    get_mps_lib().loewner_phi_hadamard_f32(
        lam_c, flam_c, J_c, KJ, ZJ, exp_c, n, op, int(has_thresh), float(thresh_val),
        exp_mode, p_sc, int(need_Q), int(need_P), threads=(n, n, batch),
    )
    return (KJ if need_Q else None), (ZJ if need_P else None)


def loewner_psi_hadamard_mps(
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
    lam_c = lam.contiguous()
    flam_c = f_lam.contiguous()
    J_c = J.contiguous()
    n = lam_c.shape[-1]
    dummy = _mps_dummy()
    H = torch.empty_like(J_c) if need_Q else dummy
    W = torch.empty_like(J_c) if need_P else dummy
    if n == 0 or lam_c.numel() == 0 or (not need_Q and not need_P):
        return (H if need_Q else None), (W if need_P else None)
    batch = lam_c.numel() // n
    exp_c, exp_mode, p_sc = _mps_exp_args(op, exponent, scalar_exp, batch)
    get_mps_lib().loewner_psi_hadamard_f32(
        lam_c, flam_c, J_c, H, W, exp_c, n, op, int(has_thresh), float(thresh_val),
        exp_mode, p_sc, int(need_Q), int(need_P), threads=(n, n, batch),
    )
    return (H if need_Q else None), (W if need_P else None)


def ensure_sym_mps(X: torch.Tensor) -> torch.Tensor:
    X_c = X.contiguous()
    n = X_c.shape[-1]
    Y = torch.empty_like(X_c)
    if n == 0 or X_c.numel() == 0:
        return Y
    batch = X_c.numel() // (n * n)
    get_mps_lib().ensure_sym_f32(X_c, Y, n, threads=(n, n, batch))
    return Y


def sym_to_upper_mps(X: torch.Tensor, preserve_norm: bool, upper: bool) -> torch.Tensor:
    X_c = X.contiguous()
    n = X_c.shape[-1]
    m = n * (n + 1) // 2
    out = torch.empty((*X_c.shape[:-2], m), dtype=X_c.dtype, device=X_c.device)
    if n == 0 or X_c.numel() == 0:
        return out
    batch = X_c.numel() // (n * n)
    get_mps_lib().sym_to_upper_f32(
        X_c, out, n, int(preserve_norm), int(upper), threads=(n, n, batch)
    )
    return out


def sym_to_upper_bwd_mps(
    grad_out: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    g_c = grad_out.contiguous()
    grad_X = torch.empty((*g_c.shape[:-1], n, n), dtype=g_c.dtype, device=g_c.device)
    if n == 0 or g_c.numel() == 0:
        return grad_X
    m = n * (n + 1) // 2
    batch = g_c.numel() // m
    get_mps_lib().sym_to_upper_bwd_f32(
        g_c, grad_X, n, int(preserve_norm), int(upper), threads=(n, n, batch)
    )
    return grad_X


def vec_to_sym_mps(
    v: torch.Tensor, n: int, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    v_c = v.contiguous()
    X = torch.empty((*v_c.shape[:-1], n, n), dtype=v_c.dtype, device=v_c.device)
    if n == 0 or v_c.numel() == 0:
        return X
    m = n * (n + 1) // 2
    batch = v_c.numel() // m
    get_mps_lib().vec_to_sym_f32(
        v_c, X, n, int(preserve_norm), int(upper), threads=(n, n, batch)
    )
    return X


def vec_to_sym_bwd_mps(
    grad_X: torch.Tensor, preserve_norm: bool, upper: bool
) -> torch.Tensor:
    g_c = grad_X.contiguous()
    n = g_c.shape[-1]
    m = n * (n + 1) // 2
    grad_v = torch.empty((*g_c.shape[:-2], m), dtype=g_c.dtype, device=g_c.device)
    if n == 0 or g_c.numel() == 0:
        return grad_v
    batch = g_c.numel() // (n * n)
    get_mps_lib().vec_to_sym_bwd_f32(
        g_c, grad_v, n, int(preserve_norm), int(upper), threads=(n, n, batch)
    )
    return grad_v
