// Copyright (c) 2026 SPD Learn Developers
// SPDX-License-Identifier: BSD-3-Clause
//
// Fused CPU kernels for cancellation-free Loewner matrices (Congedo, Bhatia &
// Bouchard, TMLR 12/2026, Appendix E.1; ChainRulesSPD.jl), fused phi/psi
// Hadamard pullbacks (Propositions 2 & 3), and low-overhead small-matrix
// Cholesky (avoiding PyTorch's OpenMP dispatch penalty on small inputs).
//
// Uses minimal surgical ATen headers (<ATen/core/Tensor.h> + <ATen/Parallel.h>)
// instead of <torch/extension.h> (~24x faster cold JIT compile), stack buffers
// eliminating per-task heap allocations, adaptive OpenMP grain sizing, and
// contiguous row-major SIMD fast paths for all 5 spectral operators.

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#define SPD_OPS_SIMD _Pragma("omp simd")
#else
#define SPD_OPS_SIMD
#endif

namespace spd_ops {

// Op codes shared with Python dispatcher:
// 0 = EXP, 1 = LOG, 2 = SQRT, 3 = INV_SQRT, 4 = POWER
constexpr int OP_EXP = 0;
constexpr int OP_LOG = 1;
constexpr int OP_SQRT = 2;
constexpr int OP_INV_SQRT = 3;
constexpr int OP_POWER = 4;

// Zero-malloc stack buffer for typical SPD matrix dimensions (n <= N_STACK),
// falling back to std::vector only when n > N_STACK.
template <typename T, int64_t N_STACK>
struct SmallBuf {
  T stack_data[N_STACK];
  std::vector<T> heap_data;
  T* ptr;

  explicit SmallBuf(int64_t n) {
    if (n <= N_STACK) {
      ptr = stack_data;
    } else {
      heap_data.resize(static_cast<size_t>(n));
      ptr = heap_data.data();
    }
  }
  T* data() noexcept { return ptr; }
  T& operator[](int64_t i) noexcept { return ptr[i]; }
  const T& operator[](int64_t i) const noexcept { return ptr[i]; }
};

// Adaptive OpenMP grain sizing: prevents waking 32-160 threads on tiny batches
// where OpenMP barrier latency (~50-80us) vastly exceeds compute (~5us).
inline int64_t calc_grain_size(int64_t n, int64_t flops_per_elem = 8) {
  const int64_t work_per_item = std::max<int64_t>(1, n * n * flops_per_elem);
  return std::max<int64_t>(1, 32768 / work_per_item);
}

template <typename Fn>
inline void parallel_batch(int64_t batch, int64_t n, int64_t flops_per_elem, Fn&& work) {
  const int64_t grain = calc_grain_size(n, flops_per_elem);
  if (batch <= grain) {
    work(0, batch);
  } else {
    at::parallel_for(0, batch, grain, work);
  }
}

template <typename scalar_t, int OP>
inline scalar_t divided_diff_scalar(
    scalar_t a,
    scalar_t b,
    scalar_t fa_c,
    scalar_t fb_c,
    scalar_t p,
    bool has_thresh,
    scalar_t thresh) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::numeric_limits<scalar_t>::quiet_NaN();
  }
  const bool a_ge_b = a >= b;
  const scalar_t hi = a_ge_b ? a : b;
  const scalar_t lo = a_ge_b ? b : a;

  if constexpr (OP == OP_EXP) {
    const scalar_t d = lo - hi;  // <= 0
    const scalar_t exp_hi = a_ge_b ? fa_c : fb_c;
    return (d == scalar_t(0)) ? exp_hi : exp_hi * (std::expm1(d) / d);
  }

  if (has_thresh && hi <= thresh) {
    return scalar_t(0);
  }

  const scalar_t hi_c = (has_thresh && hi < thresh) ? thresh : hi;
  const scalar_t lo_c = (has_thresh && lo < thresh) ? thresh : lo;
  const scalar_t diff = hi - lo;
  const scalar_t diff_c = hi_c - lo_c;

  if constexpr (OP == OP_SQRT) {
    const scalar_t rt_hi = a_ge_b ? fa_c : fb_c;
    const scalar_t rt_lo = a_ge_b ? fb_c : fa_c;
    const scalar_t base = scalar_t(1) / (rt_hi + rt_lo);
    if (!has_thresh || lo > thresh) {
      return base;
    }
    return base * (diff_c / diff);
  } else if constexpr (OP == OP_INV_SQRT) {
    // fa_c, fb_c hold sqrt(clamp(a)), sqrt(clamp(b)) for INV_SQRT
    const scalar_t rt_hi = a_ge_b ? fa_c : fb_c;
    const scalar_t rt_lo = a_ge_b ? fb_c : fa_c;
    const scalar_t base = scalar_t(-1) / (rt_hi * rt_lo * (rt_hi + rt_lo));
    if (!has_thresh || lo > thresh) {
      return base;
    }
    return base * (diff_c / diff);
  } else if constexpr (OP == OP_LOG) {
    if (diff == scalar_t(0)) {
      return scalar_t(1) / hi_c;
    }
    const scalar_t w = diff_c / lo_c;
    if (std::isfinite(w)) {
      return std::log1p(w) / diff;
    }
    const scalar_t lhi = a_ge_b ? fa_c : fb_c;
    const scalar_t llo = a_ge_b ? fb_c : fa_c;
    return (lhi - llo) / diff;
  } else {
    // OP_POWER
    if (p == scalar_t(0)) {
      return scalar_t(0);
    }
    if (diff == scalar_t(0)) {
      return p * std::pow(hi_c, p - scalar_t(1));
    }
    const scalar_t lo_pow = a_ge_b ? fb_c : fa_c;
    const scalar_t hi_pow = a_ge_b ? fa_c : fb_c;
    const scalar_t w = diff_c / lo_c;
    if (std::isfinite(w)) {
      const scalar_t val = (lo_pow * std::expm1(p * std::log1p(w))) / diff;
      if (std::isfinite(val)) {
        return val;
      }
    }
    return (hi_pow - lo_pow) / diff;
  }
}

// Branchless SIMD-friendly divided difference for clean spectra
// (finite, strictly above threshold, non-overflowing ratio).
template <typename scalar_t, int OP>
inline scalar_t divided_diff_clean_fast(
    scalar_t a,
    scalar_t b,
    scalar_t fa,
    scalar_t fb,
    scalar_t p) {
  const bool a_ge_b = a >= b;
  const scalar_t hi = a_ge_b ? a : b;
  const scalar_t lo = a_ge_b ? b : a;
  if constexpr (OP == OP_SQRT) {
    return scalar_t(1) / (fa + fb);
  } else if constexpr (OP == OP_INV_SQRT) {
    return scalar_t(-1) / ((fa * fb) * (fa + fb));
  } else if constexpr (OP == OP_EXP) {
    const scalar_t d = lo - hi;
    const scalar_t exp_hi = a_ge_b ? fa : fb;
    return (d == scalar_t(0)) ? exp_hi : exp_hi * (std::expm1(d) / d);
  } else if constexpr (OP == OP_LOG) {
    const scalar_t diff = hi - lo;
    return (diff == scalar_t(0)) ? (scalar_t(1) / hi) : (std::log1p(diff / lo) / diff);
  } else {
    const scalar_t diff = hi - lo;
    const scalar_t lo_pow = a_ge_b ? fb : fa;
    return (p == scalar_t(0))
        ? scalar_t(0)
        : ((diff == scalar_t(0))
               ? (p * std::pow(hi, p - scalar_t(1)))
               : ((lo_pow * std::expm1(p * std::log1p(diff / lo))) / diff));
  }
}

template <typename Fn>
inline void dispatch_op(int op, Fn&& fn) {
  switch (op) {
    case OP_EXP: fn(std::integral_constant<int, OP_EXP>{}); break;
    case OP_LOG: fn(std::integral_constant<int, OP_LOG>{}); break;
    case OP_SQRT: fn(std::integral_constant<int, OP_SQRT>{}); break;
    case OP_INV_SQRT: fn(std::integral_constant<int, OP_INV_SQRT>{}); break;
    default: fn(std::integral_constant<int, OP_POWER>{}); break;
  }
}

struct SpectrumFlags {
  bool need_clamp;
  bool fast_clean;
};

// Single O(n) precompute + spectrum safety classification pass.
template <typename scalar_t>
inline SpectrumFlags precompute_and_classify_1d(
    int op,
    const scalar_t* s_ptr,
    scalar_t* f_buf,
    int64_t n,
    scalar_t p,
    bool has_thresh,
    scalar_t thresh) {
  bool need_clamp = false;
  bool all_finite = true;
  scalar_t min_s = std::numeric_limits<scalar_t>::max();
  scalar_t max_s = std::numeric_limits<scalar_t>::lowest();

  for (int64_t i = 0; i < n; ++i) {
    const scalar_t x = s_ptr[i];
    if (!std::isfinite(x)) {
      all_finite = false;
    } else {
      if (x < min_s) min_s = x;
      if (x > max_s) max_s = x;
    }
    if (has_thresh && !(x > thresh)) {
      need_clamp = true;
    }
    if (op == OP_EXP) {
      f_buf[i] = std::exp(x);
    } else {
      const scalar_t xc = (has_thresh && x < thresh) ? thresh : x;
      if (op == OP_LOG) {
        f_buf[i] = std::log(xc);
      } else if (op == OP_SQRT || op == OP_INV_SQRT) {
        f_buf[i] = std::sqrt(xc);
      } else {
        f_buf[i] = std::pow(xc, p);
      }
    }
  }

  bool fast_clean = all_finite && !need_clamp;
  if (fast_clean && n > 0) {
    constexpr scalar_t kMaxExpSpan = std::is_same_v<scalar_t, float> ? scalar_t(80) : scalar_t(700);
    constexpr scalar_t kMaxRatio = std::is_same_v<scalar_t, float> ? scalar_t(1e18f) : scalar_t(1e150);
    if (op == OP_EXP) {
      fast_clean = (max_s - min_s) < kMaxExpSpan && std::isfinite(std::exp(max_s));
    } else {
      fast_clean = (min_s > scalar_t(0)) && ((max_s / min_s) < kMaxRatio);
      if (fast_clean && op == OP_POWER && !std::isfinite( p )) {
        fast_clean = false;
      }
      if (fast_clean && op == OP_POWER) {
        for (int64_t i = 0; i < n; ++i) {
          if (!std::isfinite(f_buf[i]) || f_buf[i] == scalar_t(0)) {
            fast_clean = false;
            break;
          }
        }
      }
    }
  }
  return {need_clamp, fast_clean};
}

at::Tensor loewner_matrix_cpu(
    const at::Tensor& s,
    int64_t op,
    const at::Tensor& exponent,
    bool has_thresh,
    double thresh_val) {
  TORCH_CHECK(s.device().is_cpu(), "loewner_matrix_cpu expects CPU tensor");
  const auto s_contig = s.contiguous();
  const int64_t n = s_contig.size(-1);
  auto out_sizes = s_contig.sizes().vec();
  out_sizes.push_back(n);
  auto K = at::empty(out_sizes, s_contig.options());
  if (n == 0 || s_contig.numel() == 0) {
    return K;
  }
  const int64_t batch = s_contig.numel() / n;

  const auto exp_contig = exponent.contiguous();
  const bool per_batch_exp = (op == OP_POWER) && (exp_contig.numel() == batch);

  AT_DISPATCH_FLOATING_TYPES(s_contig.scalar_type(), "loewner_matrix_cpu", [&] {
    const scalar_t* s_data = s_contig.data_ptr<scalar_t>();
    scalar_t* k_data = K.data_ptr<scalar_t>();
    const scalar_t* p_data = (op == OP_POWER) ? exp_contig.data_ptr<scalar_t>() : nullptr;
    const scalar_t thresh = static_cast<scalar_t>(thresh_val);

    parallel_batch(batch, n, 10, [&](int64_t b_start, int64_t b_end) {
      SmallBuf<scalar_t, 128> f_buf(n);
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* sb = s_data + b * n;
        scalar_t* kb = k_data + b * n * n;
        const scalar_t p = (op == OP_POWER) ? (per_batch_exp ? p_data[b] : p_data[0]) : scalar_t(0);

        const auto flags = precompute_and_classify_1d<scalar_t>(
            static_cast<int>(op), sb, f_buf.data(), n, p, has_thresh, thresh);
        const scalar_t* fb = f_buf.data();

        dispatch_op(static_cast<int>(op), [&](auto op_tag) {
          constexpr int OP = decltype(op_tag)::value;
          if (flags.fast_clean) {
            if constexpr (OP == OP_SQRT) {
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t fi = fb[i];
                scalar_t* row = kb + i * n;
                SPD_OPS_SIMD
                for (int64_t j = 0; j < n; ++j) {
                  row[j] = scalar_t(1) / (fi + fb[j]);
                }
              }
              return;
            } else if constexpr (OP == OP_INV_SQRT) {
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t fi = fb[i];
                scalar_t* row = kb + i * n;
                SPD_OPS_SIMD
                for (int64_t j = 0; j < n; ++j) {
                  const scalar_t fj = fb[j];
                  row[j] = scalar_t(-1) / ((fi * fj) * (fi + fj));
                }
              }
              return;
            } else {
              // Contiguous upper-row SIMD pass (j = i+1..n-1) + separate mirror pass:
              // halves transcendental calls (log1p/expm1/pow) and guarantees bitwise symmetry.
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t si = sb[i];
                const scalar_t fi = fb[i];
                kb[i * n + i] = divided_diff_clean_fast<scalar_t, OP>(si, si, fi, fi, p);
                scalar_t* row = kb + i * n;
                SPD_OPS_SIMD
                for (int64_t j = i + 1; j < n; ++j) {
                  row[j] = divided_diff_clean_fast<scalar_t, OP>(si, sb[j], fi, fb[j], p);
                }
              }
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t* row = kb + i * n;
                for (int64_t j = i + 1; j < n; ++j) {
                  kb[j * n + i] = row[j];
                }
              }
              return;
            }
          }

          for (int64_t i = 0; i < n; ++i) {
            const scalar_t si = sb[i];
            const scalar_t fi = fb[i];
            kb[i * n + i] = divided_diff_scalar<scalar_t, OP>(
                si, si, fi, fi, p, flags.need_clamp, thresh);
            for (int64_t j = i + 1; j < n; ++j) {
              const scalar_t kij = divided_diff_scalar<scalar_t, OP>(
                  si, sb[j], fi, fb[j], p, flags.need_clamp, thresh);
              kb[i * n + j] = kij;
              kb[j * n + i] = kij;
            }
          }
        });
      }
    });
  });

  return K;
}

// Fused Proposition 2 Hadamard step:
// Computes KJ = K * J and ZJ = Z * J without materializing K or Z.
std::tuple<at::Tensor, at::Tensor> loewner_phi_hadamard_cpu(
    const at::Tensor& lam,
    const at::Tensor& f_lam,
    const at::Tensor& J,
    int64_t op,
    const at::Tensor& exponent,
    bool has_thresh,
    double thresh_val,
    bool need_Q,
    bool need_P) {
  TORCH_CHECK(lam.device().is_cpu(), "loewner_phi_hadamard_cpu expects CPU tensors");
  const auto lam_c = lam.contiguous();
  const auto flam_c = f_lam.contiguous();
  const auto J_c = J.contiguous();
  const int64_t n = lam_c.size(-1);
  auto KJ = need_Q ? at::empty_like(J_c) : at::empty({0}, J_c.options());
  auto ZJ = need_P ? at::empty_like(J_c) : at::empty({0}, J_c.options());
  if (n == 0 || lam_c.numel() == 0) {
    return std::make_tuple(KJ, ZJ);
  }
  const int64_t batch = lam_c.numel() / n;

  const auto exp_c = exponent.contiguous();
  const bool per_batch_exp = (op == OP_POWER) && (exp_c.numel() == batch);

  AT_DISPATCH_FLOATING_TYPES(lam_c.scalar_type(), "loewner_phi_hadamard_cpu", [&] {
    const scalar_t* lam_data = lam_c.data_ptr<scalar_t>();
    const scalar_t* flam_data = flam_c.data_ptr<scalar_t>();
    const scalar_t* J_data = J_c.data_ptr<scalar_t>();
    scalar_t* kj_data = need_Q ? KJ.data_ptr<scalar_t>() : nullptr;
    scalar_t* zj_data = need_P ? ZJ.data_ptr<scalar_t>() : nullptr;
    const scalar_t* p_data = (op == OP_POWER) ? exp_c.data_ptr<scalar_t>() : nullptr;
    const scalar_t thresh = static_cast<scalar_t>(thresh_val);

    parallel_batch(batch, n, 12, [&](int64_t b_start, int64_t b_end) {
      SmallBuf<scalar_t, 128> f_buf(n);
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* lb = lam_data + b * n;
        const scalar_t* fb = flam_data + b * n;
        const scalar_t* jb = J_data + b * n * n;
        scalar_t* kjb = need_Q ? (kj_data + b * n * n) : nullptr;
        scalar_t* zjb = need_P ? (zj_data + b * n * n) : nullptr;
        const scalar_t p = (op == OP_POWER) ? (per_batch_exp ? p_data[b] : p_data[0]) : scalar_t(0);

        bool need_clamp = false;
        bool all_finite = true;
        scalar_t min_l = std::numeric_limits<scalar_t>::max();
        scalar_t max_l = std::numeric_limits<scalar_t>::lowest();
        for (int64_t i = 0; i < n; ++i) {
          const scalar_t x = lb[i];
          if (!std::isfinite(x) || !std::isfinite(fb[i])) {
            all_finite = false;
          } else {
            if (x < min_l) min_l = x;
            if (x > max_l) max_l = x;
          }
          if (has_thresh && !(x > thresh)) {
            need_clamp = true;
          }
          if (op == OP_INV_SQRT) {
            const scalar_t xc = (has_thresh && x < thresh) ? thresh : x;
            f_buf[i] = std::sqrt(xc);
          }
        }
        const scalar_t* f_pre = (op == OP_INV_SQRT) ? f_buf.data() : fb;

        constexpr scalar_t kMaxExpSpan = std::is_same_v<scalar_t, float> ? scalar_t(80) : scalar_t(700);
        constexpr scalar_t kMaxRatio = std::is_same_v<scalar_t, float> ? scalar_t(1e18f) : scalar_t(1e150);
        bool fast_clean = all_finite && !need_clamp && (n > 0);
        if (fast_clean) {
          if (op == OP_EXP) {
            fast_clean = (max_l - min_l) < kMaxExpSpan;
          } else {
            fast_clean = (min_l > scalar_t(0)) && ((max_l / min_l) < kMaxRatio);
            if (fast_clean && op == OP_POWER) {
              for (int64_t i = 0; i < n; ++i) {
                if (fb[i] == scalar_t(0)) {
                  fast_clean = false;
                  break;
                }
              }
            }
          }
        }

        dispatch_op(static_cast<int>(op), [&](auto op_tag) {
          constexpr int OP = decltype(op_tag)::value;
          if (fast_clean) {
            // Contiguous SIMD upper-triangle row computation (no strided scatter inside loop)
            for (int64_t i = 0; i < n; ++i) {
              const scalar_t li = lb[i];
              const scalar_t fi = fb[i];
              const scalar_t fpi = f_pre[i];
              const scalar_t* jrow = jb + i * n;
              scalar_t* kjrow = need_Q ? (kjb + i * n) : nullptr;
              scalar_t* zjrow = need_P ? (zjb + i * n) : nullptr;

              SPD_OPS_SIMD
              for (int64_t j = i; j < n; ++j) {
                const scalar_t lj = lb[j];
                const scalar_t fj = fb[j];
                const scalar_t kij = divided_diff_clean_fast<scalar_t, OP>(
                    li, lj, fpi, f_pre[j], p);
                const scalar_t jij = jrow[j];
                if (need_Q) {
                  kjrow[j] = kij * jij;
                }
                if (need_P) {
                  const scalar_t zij = (OP == OP_SQRT)
                      ? (fi * fj * kij)
                      : (scalar_t(0.5) * ((fi + fj) - (li + lj) * kij));
                  zjrow[j] = zij * jij;
                }
              }
            }
            // Mirror upper triangle to lower triangle for exact bitwise symmetry
            if (need_Q) {
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t* kjrow = kjb + i * n;
                for (int64_t j = i + 1; j < n; ++j) {
                  kjb[j * n + i] = kjrow[j];
                }
              }
            }
            if (need_P) {
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t* zjrow = zjb + i * n;
                for (int64_t j = i + 1; j < n; ++j) {
                  zjb[j * n + i] = zjrow[j];
                }
              }
            }
            return;
          }

          for (int64_t i = 0; i < n; ++i) {
            const scalar_t li = lb[i];
            const scalar_t fi = fb[i];
            const scalar_t fpi = f_pre[i];
            for (int64_t j = i; j < n; ++j) {
              const scalar_t lj = lb[j];
              const scalar_t fj = fb[j];
              const scalar_t kij = divided_diff_scalar<scalar_t, OP>(
                  li, lj, fpi, f_pre[j], p, need_clamp, thresh);
              const scalar_t jij = jb[i * n + j];

              if (need_Q) {
                const scalar_t vq = kij * jij;
                kjb[i * n + j] = vq;
                kjb[j * n + i] = vq;
              }
              if (need_P) {
                scalar_t zij;
                if constexpr (OP == OP_SQRT) {
                  if (!need_clamp || (li > thresh && lj > thresh)) {
                    zij = fi * fj * kij;
                  } else {
                    zij = scalar_t(0.5) * ((fi + fj) - (li + lj) * kij);
                  }
                } else {
                  zij = scalar_t(0.5) * ((fi + fj) - (li + lj) * kij);
                }
                const scalar_t vp = zij * jij;
                zjb[i * n + j] = vp;
                zjb[j * n + i] = vp;
              }
            }
          }
        });
      }
    });
  });

  return std::make_tuple(KJ, ZJ);
}

// Fused Proposition 3 Hadamard step:
// Computes symmetric H = K * sym(J) and symmetric W in one pass.
std::tuple<at::Tensor, at::Tensor> loewner_psi_hadamard_cpu(
    const at::Tensor& lam,
    const at::Tensor& f_lam,
    const at::Tensor& J,
    int64_t op,
    const at::Tensor& exponent,
    bool has_thresh,
    double thresh_val,
    bool need_Q,
    bool need_P) {
  TORCH_CHECK(lam.device().is_cpu(), "loewner_psi_hadamard_cpu expects CPU tensors");
  const auto lam_c = lam.contiguous();
  const auto flam_c = f_lam.contiguous();
  const auto J_c = J.contiguous();
  const int64_t n = lam_c.size(-1);
  auto H = need_Q ? at::empty_like(J_c) : at::empty({0}, J_c.options());
  auto W = need_P ? at::empty_like(J_c) : at::empty({0}, J_c.options());
  if (n == 0 || lam_c.numel() == 0) {
    return std::make_tuple(H, W);
  }
  const int64_t batch = lam_c.numel() / n;

  const auto exp_c = exponent.contiguous();
  const bool per_batch_exp = (op == OP_POWER) && (exp_c.numel() == batch);

  AT_DISPATCH_FLOATING_TYPES(lam_c.scalar_type(), "loewner_psi_hadamard_cpu", [&] {
    const scalar_t* lam_data = lam_c.data_ptr<scalar_t>();
    const scalar_t* flam_data = flam_c.data_ptr<scalar_t>();
    const scalar_t* J_data = J_c.data_ptr<scalar_t>();
    scalar_t* h_data = need_Q ? H.data_ptr<scalar_t>() : nullptr;
    scalar_t* w_data = need_P ? W.data_ptr<scalar_t>() : nullptr;
    const scalar_t* p_data = (op == OP_POWER) ? exp_c.data_ptr<scalar_t>() : nullptr;
    const scalar_t thresh = static_cast<scalar_t>(thresh_val);

    parallel_batch(batch, n, 12, [&](int64_t b_start, int64_t b_end) {
      SmallBuf<scalar_t, 128> f_buf(n);
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* lb = lam_data + b * n;
        const scalar_t* fb = flam_data + b * n;
        const scalar_t* jb = J_data + b * n * n;
        scalar_t* hb = need_Q ? (h_data + b * n * n) : nullptr;
        scalar_t* wb = need_P ? (w_data + b * n * n) : nullptr;
        const scalar_t p = (op == OP_POWER) ? (per_batch_exp ? p_data[b] : p_data[0]) : scalar_t(0);

        bool need_clamp = false;
        for (int64_t i = 0; i < n; ++i) {
          const scalar_t x = lb[i];
          if (has_thresh && !(x > thresh)) {
            need_clamp = true;
          }
          if (op == OP_INV_SQRT) {
            const scalar_t xc = (has_thresh && x < thresh) ? thresh : x;
            f_buf[i] = std::sqrt(xc);
          }
        }
        const scalar_t* f_pre = (op == OP_INV_SQRT) ? f_buf.data() : fb;

        dispatch_op(static_cast<int>(op), [&](auto op_tag) {
          constexpr int OP = decltype(op_tag)::value;
          for (int64_t i = 0; i < n; ++i) {
            const scalar_t li = lb[i];
            const scalar_t fi = fb[i];
            const scalar_t fpi = f_pre[i];
            for (int64_t j = i; j < n; ++j) {
              const scalar_t lj = lb[j];
              const scalar_t fj = fb[j];
              const scalar_t kij = divided_diff_scalar<scalar_t, OP>(
                  li, lj, fpi, f_pre[j], p, need_clamp, thresh);
              const scalar_t jij = jb[i * n + j];
              const scalar_t jji = jb[j * n + i];
              const scalar_t jsym = scalar_t(0.5) * (jij + jji);
              const scalar_t hij = kij * jsym;

              if (need_Q) {
                hb[i * n + j] = hij;
                hb[j * n + i] = hij;
              }
              if (need_P) {
                const scalar_t wij = scalar_t(0.25) * (jij - jji) * (fj - fi)
                                   - scalar_t(0.5) * hij * (li + lj);
                wb[i * n + j] = wij;
                wb[j * n + i] = wij;
              }
            }
          }
        });
      }
    });
  });

  return std::make_tuple(H, W);
}

// Fast unblocked Cholesky + congruence reduction for small CPU matrices.
at::Tensor small_cholesky_cpu(const at::Tensor& P) {
  TORCH_CHECK(P.device().is_cpu(), "small_cholesky_cpu expects CPU tensor");
  const auto P_c = P.contiguous();
  const int64_t n = P_c.size(-1);
  auto L = at::zeros_like(P_c);
  if (n == 0 || P_c.numel() == 0) {
    return L;
  }
  const int64_t batch = P_c.numel() / (n * n);

  AT_DISPATCH_FLOATING_TYPES(P_c.scalar_type(), "small_cholesky_cpu", [&] {
    const scalar_t* p_data = P_c.data_ptr<scalar_t>();
    scalar_t* l_data = L.data_ptr<scalar_t>();

    parallel_batch(batch, n, std::max<int64_t>(4, n), [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* pb = p_data + b * n * n;
        scalar_t* lb = l_data + b * n * n;
        for (int64_t i = 0; i < n; ++i) {
          for (int64_t j = 0; j <= i; ++j) {
            scalar_t sum = pb[i * n + j];
            for (int64_t k = 0; k < j; ++k) {
              sum -= lb[i * n + k] * lb[j * n + k];
            }
            if (i == j) {
              TORCH_CHECK(sum > scalar_t(0), "Matrix is not positive definite in small_cholesky_cpu");
              lb[i * n + i] = std::sqrt(sum);
            } else {
              lb[i * n + j] = sum / lb[j * n + j];
            }
          }
        }
      }
    });
  });

  return L;
}

// Fused L = chol(P), X = L^{-1} Q, C = sym(X L^{-T}) in one unblocked pass.
std::tuple<at::Tensor, at::Tensor> small_gevd_reduce_cpu(
    const at::Tensor& P,
    const at::Tensor& Q) {
  TORCH_CHECK(P.device().is_cpu() && Q.device().is_cpu(), "small_gevd_reduce_cpu expects CPU tensors");
  const auto P_c = P.contiguous();
  const auto Q_c = Q.contiguous();
  const int64_t n = P_c.size(-1);
  auto L = at::zeros_like(P_c);
  auto C = at::empty_like(Q_c);
  if (n == 0 || P_c.numel() == 0) {
    return std::make_tuple(L, C);
  }
  const int64_t batch = P_c.numel() / (n * n);

  AT_DISPATCH_FLOATING_TYPES(P_c.scalar_type(), "small_gevd_reduce_cpu", [&] {
    const scalar_t* p_data = P_c.data_ptr<scalar_t>();
    const scalar_t* q_data = Q_c.data_ptr<scalar_t>();
    scalar_t* l_data = L.data_ptr<scalar_t>();
    scalar_t* c_data = C.data_ptr<scalar_t>();

    parallel_batch(batch, n, std::max<int64_t>(8, 2 * n), [&](int64_t b_start, int64_t b_end) {
      SmallBuf<scalar_t, 4096> x_buf(n * n);
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* pb = p_data + b * n * n;
        const scalar_t* qb = q_data + b * n * n;
        scalar_t* lb = l_data + b * n * n;
        scalar_t* cb = c_data + b * n * n;

        // 1. Cholesky P = L L^T
        for (int64_t i = 0; i < n; ++i) {
          for (int64_t j = 0; j <= i; ++j) {
            scalar_t sum = pb[i * n + j];
            for (int64_t k = 0; k < j; ++k) {
              sum -= lb[i * n + k] * lb[j * n + k];
            }
            if (i == j) {
              TORCH_CHECK(sum > scalar_t(0), "Matrix is not positive definite in small_gevd_reduce_cpu");
              lb[i * n + i] = std::sqrt(sum);
            } else {
              lb[i * n + j] = sum / lb[j * n + j];
            }
          }
        }

        // 2. Forward substitution: L X = Q (row-major, inner j loop contiguous)
        for (int64_t i = 0; i < n; ++i) {
          const scalar_t inv_diag = scalar_t(1) / lb[i * n + i];
          scalar_t* xrow = x_buf.data() + i * n;
          const scalar_t* qrow = qb + i * n;
          SPD_OPS_SIMD
          for (int64_t j = 0; j < n; ++j) {
            xrow[j] = qrow[j];
          }
          for (int64_t k = 0; k < i; ++k) {
            const scalar_t lik = lb[i * n + k];
            const scalar_t* xkrow = x_buf.data() + k * n;
            SPD_OPS_SIMD
            for (int64_t j = 0; j < n; ++j) {
              xrow[j] -= lik * xkrow[j];
            }
          }
          SPD_OPS_SIMD
          for (int64_t j = 0; j < n; ++j) {
            xrow[j] *= inv_diag;
          }
        }

        // 3. Right solve C L^T = X, then symmetrize C.
        for (int64_t i = 0; i < n; ++i) {
          for (int64_t j = 0; j < n; ++j) {
            scalar_t sum = x_buf[i * n + j];
            for (int64_t k = 0; k < j; ++k) {
              sum -= cb[i * n + k] * lb[j * n + k];
            }
            cb[i * n + j] = sum / lb[j * n + j];
          }
        }
        for (int64_t i = 0; i < n; ++i) {
          for (int64_t j = i + 1; j < n; ++j) {
            const scalar_t sym_v = scalar_t(0.5) * (cb[i * n + j] + cb[j * n + i]);
            cb[i * n + j] = sym_v;
            cb[j * n + i] = sym_v;
          }
        }
      }
    });
  });

  return std::make_tuple(L, C);
}

// Unblocked backward substitution B = L^{-T} U (L lower triangular).
at::Tensor small_solve_lt_cpu(const at::Tensor& L, const at::Tensor& U) {
  TORCH_CHECK(L.device().is_cpu() && U.device().is_cpu(), "small_solve_lt_cpu expects CPU tensors");
  const auto L_c = L.contiguous();
  const auto U_c = U.contiguous();
  const int64_t n = L_c.size(-1);
  auto B = at::empty_like(U_c);
  if (n == 0 || L_c.numel() == 0) {
    return B;
  }
  const int64_t batch = L_c.numel() / (n * n);

  AT_DISPATCH_FLOATING_TYPES(L_c.scalar_type(), "small_solve_lt_cpu", [&] {
    const scalar_t* l_data = L_c.data_ptr<scalar_t>();
    const scalar_t* u_data = U_c.data_ptr<scalar_t>();
    scalar_t* b_data = B.data_ptr<scalar_t>();

    parallel_batch(batch, n, std::max<int64_t>(4, n), [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* lb = l_data + b * n * n;
        const scalar_t* ub = u_data + b * n * n;
        scalar_t* bb = b_data + b * n * n;

        // Solve L^T B = U from i = n-1 down to 0 (contiguous inner j loop)
        for (int64_t i = n - 1; i >= 0; --i) {
          const scalar_t inv_diag = scalar_t(1) / lb[i * n + i];
          scalar_t* brow = bb + i * n;
          const scalar_t* urow = ub + i * n;
          SPD_OPS_SIMD
          for (int64_t j = 0; j < n; ++j) {
            brow[j] = urow[j];
          }
          for (int64_t k = i + 1; k < n; ++k) {
            const scalar_t lki = lb[k * n + i];
            const scalar_t* bkrow = bb + k * n;
            SPD_OPS_SIMD
            for (int64_t j = 0; j < n; ++j) {
              brow[j] -= lki * bkrow[j];
            }
          }
          SPD_OPS_SIMD
          for (int64_t j = 0; j < n; ++j) {
            brow[j] *= inv_diag;
          }
        }
      }
    });
  });

  return B;
}

// Generic Loewner matrix with pairwise eps^{1/3} cutoff (ReEig, softplus, etc.)
at::Tensor loewner_generic_cpu(
    const at::Tensor& s,
    const at::Tensor& s_mod,
    const at::Tensor& s_deriv,
    double eps_val) {
  TORCH_CHECK(s.device().is_cpu(), "loewner_generic_cpu expects CPU tensors");
  const auto s_c = s.contiguous();
  const auto f_c = s_mod.contiguous();
  const auto df_c = s_deriv.contiguous();
  const int64_t n = s_c.size(-1);
  auto out_sizes = s_c.sizes().vec();
  out_sizes.push_back(n);
  auto K = at::empty(out_sizes, s_c.options());
  if (n == 0 || s_c.numel() == 0) {
    return K;
  }
  const int64_t batch = s_c.numel() / n;

  AT_DISPATCH_FLOATING_TYPES(s_c.scalar_type(), "loewner_generic_cpu", [&] {
    const scalar_t* s_data = s_c.data_ptr<scalar_t>();
    const scalar_t* f_data = f_c.data_ptr<scalar_t>();
    const scalar_t* df_data = df_c.data_ptr<scalar_t>();
    scalar_t* k_data = K.data_ptr<scalar_t>();
    const scalar_t eps = static_cast<scalar_t>(eps_val);

    parallel_batch(batch, n, 6, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* sb = s_data + b * n;
        const scalar_t* fb = f_data + b * n;
        const scalar_t* dfb = df_data + b * n;
        scalar_t* kb = k_data + b * n * n;
        for (int64_t i = 0; i < n; ++i) {
          const scalar_t si = sb[i];
          const scalar_t fi = fb[i];
          const scalar_t dfi = dfb[i];
          const scalar_t asi = std::abs(si);
          kb[i * n + i] = dfi;
          scalar_t* row = kb + i * n;
          SPD_OPS_SIMD
          for (int64_t j = i + 1; j < n; ++j) {
            const scalar_t sj = sb[j];
            const scalar_t den = si - sj;
            const scalar_t tol = eps * std::max(asi, std::abs(sj));
            row[j] = (std::abs(den) <= tol)
                ? scalar_t(0.5) * (dfi + dfb[j])
                : (fi - fb[j]) / den;
          }
        }
        for (int64_t i = 0; i < n; ++i) {
          const scalar_t* row = kb + i * n;
          for (int64_t j = i + 1; j < n; ++j) {
            kb[j * n + i] = row[j];
          }
        }
      }
    });
  });

  return K;
}

// Fused EVD modeig_backward Hadamard: computes K * G without materializing K.
at::Tensor loewner_hadamard_cpu(
    const at::Tensor& s,
    const at::Tensor& G,
    int64_t op,
    const at::Tensor& exponent,
    bool has_thresh,
    double thresh_val) {
  TORCH_CHECK(s.device().is_cpu(), "loewner_hadamard_cpu expects CPU tensors");
  const auto s_c = s.contiguous();
  const auto G_c = G.contiguous();
  const int64_t n = s_c.size(-1);
  auto out = at::empty_like(G_c);
  if (n == 0 || s_c.numel() == 0) {
    return out;
  }
  const int64_t batch = s_c.numel() / n;
  const auto exp_c = exponent.contiguous();
  const bool per_batch_exp = (op == OP_POWER) && (exp_c.numel() == batch);

  AT_DISPATCH_FLOATING_TYPES(s_c.scalar_type(), "loewner_hadamard_cpu", [&] {
    const scalar_t* s_data = s_c.data_ptr<scalar_t>();
    const scalar_t* g_data = G_c.data_ptr<scalar_t>();
    scalar_t* o_data = out.data_ptr<scalar_t>();
    const scalar_t* p_data = (op == OP_POWER) ? exp_c.data_ptr<scalar_t>() : nullptr;
    const scalar_t thresh = static_cast<scalar_t>(thresh_val);

    parallel_batch(batch, n, 10, [&](int64_t b_start, int64_t b_end) {
      SmallBuf<scalar_t, 128> f_buf(n);
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* sb = s_data + b * n;
        const scalar_t* gb = g_data + b * n * n;
        scalar_t* ob = o_data + b * n * n;
        const scalar_t p = (op == OP_POWER) ? (per_batch_exp ? p_data[b] : p_data[0]) : scalar_t(0);

        const auto flags = precompute_and_classify_1d<scalar_t>(
            static_cast<int>(op), sb, f_buf.data(), n, p, has_thresh, thresh);
        const scalar_t* fb = f_buf.data();

        dispatch_op(static_cast<int>(op), [&](auto op_tag) {
          constexpr int OP = decltype(op_tag)::value;
          if (flags.fast_clean) {
            if constexpr (OP == OP_SQRT) {
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t fi = fb[i];
                const scalar_t* grow = gb + i * n;
                scalar_t* orow = ob + i * n;
                SPD_OPS_SIMD
                for (int64_t j = 0; j < n; ++j) {
                  orow[j] = grow[j] / (fi + fb[j]);
                }
              }
              return;
            } else if constexpr (OP == OP_INV_SQRT) {
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t fi = fb[i];
                const scalar_t* grow = gb + i * n;
                scalar_t* orow = ob + i * n;
                SPD_OPS_SIMD
                for (int64_t j = 0; j < n; ++j) {
                  const scalar_t fj = fb[j];
                  orow[j] = -grow[j] / ((fi * fj) * (fi + fj));
                }
              }
              return;
            } else {
              SmallBuf<scalar_t, 128> krow(n);
              for (int64_t i = 0; i < n; ++i) {
                const scalar_t si = sb[i];
                const scalar_t fi = fb[i];
                ob[i * n + i] = divided_diff_clean_fast<scalar_t, OP>(si, si, fi, fi, p) * gb[i * n + i];
                const scalar_t* grow = gb + i * n;
                scalar_t* orow = ob + i * n;
                scalar_t* kr = krow.data();
                SPD_OPS_SIMD
                for (int64_t j = i + 1; j < n; ++j) {
                  const scalar_t kij = divided_diff_clean_fast<scalar_t, OP>(si, sb[j], fi, fb[j], p);
                  kr[j] = kij;
                  orow[j] = kij * grow[j];
                }
                for (int64_t j = i + 1; j < n; ++j) {
                  ob[j * n + i] = kr[j] * gb[j * n + i];
                }
              }
              return;
            }
          }

          for (int64_t i = 0; i < n; ++i) {
            const scalar_t si = sb[i];
            const scalar_t fi = fb[i];
            ob[i * n + i] = divided_diff_scalar<scalar_t, OP>(
                si, si, fi, fi, p, flags.need_clamp, thresh) * gb[i * n + i];
            for (int64_t j = i + 1; j < n; ++j) {
              const scalar_t kij = divided_diff_scalar<scalar_t, OP>(
                  si, sb[j], fi, fb[j], p, flags.need_clamp, thresh);
              ob[i * n + j] = kij * gb[i * n + j];
              ob[j * n + i] = kij * gb[j * n + i];
            }
          }
        });
      }
    });
  });

  return out;
}

at::Tensor loewner_generic_hadamard_cpu(
    const at::Tensor& s,
    const at::Tensor& s_mod,
    const at::Tensor& s_deriv,
    const at::Tensor& G,
    double eps_val) {
  TORCH_CHECK(s.device().is_cpu(), "loewner_generic_hadamard_cpu expects CPU tensors");
  const auto s_c = s.contiguous();
  const auto f_c = s_mod.contiguous();
  const auto df_c = s_deriv.contiguous();
  const auto G_c = G.contiguous();
  const int64_t n = s_c.size(-1);
  auto out = at::empty_like(G_c);
  if (n == 0 || s_c.numel() == 0) {
    return out;
  }
  const int64_t batch = s_c.numel() / n;

  AT_DISPATCH_FLOATING_TYPES(s_c.scalar_type(), "loewner_generic_hadamard_cpu", [&] {
    const scalar_t* s_data = s_c.data_ptr<scalar_t>();
    const scalar_t* f_data = f_c.data_ptr<scalar_t>();
    const scalar_t* df_data = df_c.data_ptr<scalar_t>();
    const scalar_t* g_data = G_c.data_ptr<scalar_t>();
    scalar_t* o_data = out.data_ptr<scalar_t>();
    const scalar_t eps = static_cast<scalar_t>(eps_val);

    parallel_batch(batch, n, 6, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* sb = s_data + b * n;
        const scalar_t* fb = f_data + b * n;
        const scalar_t* dfb = df_data + b * n;
        const scalar_t* gb = g_data + b * n * n;
        scalar_t* ob = o_data + b * n * n;
        for (int64_t i = 0; i < n; ++i) {
          const scalar_t si = sb[i];
          const scalar_t fi = fb[i];
          const scalar_t dfi = dfb[i];
          const scalar_t asi = std::abs(si);
          const scalar_t* grow = gb + i * n;
          scalar_t* orow = ob + i * n;
          SPD_OPS_SIMD
          for (int64_t j = 0; j < n; ++j) {
            const scalar_t sj = sb[j];
            const scalar_t den = si - sj;
            const scalar_t tol = eps * std::max(asi, std::abs(sj));
            const scalar_t kij = (std::abs(den) <= tol)
                ? scalar_t(0.5) * (dfi + dfb[j])
                : (fi - fb[j]) / den;
            orow[j] = kij * grow[j];
          }
        }
      }
    });
  });

  return out;
}

// Single-pass fused 0.5 * (X + X^T)
at::Tensor ensure_sym_cpu(const at::Tensor& X) {
  TORCH_CHECK(X.device().is_cpu(), "ensure_sym_cpu expects CPU tensor");
  const auto X_c = X.contiguous();
  const int64_t n = X_c.size(-1);
  auto Y = at::empty_like(X_c);
  if (n == 0 || X_c.numel() == 0) {
    return Y;
  }
  const int64_t batch = X_c.numel() / (n * n);

  AT_DISPATCH_FLOATING_TYPES(X_c.scalar_type(), "ensure_sym_cpu", [&] {
    const scalar_t* x_data = X_c.data_ptr<scalar_t>();
    scalar_t* y_data = Y.data_ptr<scalar_t>();
    parallel_batch(batch, n, 2, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* xb = x_data + b * n * n;
        scalar_t* yb = y_data + b * n * n;
        for (int64_t i = 0; i < n; ++i) {
          yb[i * n + i] = xb[i * n + i];
          for (int64_t j = i + 1; j < n; ++j) {
            const scalar_t v = scalar_t(0.5) * (xb[i * n + j] + xb[j * n + i]);
            yb[i * n + j] = v;
            yb[j * n + i] = v;
          }
        }
      }
    });
  });

  return Y;
}

// Zero-index-allocation sym_to_upper and vec_to_sym + exact adjoints
at::Tensor sym_to_upper_cpu(const at::Tensor& X, bool preserve_norm, bool upper) {
  TORCH_CHECK(X.device().is_cpu(), "sym_to_upper_cpu expects CPU tensor");
  const auto X_c = X.contiguous();
  const int64_t n = X_c.size(-1);
  const int64_t m = n * (n + 1) / 2;
  auto out_sizes = X_c.sizes().vec();
  out_sizes.pop_back();
  out_sizes.back() = m;
  auto out = at::empty(out_sizes, X_c.options());
  if (n == 0 || X_c.numel() == 0) {
    return out;
  }
  const int64_t batch = X_c.numel() / (n * n);

  AT_DISPATCH_FLOATING_TYPES(X_c.scalar_type(), "sym_to_upper_cpu", [&] {
    const scalar_t* x_data = X_c.data_ptr<scalar_t>();
    scalar_t* o_data = out.data_ptr<scalar_t>();
    const scalar_t scale = preserve_norm ? static_cast<scalar_t>(std::sqrt(2.0)) : scalar_t(1);
    parallel_batch(batch, n, 2, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* xb = x_data + b * n * n;
        scalar_t* ob = o_data + b * m;
        int64_t k = 0;
        if (upper) {
          for (int64_t i = 0; i < n; ++i) {
            ob[k++] = xb[i * n + i];
            const scalar_t* xrow = xb + i * n;
            SPD_OPS_SIMD
            for (int64_t j = i + 1; j < n; ++j) {
              ob[k + (j - i - 1)] = xrow[j] * scale;
            }
            k += (n - i - 1);
          }
        } else {
          for (int64_t i = 0; i < n; ++i) {
            const scalar_t* xrow = xb + i * n;
            SPD_OPS_SIMD
            for (int64_t j = 0; j < i; ++j) {
              ob[k + j] = xrow[j] * scale;
            }
            k += i;
            ob[k++] = xb[i * n + i];
          }
        }
      }
    });
  });
  return out;
}

at::Tensor sym_to_upper_bwd_cpu(
    const at::Tensor& grad_out, int64_t n, bool preserve_norm, bool upper) {
  TORCH_CHECK(grad_out.device().is_cpu(), "sym_to_upper_bwd_cpu expects CPU tensor");
  const auto g_c = grad_out.contiguous();
  auto out_sizes = g_c.sizes().vec();
  out_sizes.back() = n;
  out_sizes.push_back(n);
  auto grad_X = at::zeros(out_sizes, g_c.options());
  if (n == 0 || g_c.numel() == 0) {
    return grad_X;
  }
  const int64_t m = n * (n + 1) / 2;
  const int64_t batch = g_c.numel() / m;

  AT_DISPATCH_FLOATING_TYPES(g_c.scalar_type(), "sym_to_upper_bwd_cpu", [&] {
    const scalar_t* g_data = g_c.data_ptr<scalar_t>();
    scalar_t* x_data = grad_X.data_ptr<scalar_t>();
    const scalar_t scale = preserve_norm ? static_cast<scalar_t>(std::sqrt(2.0)) : scalar_t(1);
    parallel_batch(batch, n, 2, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* gb = g_data + b * m;
        scalar_t* xb = x_data + b * n * n;
        int64_t k = 0;
        if (upper) {
          for (int64_t i = 0; i < n; ++i) {
            xb[i * n + i] = gb[k++];
            scalar_t* xrow = xb + i * n;
            SPD_OPS_SIMD
            for (int64_t j = i + 1; j < n; ++j) {
              xrow[j] = gb[k + (j - i - 1)] * scale;
            }
            k += (n - i - 1);
          }
        } else {
          for (int64_t i = 0; i < n; ++i) {
            scalar_t* xrow = xb + i * n;
            SPD_OPS_SIMD
            for (int64_t j = 0; j < i; ++j) {
              xrow[j] = gb[k + j] * scale;
            }
            k += i;
            xb[i * n + i] = gb[k++];
          }
        }
      }
    });
  });
  return grad_X;
}

at::Tensor vec_to_sym_cpu(
    const at::Tensor& v, int64_t n, bool preserve_norm, bool upper) {
  TORCH_CHECK(v.device().is_cpu(), "vec_to_sym_cpu expects CPU tensor");
  const auto v_c = v.contiguous();
  auto out_sizes = v_c.sizes().vec();
  out_sizes.back() = n;
  out_sizes.push_back(n);
  auto X = at::empty(out_sizes, v_c.options());
  if (n == 0 || v_c.numel() == 0) {
    return X;
  }
  const int64_t m = n * (n + 1) / 2;
  const int64_t batch = v_c.numel() / m;

  AT_DISPATCH_FLOATING_TYPES(v_c.scalar_type(), "vec_to_sym_cpu", [&] {
    const scalar_t* v_data = v_c.data_ptr<scalar_t>();
    scalar_t* x_data = X.data_ptr<scalar_t>();
    const scalar_t inv_scale = preserve_norm ? static_cast<scalar_t>(1.0 / std::sqrt(2.0)) : scalar_t(1);
    parallel_batch(batch, n, 2, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* vb = v_data + b * m;
        scalar_t* xb = x_data + b * n * n;
        int64_t k = 0;
        if (upper) {
          for (int64_t i = 0; i < n; ++i) {
            xb[i * n + i] = vb[k++];
            for (int64_t j = i + 1; j < n; ++j) {
              const scalar_t val = vb[k++] * inv_scale;
              xb[i * n + j] = val;
              xb[j * n + i] = val;
            }
          }
        } else {
          for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < i; ++j) {
              const scalar_t val = vb[k++] * inv_scale;
              xb[i * n + j] = val;
              xb[j * n + i] = val;
            }
            xb[i * n + i] = vb[k++];
          }
        }
      }
    });
  });
  return X;
}

at::Tensor vec_to_sym_bwd_cpu(const at::Tensor& grad_X, bool preserve_norm, bool upper) {
  TORCH_CHECK(grad_X.device().is_cpu(), "vec_to_sym_bwd_cpu expects CPU tensor");
  const auto g_c = grad_X.contiguous();
  const int64_t n = g_c.size(-1);
  const int64_t m = n * (n + 1) / 2;
  auto out_sizes = g_c.sizes().vec();
  out_sizes.pop_back();
  out_sizes.back() = m;
  auto grad_v = at::empty(out_sizes, g_c.options());
  if (n == 0 || g_c.numel() == 0) {
    return grad_v;
  }
  const int64_t batch = g_c.numel() / (n * n);

  AT_DISPATCH_FLOATING_TYPES(g_c.scalar_type(), "vec_to_sym_bwd_cpu", [&] {
    const scalar_t* g_data = g_c.data_ptr<scalar_t>();
    scalar_t* v_data = grad_v.data_ptr<scalar_t>();
    const scalar_t inv_scale = preserve_norm ? static_cast<scalar_t>(1.0 / std::sqrt(2.0)) : scalar_t(1);
    parallel_batch(batch, n, 2, [&](int64_t b_start, int64_t b_end) {
      for (int64_t b = b_start; b < b_end; ++b) {
        const scalar_t* gb = g_data + b * n * n;
        scalar_t* vb = v_data + b * m;
        int64_t k = 0;
        if (upper) {
          for (int64_t i = 0; i < n; ++i) {
            vb[k++] = gb[i * n + i];
            for (int64_t j = i + 1; j < n; ++j) {
              vb[k++] = (gb[i * n + j] + gb[j * n + i]) * inv_scale;
            }
          }
        } else {
          for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < i; ++j) {
              vb[k++] = (gb[i * n + j] + gb[j * n + i]) * inv_scale;
            }
            vb[k++] = gb[i * n + i];
          }
        }
      }
    });
  });
  return grad_v;
}

}  // namespace spd_ops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("loewner_matrix_cpu", &spd_ops::loewner_matrix_cpu, "Fused Loewner matrix (CPU)");
  m.def("loewner_generic_cpu", &spd_ops::loewner_generic_cpu, "Fused generic Loewner matrix (CPU)");
  m.def("loewner_hadamard_cpu", &spd_ops::loewner_hadamard_cpu, "Fused EVD Loewner*G (CPU)");
  m.def("loewner_generic_hadamard_cpu", &spd_ops::loewner_generic_hadamard_cpu, "Fused generic Loewner*G (CPU)");
  m.def("loewner_phi_hadamard_cpu", &spd_ops::loewner_phi_hadamard_cpu, "Fused phi Loewner+Hadamard (CPU)");
  m.def("loewner_psi_hadamard_cpu", &spd_ops::loewner_psi_hadamard_cpu, "Fused psi Loewner+Hadamard (CPU)");
  m.def("small_cholesky_cpu", &spd_ops::small_cholesky_cpu, "Low-overhead small Cholesky (CPU)");
  m.def("small_gevd_reduce_cpu", &spd_ops::small_gevd_reduce_cpu, "Fused small Cholesky + congruence reduction (CPU)");
  m.def("small_solve_lt_cpu", &spd_ops::small_solve_lt_cpu, "Low-overhead small L^{-T} U solve (CPU)");
  m.def("ensure_sym_cpu", &spd_ops::ensure_sym_cpu, "Fused 0.5*(X+X^T) (CPU)");
  m.def("sym_to_upper_cpu", &spd_ops::sym_to_upper_cpu, "Zero-index sym_to_upper (CPU)");
  m.def("sym_to_upper_bwd_cpu", &spd_ops::sym_to_upper_bwd_cpu, "Zero-index sym_to_upper backward (CPU)");
  m.def("vec_to_sym_cpu", &spd_ops::vec_to_sym_cpu, "Zero-index vec_to_sym (CPU)");
  m.def("vec_to_sym_bwd_cpu", &spd_ops::vec_to_sym_bwd_cpu, "Zero-index vec_to_sym backward (CPU)");
}
