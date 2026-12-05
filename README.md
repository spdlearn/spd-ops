# `spd-ops`

Optional fused **CPU (C++/OpenMP)**, **Apple Silicon GPU (Metal/MPS)**, **NVIDIA/AMD GPU (Triton)**, and **Intel Gaudi HPU (SynapseAI + [`hpu-ops`](https://github.com/bruAristimunha/hpu-ops))** kernels for [`spd_learn`](https://github.com/spdlearn/spd_learn), following the reversible runtime plug-in pattern (`import spd_ops; spd_ops.enable()`).

`spd_learn` stays 100% pure PyTorch. Enabling `spd-ops` accelerates Loewner matrices, fused EVD/GEVD pullbacks, triangular vectorization (`LogEig`/`ExpEig`), Shared-`P` broadcast GEVD, `O(T + S)` Riemannian Self-Attention (`GyroAtt`/`GBWAtt`), and small-matrix CPU Cholesky across all four backends:

The kernels implement the generalized-eigenvalue backpropagation rules of Congedo, Bhatia & Bouchard [[1]](#references): the closed-form pullbacks of the congruence map `φ(f, P, Q) = P f(P⁻¹Q)` (Proposition 2) and of the transport map `ψ(f, P, Q) = f(P⁻¹Q)` (Proposition 3), together with the cancellation-free Loewner matrices and Jacobi preconditioning of Appendix E, as in the Julia reference implementation `ChainRulesSPD.jl` [[2]](#references).

| Kernel / Hook | CPU (C++/OpenMP) | Apple MPS (Metal MSL) | NVIDIA/AMD GPU (Triton) | Intel Gaudi HPU (SynapseAI) |
| --- | :---: | :---: | :---: | :---: |
| `loewner_{exp,log,sqrt,inv_sqrt,power}` | SIMD + OpenMP (`fp32/64`) | Native Metal (`fp32`) | Triton (`fp32/64`) | Fused `hpu_backend` + `bf16` guard |
| `loewner_generic` (`ReEig`, `softplus`, …) | OpenMP (`fp32/64`) | Native Metal (`fp32`) | Triton (`fp32/64`) | Fused `hpu_backend` + `bf16` guard |
| `loewner_hadamard` (fused EVD `K * G`) | 1-pass (`fp32/64`) | Native Metal (`fp32`) | Triton (`fp32/64`) | 1-recipe TPC (`0` `K` HBM alloc) |
| `loewner_phi_hadamard` (Prop. 2 of [[1]](#references), AIRM bwd) | 1-pass (`fp32/64`) | Native Metal (`fp32`) | Triton (`fp32/64`) | 1-recipe TPC (`0` `K, Z` HBM alloc) |
| `loewner_psi_hadamard` (Prop. 3 of [[1]](#references), PT bwd) | 1-pass (`fp32/64`) | Native Metal (`fp32`) | Triton (`fp32/64`) | 1-recipe TPC (`0` `K` HBM alloc) |
| `sym_to_upper` / `vec_to_sym` (`LogEig`/`ExpEig`) | Zero-index 1-pass | Native Metal (`fp32`) | Triton (`fp32/64`) | Zero-scatter cached 1-D `index_select` |
| `ensure_sym` (`0.5 * (X + X^T)`) | 1-pass (`fp32/64`) | Native Metal (`fp32`) | PyTorch ATen *(faster launch)* | Autocast-guarded TPC |
| Shared-`P` & 4D/5D Token GEVD (`GyroAtt`/`GBWAtt`) | Zero-stride GEMM + unblocked `n<=32` | Zero-stride GEMM + MPS BLAS | Zero-stride GEMM + cuSOLVER | 3-D `[N,n,n]` flatten + `hpu_ops` TPC |
| Batch-parallel `eigh` / `eigvalsh` (GEVD + `ReEig`/`LogEig` forward) | Thread pool over the batch (`fp32/64`; default on macOS, opt-in on Linux) | — | — | — |

Unsupported devices/dtypes (`bf16`, `fp16`, complex, `torch.compile`) fall back cleanly to `spd_learn`'s pure-PyTorch implementations.

## Quickstart

```bash
pip install git+https://github.com/spdlearn/spd-ops.git
```

```python
import spd_ops
import spd_learn.functional as F

undo = spd_ops.enable()   # reversible hook into spd_learn
print(spd_ops.status())

Y = F.log_map_airm(P, Q)
Y.sum().backward()

undo()  # or spd_ops.disable()
```

```python
with spd_ops.enabled():
    Y = F.parallel_transport_airm(V, P, Q)
```

## Results at a Glance

![Numerical stability and congruence preconditioning](benchmarks/results/fig1_stability_and_conditioning.png)

**Figure 1.** (a) The cancellation-free Loewner formulas (Appendix E.1 of [[1]](#references)) stay at `fp64` machine epsilon down to a relative eigenvalue gap of `1e-15`, where naive divided differences lose all digits. (b) Cholesky-reduced GEVD, with or without Jacobi preconditioning (Appendix E.2 of [[1]](#references)), keeps the AIRM distance error at or below `1e-15` when the inputs are rescaled by diagonal gains `D` with 2-norm condition number `κ₂(D²)` up to `1e11`, where the multi-EVD path degrades to about `1e-7`.

![Cross-backend kernel speedups, end-to-end AIRM latency, and stage breakdown](benchmarks/results/fig2_speedups_and_breakdown.png)

**Figure 2.** (a) Fused-kernel speedups over pure PyTorch at `(32, 64)` on each backend. (b) End-to-end forward + backward latency of the AIRM maps on an NVIDIA L4: legacy multi-EVD, the GEVD rules of [[1]](#references) in pure PyTorch, and GEVD + `spd_ops`. (c) Stage breakdown of `log_map`: on CPU and MPS `eigh` dominates, which bounds the end-to-end gain from fusing the remaining stages.

The tables below give the underlying numbers.

## Measured Benchmarks (`float32`)

### 1. NVIDIA Tesla T4 GPU — Google Colab (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, `Triton 3.8.0`)

- **Accuracy (`fp64` vs 256-bit `mpmath`):** `1.60e-16` (`log`), `2.22e-16` (`exp`, `sqrt`), `3.33e-16` (`inv_sqrt`), `6.74e-16` (`power`); **23/23 CUDA `torch.autograd.gradcheck`s pass**.

| Kernel | `(64, 22)` | `(32, 64)` | `(16, 128)` |
| --- | ---: | ---: | ---: |
| `loewner_power` | **16.38×** (`0.902→0.055 ms`) | **12.80×** (`0.804→0.063 ms`) | **11.68×** (`0.755→0.065 ms`) |
| `phi_log_bwd` (fused Prop 2) | **8.85×** (`0.497→0.056 ms`) | **8.49×** (`0.500→0.059 ms`) | **11.82×** (`0.628→0.053 ms`) |
| `loewner_log` | **8.68×** (`0.430→0.049 ms`) | **9.83×** (`0.488→0.050 ms`) | **8.45×** (`0.400→0.047 ms`) |
| `loewner_inv_sqrt` | **6.41×** (`0.322→0.050 ms`) | **8.15×** (`0.403→0.049 ms`) | **7.38×** (`0.346→0.047 ms`) |
| `loewner_sqrt` | **5.65×** (`0.288→0.051 ms`) | **5.93×** (`0.294→0.050 ms`) | **7.36×** (`0.356→0.048 ms`) |
| `loewner_exp` | **3.74×** (`0.176→0.047 ms`) | **3.78×** (`0.177→0.047 ms`) | **4.38×** (`0.186→0.043 ms`) |
| `loewner_generic` (`ReEig`) | **3.40×** (`0.188→0.055 ms`) | **3.83×** (`0.193→0.051 ms`) | **3.86×** (`0.193→0.050 ms`) |
| `vec_to_sym` / `sym_to_upper` | **2.34×** / **2.07×** | **3.15×** / **2.04×** | **3.35×** / **1.98×** |

End-to-end CUDA on **NVIDIA L4** (`23.7 GB`, median of 5 × 20 iters, `EVD → PR #77 GEVD → GEVD + spd_ops`, `float32`, **every single shape strictly faster**):

| Shape | Op | Legacy EVD | PR #77 GEVD | GEVD + `spd_ops` | vs EVD | vs GEVD | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(64, 22, 22)` | `log_map` | `4.508 ms` | `2.622 ms` | `2.128 ms` | **2.12×** | **1.23×** | `40.3 → 40.3 MB` |
| `(64, 22, 22)` | `exp_map` | `4.272 ms` | `2.220 ms` | `1.908 ms` | **2.24×** | **1.16×** | `40.3 → 40.3 MB` |
| `(64, 22, 22)` | `geodesic` | `5.045 ms` | `2.921 ms` | `2.168 ms` | **2.33×** | **1.35×** | `40.3 → 40.3 MB` |
| `(64, 22, 22)` | `transport` | `5.523 ms` | `2.797 ms` | `2.403 ms` | **2.30×** | **1.16×** | `40.3 → 40.3 MB` |
| `(32, 64, 64)` | `log_map` | `5.281 ms` | `2.995 ms` | `2.532 ms` | **2.09×** | **1.18×** | `40.7 → 40.6 MB` |
| `(32, 64, 64)` | `exp_map` | `5.090 ms` | `2.523 ms` | `2.338 ms` | **2.18×** | **1.08×** | `40.7 → 40.6 MB` |
| `(32, 64, 64)` | `geodesic` | `5.625 ms` | `3.271 ms` | `2.597 ms` | **2.17×** | **1.26×** | `40.7 → 40.6 MB` |
| `(32, 64, 64)` | `transport` | `6.113 ms` | `3.311 ms` | `2.695 ms` | **2.27×** | **1.23×** | `40.7 → 40.6 MB` |
| `(16, 128, 128)` | `log_map` | `6.526 ms` | `3.679 ms` | `3.224 ms` | **2.02×** | **1.14×** | `46.2 → 45.4 MB` |
| `(16, 128, 128)` | `exp_map` | `6.093 ms` | `3.195 ms` | `3.010 ms` | **2.02×** | **1.06×** | `45.4 → 45.4 MB` |
| `(16, 128, 128)` | `geodesic` | `6.881 ms` | `3.995 ms` | `3.335 ms` | **2.06×** | **1.20×** | `50.4 → 45.4 MB` |
| `(16, 128, 128)` | `transport` | `7.192 ms` | `3.846 ms` | `3.423 ms` | **2.10×** | **1.12×** | `51.5 → 45.4 MB` |

- `SPDNet` training step on L4: `(B=64, C=22)` **1.10×** (`5.554 → 5.059 ms`), `(B=32, C=64)` **1.09×** (`5.787 → 5.307 ms`). On Tesla T4: `(B=32, C=64)` **1.13×** (`8.015 → 7.122 ms`).

### 2. Apple Silicon GPU — Metal / MPS (`torch.mps.compile_shader`, PyTorch 2.15)

| Kernel | `(64, 22)` | `(32, 64)` | `(16, 128)` |
| --- | ---: | ---: | ---: |
| `loewner_power` | **21.97×** (`0.393→0.018 ms`) | **23.46×** (`0.626→0.027 ms`) | **12.98×** (`0.641→0.049 ms`) |
| `loewner_generic` (`ReEig`) | **4.50×** (`0.139→0.031 ms`) | **10.40×** (`0.138→0.013 ms`) | **16.75×** (`0.230→0.014 ms`) |
| `loewner_inv_sqrt` | **7.60×** (`0.149→0.020 ms`) | **12.71×** (`0.215→0.017 ms`) | **12.26×** (`0.290→0.024 ms`) |
| `loewner_log` | **8.91×** (`0.204→0.023 ms`) | **12.22×** (`0.282→0.023 ms`) | **11.78×** (`0.292→0.025 ms`) |
| `loewner_exp` | **9.14×** (`0.203→0.022 ms`) | **11.48×** (`0.317→0.028 ms`) | **9.40×** (`0.193→0.021 ms`) |
| `loewner_sqrt` | **6.88×** (`0.116→0.017 ms`) | **6.87×** (`0.198→0.029 ms`) | **12.17×** (`0.243→0.020 ms`) |
| `vec_to_sym` / `sym_to_upper` | **8.82×** / **1.79×** | **8.11×** / **3.09×** | **10.30×** / **4.04×** |
| `ensure_sym` | **1.95×** (`0.024→0.012 ms`) | **2.41×** (`0.030→0.012 ms`) | **2.18×** (`0.049→0.023 ms`) |

End-to-end MPS: `SPDNet (B=64, C=22)` training step **1.13×** (`4.235→3.733 ms`), `airm_geodesic (32, 64, 64)` **1.11×** (`4.718→4.263 ms`).

### 3. CPU — C++/OpenMP (Apple Silicon, PyTorch 2.15, 8 threads)

- **Standalone Loewner `(32, 64)`:** `loewner_inv_sqrt` **15.32×**, `loewner_sqrt` **7.51×**, `loewner_log` **3.34×**, `loewner_exp` **2.02×**, `loewner_power` **1.95×**.
- **Small 2-D CPU GEVD forward + backward:** `(8, 8)` **2.74×–3.25×** (`177→54 µs`), `(16, 16)` **2.08×–2.59×**, `(32, 32)` **1.67×–1.84×**.
- **Batched CPU GEVD forward + backward, fused kernels only (`parallel_eigh=False`):** **1.06×–1.15×** end-to-end, because serial `eigh` is ~68% of total time.
- **Batch-parallel `eigh` (default on macOS, opt-in elsewhere):** PyTorch factorizes a CPU batch one matrix at a time; `spd-ops` splits the batch across the intra-op threads. Standalone `eigh`: `(64, 22)` **3.1×**, `(32, 64)` **5.6×**, `(16, 128)` **5.8×**, with results bit-identical to `torch.linalg.eigh` on this machine. Batches below `batch × n² = 8000` (for example `(16, 8)`) stay serial.

| Shape `(B, n)` | `log_map` | `transport` | `airm_distance` | `matrix_log` (EVD) | vs fused kernels only |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(64, 22)` | **1.77×** (`1.81→1.02 ms`) | **1.63×** (`1.76→1.08 ms`) | **1.99×** (`1.37→0.69 ms`) | **2.22×** (`1.35→0.61 ms`) | `1.5×–2.2×` |
| `(32, 64)` | **3.30×** (`6.94→2.10 ms`) | **2.69×** (`6.59→2.45 ms`) | **2.89×** (`5.52→1.91 ms`) | **4.11×** (`5.49→1.34 ms`) | `2.5×–4.0×` |
| `(16, 128)` | **2.93×** (`10.82→3.70 ms`) | **2.87×** (`10.53→3.67 ms`) | **3.42×** (`9.16→2.68 ms`) | **3.94×** (`9.01→2.29 ms`) | `2.6×–3.9×` |

Forward + backward, `float32`, pure PyTorch → `spd_ops.enable()`, median of 30 timed iterations. `SPDNet` training step: `(B=64, C=22)` **2.07×** (`3.20→1.55 ms`), `(B=32, C=64)` **3.95×** (`12.20→3.09 ms`). Reproduce the standalone numbers with `python benchmarks/bench_parallel_eigh.py`; disable with `spd_ops.enable(parallel_eigh=False)`.

On Linux the same hook was **slower** for `n ≥ 32` (standalone `eigh` `0.65×–0.94×` on GitHub's 2-core Ubuntu runners, `1.6×` only at `(64, 22)`), probably because that LAPACK build threads internally (cause not confirmed). It is therefore off by default there; run the benchmark script on your machine before passing `parallel_eigh=True`.

### 4. Intel Gaudi HPU & Trace-Unlocked Riemannian Self-Attention (`GBWAtt` & `GyroAtt`)

- **SynapseAI / `torch.compile` graph purity:** **`0` TorchDynamo graph breaks** (`graph_count = 1`) across Shared-`P` `log_map_airm`, `sym_to_upper` / `vec_to_sym`, `pairwise_airm_distance`, `pairwise_bures_distance`, and `clamped_log_eig`.
- **Zero-scatter HPU `sym_to_upper` + `vec_to_sym` (fwd + bwd):** eliminates all `9` in-place 2-D `index_put_` / `masked_fill_` scatters and `3` per-step `triu_indices` allocations (`54 → 24` ATen ops, **4.22×** faster on `(64, 22, 22)` and **1.52×** on 4-D tokens `(16, 4, 16, 16, 16)`), while `_no_hpu_autocast` protects close-eigenvalue Loewner math under `bf16` autocast (`4.01e-3 → 6.33e-8` relative error).
- **3-D flattened Log-Cholesky & Token GEVD on HPU:** reshapes 4-D/5-D token batches to `[N, d, d]`, replaces `left=False` right-triangular solves with transposed `left=True` TPC solves, and removes host `info` syncs (preventing Synapse `synStatus 30` on `LCM` and 5-D attention).
- **End-to-end Riemannian Self-Attention step speedups (`torch.profiler`, fwd + bwd, `< 1e-11` `fp64` parity):**
  - `GBWAttention (power=1.0)`: **2.70×** (`510.5 → 189.4 ms`)
  - `GBWAttention (power=1.5)`: **2.34×** (`494.2 → 210.8 ms`)
  - `GBWAtt` raw-EEG end-to-end (`Track B`): **2.08×** (`493.0 → 236.8 ms`, plus native `fp32` support on Gaudi HPU & Apple MPS)
  - `SymSPDAttention` (`PEM` / `BWM` / `LEM` / `AIM`): **2.33×** / **1.85×** / **1.80×** / **1.74×**
  - `GyroSPDAttention` (`LEM` / `LCM`): **1.35×** / **1.15×**

## Reproducible Experimentation

Figures 1 and 2 above are generated by the 5-experiment suite (Loewner cancellation audit vs. 256-bit `mpmath`, ill-conditioned GEVD preconditioning, kernel microbenchmarks, end-to-end AIRM latency/VRAM, `SPDNet` & `SPDBatchNormMeanVar` training + 10-step loss parity, and stage-level breakdown), which runs on any backend:

```bash
python benchmarks/run_benchmarks.py --device cpu  --out benchmarks/results/cpu.json
python benchmarks/run_benchmarks.py --device mps  --out benchmarks/results/mps.json
python benchmarks/run_benchmarks.py --device cuda --out benchmarks/results/cuda.json
python benchmarks/plot_results.py --results-dir benchmarks/results
```

### Real Model Training & 10-Step Loss Equivalence (`float32`, median of 5 × 15 iters)

| Model | Shape `(B, C)` | CPU (`PyTorch → +spd_ops`) | Apple MPS (`PyTorch → +Metal`) | NVIDIA L4 (`PyTorch → +Triton`) | Max 10-step loss diff |
| --- | --- | ---: | ---: | ---: | ---: |
| `SPDNet` | `(64, 22)` | `1.940 → 1.759 ms` (**1.10×**) | `3.365 → 3.277 ms` (**1.03×**) | `5.625 → 5.071 ms` (**1.11×**) | `1.19e-07`–`2.38e-07` |
| `SPDNet` | `(32, 64)` | `3.853 → 3.638 ms` (**1.06×**) | `2.966 → 2.883 ms` (**1.03×**) | `5.907 → 5.241 ms` (**1.13×**) | `1.19e-07`–`2.38e-07` |
| `SPDBatchNormMeanVar` | `(64, 22)` | `5.396 → 4.765 ms` (**1.13×**) | `8.678 → 8.372 ms` (**1.04×**) | `13.721 → 12.071 ms` (**1.14×**) | `0.00e+00` |
| `SPDBatchNormMeanVar` | `(32, 64)` | `20.785 → 18.161 ms` (**1.14×**) | `19.346 → 17.302 ms` (**1.12×**) | `18.079 → 16.530 ms` (**1.09×**) | `0.00e+00` |

### Eager PyTorch vs `torch.compile` (Inductor) vs `spd-ops` (`float32`, NVIDIA L4 & CPU)

| Op (`32×64`) | Backend | Eager PyTorch | `torch.compile` | `spd-ops` (zero compile) | `spd-ops` vs Eager | `spd-ops` vs `compile` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `loewner_log` | NVIDIA L4 | `0.396 ms` | `0.061 ms` | `0.050 ms` | **7.85×** | **1.21×** |
| `loewner_power` | NVIDIA L4 | `0.770 ms` | `0.074 ms` | `0.052 ms` | **14.82×** | **1.42×** |
| `log_map_airm` (fwd+bwd) | NVIDIA L4 | `2.977 ms` | `2.070 ms` | `2.534 ms` | **1.17×** | `0.82×` |
| `log_map_airm` (fwd+bwd) | CPU (8 thr) | `6.799 ms` | `5.972 ms` | `5.983 ms` | **1.14×** | **1.00×** |

### Backward Gradient Stability on Degenerate Spectra (`CUDA fp64`, `Q = 2I + gap·E`)

Across eigenvalue gaps from `1e-1` down to exact multiplicity-4 degeneracy (`gap = 0`), both `log_map_airm` and `parallel_transport_airm` produce finite gradients matching central finite differences to `6.6e-10`–`4.8e-9` relative error.

## Colab Notebook

Open directly in Google Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/spdlearn/spd-ops/blob/main/notebooks/colab_gpu_benchmark.ipynb)

See [`notebooks/colab_gpu_benchmark.ipynb`](notebooks/colab_gpu_benchmark.ipynb) for a self-contained GPU notebook that reproduces all CUDA tests and benchmarks.

## References

1. M. Congedo, R. Bhatia, and F. Bouchard, *"A new look at the Riemannian manifold of positive definite matrices"*, *Transactions on Machine Learning Research* (12/2026), [OpenReview](https://openreview.net/forum?id=txJmrkxLxk).
2. M. Congedo, [`ChainRulesSPD.jl`](https://github.com/Marco-Congedo/ChainRulesSPD.jl) (2026).
