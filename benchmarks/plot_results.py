# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Generate publication-quality figures from ``benchmarks/run_benchmarks.py`` JSON outputs."""

from __future__ import annotations

import argparse
import json
import math

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_GRAY = "#595959"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.dpi": 200,
        }
    )


def plot_stability(data: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 1: Loewner cancellation vs gap delta + ill-conditioned GEVD preconditioning."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    stab = data["exp1_stability"]
    sweep = stab["loewner_cancellation"]
    colors = {"exp": C_BLUE, "log": C_ORANGE, "sqrt": C_GREEN, "pow_0.37": C_PURPLE}

    for name, color in colors.items():
        if name not in sweep:
            continue
        rows = sweep[name]
        xs = [r["delta"] for r in rows]
        y_naive = [max(r["rel_err_naive"], 1e-17) for r in rows]
        y_ops = [max(r["rel_err_spd_ops"], 1e-17) for r in rows]
        ax1.loglog(xs, y_naive, "--o", color=color, alpha=0.55, markersize=3.5, label=f"{name} (naive)")
        ax1.loglog(xs, y_ops, "-s", color=color, linewidth=1.8, markersize=3.5, label=f"{name} (spd-ops)")

    ax1.invert_xaxis()
    ax1.axhline(2.22e-16, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax1.text(1e-2, 4e-16, r"$\varepsilon_{\mathrm{mach}}$ (fp64)", fontsize=8, color=C_GRAY)
    ax1.set_xlabel(r"Relative eigenvalue gap $\delta = (\lambda_2 - \lambda_1)/\lambda_1$")
    ax1.set_ylabel("Max relative error vs. 256-bit mpmath")
    ax1.set_title("(a) Loewner Matrix Catastrophic Cancellation")
    ax1.set_ylim(5e-18, 5.0)
    ax1.legend(ncol=2, fontsize=7.5, loc="upper left")

    cond_rows = stab["conditioning"]
    cs = [r["cond_P"] for r in cond_rows]
    e_evd = [max(r["rel_err_evd"], 1e-17) if not math.isnan(r["rel_err_evd"]) else np.nan for r in cond_rows]
    e_raw = [max(r["rel_err_gevd_raw"], 1e-17) if not math.isnan(r["rel_err_gevd_raw"]) else np.nan for r in cond_rows]
    e_pre = [max(r["rel_err_gevd_precond"], 1e-17) if not math.isnan(r["rel_err_gevd_precond"]) else np.nan for r in cond_rows]

    ax2.loglog(cs, e_evd, "--^", color=C_ORANGE, linewidth=1.6, label="Legacy multi-EVD")
    ax2.loglog(cs, e_raw, "-o", color=C_BLUE, linewidth=1.6, label="GEVD (precond=False)")
    ax2.loglog(cs, e_pre, "-s", color=C_GREEN, linewidth=2.0, label="GEVD + Jacobi precond (App. E.2)")
    ax2.set_xlabel(r"Condition number of diagonal gains $\kappa_2(D^2)$")
    ax2.set_ylabel("Relative error in AIRM distance")
    ax2.set_title("(b) Ill-Conditioned Congruence Preconditioning")
    ax2.legend(fontsize=8.5, loc="upper left")

    out = out_dir / "fig1_stability_and_conditioning.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_speedups(backends: Dict[str, Dict[str, Any]], out_dir: Path) -> Path:
    """Figure 2: Cross-hardware kernel speedups, end-to-end AIRM speedup, and stage breakdown."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    # Panel A: Kernel microbenchmark speedups at (32, 64) across CPU, MPS, CUDA
    ax = axes[0]
    kernels = ["loewner_power", "loewner_log", "loewner_inv_sqrt", "loewner_sqrt", "loewner_exp", "loewner_generic", "phi_log_bwd", "vec_to_sym", "sym_to_upper"]
    labels = ["pow", "log", "inv_sq", "sqrt", "exp", "generic", "phi_bwd", "vec2sym", "sym2up"]
    dev_order = [(d, lbl, col) for d, lbl, col in [("cpu", "CPU (C++)", C_BLUE), ("mps", "Apple MPS (Metal)", C_GREEN), ("cuda", "NVIDIA GPU (Triton)", C_ORANGE)] if d in backends]

    x = np.arange(len(kernels))
    width = 0.78 / max(len(dev_order), 1)
    for idx, (dev, lbl, col) in enumerate(dev_order):
        lookup = {
            r["kernel"]: r["speedup"]
            for r in backends[dev]["exp2_microbenchmarks"]
            if r["shape"] == [32, 64]
        }
        vals = [lookup.get(k, 0.0) for k in kernels]
        offset = (idx - (len(dev_order) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=lbl, color=col, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}x", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Speedup over pure PyTorch (x)")
    ax.set_title("(a) Fused Kernel Speedups at (32, 64)")
    ax.legend(fontsize=8)

    # Panel B: End-to-end AIRM forward+backward speedup on GPU (prefer CUDA, fallback MPS)
    ax = axes[1]
    gpu_dev = "cuda" if "cuda" in backends else ("mps" if "mps" in backends else "cpu")
    gpu_name = backends[gpu_dev]["meta"]["hardware"]
    e2e = [r for r in backends[gpu_dev]["exp3_end_to_end_airm"] if r["shape"] == [32, 64, 64]]
    ops = [r["op"] for r in e2e]
    x2 = np.arange(len(ops))
    w2 = 0.26
    ax.bar(x2 - w2, [r["evd_ms"] for r in e2e], w2, label="Legacy multi-EVD", color=C_GRAY, alpha=0.7)
    ax.bar(x2, [r["gevd_ms"] for r in e2e], w2, label="PR #77 GEVD (PyTorch)", color=C_BLUE)
    ax.bar(x2 + w2, [r["spd_ops_ms"] for r in e2e], w2, label="GEVD + spd-ops", color=C_ORANGE)
    for i, r in enumerate(e2e):
        ax.text(
            x2[i] + w2 + 0.04,
            r["spd_ops_ms"] + 0.22,
            f"{r['spd_ops_vs_evd']:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=C_ORANGE,
        )
    ax.set_xticks(x2)
    ax.set_xticklabels(ops, rotation=20, ha="right")
    ax.set_ylabel("Fwd + Bwd latency (ms)")
    ax.set_title(f"(b) End-to-End AIRM (32, 64, 64)\n{gpu_name}")
    ax.legend(fontsize=7.5)

    # Panel C: Stage breakdown comparing PyTorch vs spd-ops across available backends
    ax = axes[2]
    st_devs = [d for d in ("cpu", "mps", "cuda") if d in backends]
    y_pos = np.arange(len(st_devs) * 2)
    y_labels = []
    stage_colors = [
        ("eigh_ms", "eigh (LAPACK/cuSOLVER)", C_BLUE),
        ("cholesky_and_congruence_ms", "chol + tri-solve", C_YELLOW),
        ("solve_B_ms", r"$B = L^{-\top} U$", C_PURPLE),
        ("bwd_gemms_ms", "Bwd GEMMs", C_GREEN),
        ("loewner", "Loewner + Hadamard", C_ORANGE),
    ]
    lefts = np.zeros(len(y_pos))
    for dev in st_devs:
        y_labels.extend([f"{dev.upper()} PyTorch", f"{dev.upper()} +spd-ops"])

    for key, lbl, col in stage_colors:
        vals = []
        for dev in st_devs:
            sb = backends[dev]["exp5_stage_breakdown"]
            if key == "loewner":
                vals.extend([sb["loewner_phi_pytorch_ms"], sb["loewner_phi_spd_ops_ms"]])
            else:
                vals.extend([sb[key], sb[key]])
        ax.barh(y_pos, vals, left=lefts, label=lbl, color=col, alpha=0.9)
        lefts += np.array(vals)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms) for (32, 64, 64) log_map")
    ax.set_title("(c) Stage Breakdown (Why eigh Dominates)")
    ax.legend(fontsize=7.5, loc="lower right")

    out = out_dir / "fig2_speedups_and_breakdown.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot spd-ops benchmark JSON results")
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    _setup_style()
    backends: Dict[str, Dict[str, Any]] = {}
    for dev in ("cpu", "mps", "cuda"):
        p = args.results_dir / f"{dev}.json"
        if p.exists():
            backends[dev] = json.loads(p.read_text(encoding="utf-8"))

    assert backends, f"No benchmark JSON files found in {args.results_dir}"
    stab_src = backends.get("cuda") or backends.get("cpu") or next(iter(backends.values()))
    f1 = plot_stability(stab_src, args.results_dir)
    f2 = plot_speedups(backends, args.results_dir)
    print(f"Generated figures:\n  {f1}\n  {f2}")


if __name__ == "__main__":
    main()
