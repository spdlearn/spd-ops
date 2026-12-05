# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Optional fused CPU (C++), Apple MPS (Metal), CUDA (Triton), and Intel Gaudi HPU kernels for ``spd_learn``."""

from ._patch import disable, enable, enabled, is_enabled, status
from .ops import (
    clamped_log_eig,
    ensure_sym,
    loewner_exp,
    loewner_generic,
    loewner_generic_hadamard,
    loewner_hadamard,
    loewner_inv_sqrt,
    loewner_log,
    loewner_matrix,
    loewner_phi_hadamard,
    loewner_power,
    loewner_psi_hadamard,
    loewner_sqrt,
    pairwise_airm_distance,
    pairwise_bures_distance,
    pairwise_lcm_distance,
    pairwise_lem_distance,
    small_gevd_reduce,
    small_solve_lt,
    sym_to_upper,
    vec_to_sym,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "clamped_log_eig",
    "disable",
    "enable",
    "enabled",
    "ensure_sym",
    "is_enabled",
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
    "status",
    "sym_to_upper",
    "vec_to_sym",
]
