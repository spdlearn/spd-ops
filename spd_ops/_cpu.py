# Copyright (c) 2026 SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Lazy JIT loader for the C++/OpenMP CPU extension (fast ATen headers, multi-process lock-safe)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import sysconfig

from pathlib import Path
from types import ModuleType
from typing import List, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

_EXT_NAME = "_spd_ops_cpu"
_EXT_MODULE: Optional[ModuleType] = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: Optional[str] = None


def _source_path() -> Path:
    return Path(__file__).resolve().parent / "_csrc" / "loewner_cpu.cpp"


def _want_native_arch() -> bool:
    return os.environ.get("SPD_OPS_PORTABLE_ARCH", "").lower() not in ("1", "true", "yes")


def _arch_tag() -> str:
    if not _want_native_arch():
        return "portable"
    return f"native_{platform.machine().lower()}"


def _build_dir(src: Path) -> Path:
    import torch

    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    tag = (
        f"py{sys.version_info.major}{sys.version_info.minor}"
        f"_torch{torch.__version__.replace('+', '_')}_{_arch_tag()}_{digest}"
    )
    base = Path(os.environ.get("SPD_OPS_CACHE_DIR", Path.home() / ".cache" / "spd_ops"))
    out = base / tag
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_so(so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(_EXT_NAME, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load extension spec from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _detect_cxx_std() -> str:
    """Match the C++ standard expected by the installed PyTorch headers."""
    import inspect
    import re
    from torch.utils import cpp_extension

    try:
        matches = re.findall(r"-std=c\+\+\w+", inspect.getsource(cpp_extension))
        if matches:
            return matches[0]
    except Exception:
        pass
    return "-std=c++17"


def _posix_opt_flags() -> List[str]:
    flags = ["-O3", "-fno-math-errno"]
    if _want_native_arch():
        if sys.platform == "darwin" and platform.machine().lower() == "arm64":
            flags.append("-mcpu=apple-m1")
        else:
            flags.append("-march=native")
    if sys.platform != "darwin":
        flags.append("-fopenmp")
    else:
        flags.append("-fopenmp-simd")
    return flags


def _compile_direct_posix(src: Path, so_path: Path, *, verbose: bool = False) -> None:
    """Compile the single-file C++ ATen extension directly and atomically replace ``so_path``."""
    import torch
    from torch.utils.cpp_extension import include_paths, library_paths

    cxx = (
        os.environ.get("CXX")
        or shutil.which("c++")
        or shutil.which("clang++")
        or shutil.which("g++")
    )
    if cxx is None:
        raise RuntimeError("No C++ compiler found (install clang++/g++ or ninja)")

    abi = int(bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True)))
    py_inc = sysconfig.get_path("include")
    tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")

    def _build_cmd(opt_flags: List[str]) -> List[str]:
        cmd = [
            cxx,
            _detect_cxx_std(),
            *opt_flags,
            "-fPIC",
            "-shared",
            f"-DTORCH_EXTENSION_NAME={_EXT_NAME}",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            f"-I{py_inc}",
            *[f"-I{p}" for p in include_paths()],
            str(src),
            "-o",
            str(tmp_so),
            *[f"-L{p}" for p in library_paths()],
            *[f"-Wl,-rpath,{p}" for p in library_paths()],
            "-lc10",
            "-ltorch_cpu",
            "-ltorch_python",
        ]
        if sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        return cmd

    candidates = [
        _posix_opt_flags(),
        ["-O3", "-fno-math-errno", "-fopenmp-simd"],
        ["-O3"],
    ]
    for idx, attempt_flags in enumerate(candidates):
        cmd = _build_cmd(attempt_flags)
        if verbose:
            print("[spd_ops] Compiling CPU extension:", " ".join(cmd))
        res = subprocess.run(cmd, capture_output=not verbose, text=True)
        if res.returncode == 0:
            os.replace(tmp_so, so_path)
            return
        tmp_so.unlink(missing_ok=True)
        if idx == len(candidates) - 1:
            stderr = (res.stderr or "").strip()
            raise RuntimeError(f"C++ compilation failed (exit {res.returncode}): {stderr}")


def get_cpu_ext(*, verbose: bool = False) -> Optional[ModuleType]:
    """Compile (once, lock-safe across multi-worker processes) and return the CPU extension."""
    global _EXT_MODULE, _LOAD_ATTEMPTED, _LOAD_ERROR

    if _LOAD_ATTEMPTED:
        return _EXT_MODULE
    _LOAD_ATTEMPTED = True

    if os.environ.get("SPD_OPS_DISABLE_CPU_EXT", "").lower() in ("1", "true", "yes"):
        _LOAD_ERROR = "disabled via SPD_OPS_DISABLE_CPU_EXT"
        return None

    try:
        src = _source_path()
        build_dir = _build_dir(src)
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        so_path = build_dir / f"{_EXT_NAME}{ext_suffix}"

        if so_path.exists():
            _EXT_MODULE = _load_so(so_path)
            return _EXT_MODULE

        lock_file = build_dir / ".build.lock"
        with open(lock_file, "a+", encoding="utf-8") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if so_path.exists():
                    _EXT_MODULE = _load_so(so_path)
                    return _EXT_MODULE

                if sys.platform != "win32":
                    _compile_direct_posix(src, so_path, verbose=verbose)
                    _EXT_MODULE = _load_so(so_path)
                else:
                    from torch.utils.cpp_extension import load

                    pid_dir = build_dir / f"win_build_{os.getpid()}"
                    pid_dir.mkdir(parents=True, exist_ok=True)
                    _EXT_MODULE = load(
                        name=_EXT_NAME,
                        sources=[str(src)],
                        extra_cflags=["/O2"],
                        build_directory=str(pid_dir),
                        verbose=verbose,
                    )
            finally:
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception as exc:  # pragma: no cover - graceful fallback when compiler missing
        _LOAD_ERROR = str(exc)
        _EXT_MODULE = None

    return _EXT_MODULE


def cpu_ext_status() -> tuple[bool, Optional[str]]:
    ext = get_cpu_ext()
    return (ext is not None), _LOAD_ERROR
