"""
Platform/architecture-aware svZeroDSolver executable selection.

This module intentionally avoids importing heavy dependencies so it can be used
in lightweight CI checks and during wheel build validation.
"""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from svv.utils._executable import run_executable


SOLVER_0D_EXE_BASENAME = "svzerodsolver"


def _norm_os_dir(system: Optional[str] = None) -> str:
    sysname = (system or platform.system()).strip()
    if sysname == "Linux":
        return "Linux"
    if sysname == "Windows":
        return "Windows"
    if sysname == "Darwin":
        return "Mac"
    raise RuntimeError(f"Unsupported OS: {sysname}")


def _norm_arch(machine: Optional[str] = None) -> str:
    m = (machine or platform.machine()).strip().lower()
    if m in {"x86_64", "amd64"}:
        return "x86_64"
    if m in {"aarch64", "arm64"}:
        return "aarch64"
    return m or "unknown"


def _solver_0d_exe_filename(os_dir: Optional[str] = None) -> str:
    os_dir = os_dir or _norm_os_dir()
    if os_dir == "Windows":
        return SOLVER_0D_EXE_BASENAME + ".exe"
    return SOLVER_0D_EXE_BASENAME


@dataclass(frozen=True)
class Solver0DSelection:
    os_dir: str
    arch: str
    candidates: Tuple[Path, ...]


def get_solver_0d_candidates(
    *,
    os_dir: Optional[str] = None,
    arch: Optional[str] = None,
) -> Solver0DSelection:
    """
    Return an ordered list of candidate executable paths for svZeroDSolver.

    Search order:
    1) SVV_SOLVER_0D_PATH (explicit executable)
    2) SVV_SOLVER_0D_DIR/<exe>
    3) PATH lookup for <exe>
    4) svv/bin/<exe> (locally built override)
    5) bundled: svv/utils/solvers/0D/<OS>/<arch>/<exe>
    6) bundled fallbacks (mac): universal2 -> arch aliases
    7) legacy fallback: svv/solvers/<exe>
    """
    os_dir = os_dir or _norm_os_dir()
    arch_override = os.environ.get("SVV_SOLVER_0D_ARCH")
    arch = (arch_override or arch or "").strip()
    if not arch:
        arch = _norm_arch()
    else:
        a = arch.lower()
        if a in {"amd64", "x86_64"}:
            arch = "x86_64"
        elif a in {"arm64", "aarch64"}:
            arch = "aarch64"
        elif a in {"universal2"}:
            arch = "universal2"

    exe_name = _solver_0d_exe_filename(os_dir)
    solvers_dir = Path(__file__).resolve().parent / "0D"

    candidates: List[Path] = []

    solver_path = os.environ.get("SVV_SOLVER_0D_PATH")
    if solver_path:
        candidates.append(Path(solver_path).expanduser())

    solver_dir = os.environ.get("SVV_SOLVER_0D_DIR")
    if solver_dir:
        candidates.append(Path(solver_dir).expanduser() / exe_name)

    path_solver = shutil.which(exe_name)
    if path_solver:
        candidates.append(Path(path_solver))

    try:
        import svv

        svv_root = Path(svv.__file__).resolve().parent
        candidates.append(svv_root / "bin" / exe_name)
    except Exception:
        pass

    os_base = solvers_dir / os_dir
    if os_dir == "Mac":
        candidates.append(os_base / "universal2" / exe_name)
        candidates.append(os_base / "x86_64" / exe_name)
        candidates.append(os_base / "arm64" / exe_name)
        candidates.append(os_base / "aarch64" / exe_name)
    else:
        candidates.append(os_base / arch / exe_name)

    # Legacy fallback used by older zero_d export code paths.
    try:
        import svv

        svv_root = Path(svv.__file__).resolve().parent
        candidates.append(svv_root / "solvers" / exe_name)
    except Exception:
        pass

    uniq: List[Path] = []
    seen = set()
    for p in candidates:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)

    return Solver0DSelection(os_dir=os_dir, arch=arch, candidates=tuple(uniq))


def get_solver_0d_exe() -> Path:
    sel = get_solver_0d_candidates()
    for p in sel.candidates:
        if p.is_file():
            return p
    tried = "\n  - ".join(str(p) for p in sel.candidates)
    raise FileNotFoundError(
        "svZeroDSolver executable not found "
        f"(os={sel.os_dir}, arch={sel.arch}). Tried:\n  - {tried}"
    )


def run_solver_0d(
    args: Sequence[str],
    *,
    stdout=None,
    stderr=None,
    cwd=None,
) -> Path:
    """
    Execute svZeroDSolver using platform/arch candidates as needed.

    Returns the Path of the executable that successfully ran.
    """
    sel = get_solver_0d_candidates()
    return run_executable(
        sel.candidates,
        args,
        name="svZeroDSolver",
        cache_name="solver_0d",
        context=f"(os={sel.os_dir}, arch={sel.arch})",
        stdout=stdout,
        stderr=stderr,
        cwd=cwd,
    )
