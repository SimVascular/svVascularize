"""Shared launch and permission fallback for packaged executables."""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Optional, Sequence


def _ensure_executable(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        mode = path.stat().st_mode
        if mode & stat.S_IXUSR:
            return
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        # Let the launch report any permission error.
        pass


def _is_exec_format_error(error: OSError) -> bool:
    # Windows reports ERROR_BAD_EXE_FORMAT (193).
    return error.errno == errno.ENOEXEC or getattr(error, "winerror", None) == 193


def _uid_suffix() -> str:
    try:
        return str(os.getuid())
    except Exception:
        return "unknown"


def _run_roots(cache_name: str) -> tuple[Path, ...]:
    roots = []
    env_root = os.environ.get(f"SVV_{cache_name.upper()}_RUN_DIR")
    if env_root:
        with suppress(RuntimeError):
            roots.append(Path(env_root).expanduser())
    with suppress(OSError):
        roots.append(Path(tempfile.gettempdir()))
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            roots.append(Path(base) / "svv" / cache_name)
    else:
        with suppress(RuntimeError):
            base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
            roots.append(Path(base) / "svv" / cache_name)
    return tuple(dict.fromkeys(roots))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cached_executable(exe: Path, directory: Path, digest: str) -> Path:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    cached = directory / exe.name
    if cached.is_file() and _sha256(cached) == digest:
        return cached

    # Stage on the same filesystem so concurrent launches only see complete files.
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        copy = Path(staging) / exe.name
        shutil.copyfile(exe, copy)
        if _sha256(copy) != digest:
            raise OSError(f"Copied executable does not match {exe}")
        copy.chmod(0o700)
        copy.replace(cached)
    return cached


def run_executable(
    candidates: Sequence[Path],
    args: Sequence[str],
    *,
    name: str,
    cache_name: str,
    os_dir: str,
    arch: str,
    tool: Optional[str] = None,
    stdout=None,
    stderr=None,
    cwd=None,
) -> Path:
    """Try candidates in order, retrying permission errors from a writable location."""

    def launch(path: Path) -> Path:
        subprocess.check_call([str(path), *map(str, args)], stdout=stdout, stderr=stderr, cwd=cwd)
        return path

    last_exec_error: Optional[OSError] = None
    for exe in candidates:
        if not exe.is_file():
            continue
        _ensure_executable(exe)
        try:
            return launch(exe)
        except PermissionError as error:
            last_exec_error = error
        except OSError as error:
            if not _is_exec_format_error(error):
                raise
            last_exec_error = error
            continue

        try:
            digest = _sha256(exe)
        except OSError as error:
            last_exec_error = error
            continue

        prefix = cache_name.replace("_", "-")
        for root in _run_roots(cache_name):
            try:
                directory = root / f"svv-{prefix}-{_uid_suffix()}" / os_dir / arch / digest
                cached = _cached_executable(exe, directory, digest)
            except OSError as error:
                last_exec_error = error
                continue
            try:
                return launch(cached)
            except OSError as error:
                if not isinstance(error, (FileNotFoundError, PermissionError)) and not _is_exec_format_error(error):
                    raise
                last_exec_error = error

    context = f"for tool={tool!r} " if tool else ""
    context += f"(os={os_dir}, arch={arch})"
    tried = "\n  - ".join(str(p) for p in candidates)
    if last_exec_error is not None:
        raise RuntimeError(
            f"No compatible {name} executable could be executed {context}. Tried:\n  - {tried}\n"
            f"Last error: {last_exec_error}"
        ) from last_exec_error
    raise FileNotFoundError(f"{name} executable not found {context}. Tried:\n  - {tried}")
