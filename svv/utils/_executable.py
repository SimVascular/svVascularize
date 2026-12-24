# Copyright (c) Stanford University, The Regents of the University of California, and others.
# See Copyright-Notice.txt for license terms.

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
from functools import lru_cache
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


def _run_roots(cache_name: str) -> tuple[Path, ...]:
    roots = []
    env_root = os.environ.get(f"SVV_{cache_name.upper()}_RUN_DIR")
    if env_root:
        with suppress(RuntimeError):
            roots.append(Path(env_root).expanduser())
    with suppress(OSError):
        roots.append(Path(os.path.realpath(tempfile.gettempdir())))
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


def _checked_stat(path: Path, *, private: bool) -> os.stat_result:
    info = path.lstat()
    if os.name == "nt":
        unsafe = info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    elif private:
        unsafe = info.st_uid != os.geteuid() or info.st_mode & 0o077
    else:
        # Shared temporary directories must protect other users' entries.
        writable = info.st_mode & 0o022
        unsafe = info.st_uid not in (0, os.geteuid()) or (writable and not info.st_mode & stat.S_ISVTX)
    if unsafe:
        raise PermissionError(f"Unsafe executable cache path: {path}")
    return info


@lru_cache(maxsize=None)
def _windows_cache(root: Path, digest: str) -> tuple[tempfile.TemporaryDirectory, os.stat_result]:
    # Windows stat cannot verify ownership. Remember the directory we created.
    cache = tempfile.TemporaryDirectory(prefix=f"svv-{digest}-", dir=root)
    return cache, os.lstat(cache.name)


def _cache_directory(root: Path, digest: str) -> Path:
    # Use an absolute path even when the subprocess has a different working directory.
    root = root.absolute()
    for parent in (*reversed(root.parents), root):
        try:
            info = _checked_stat(parent, private=False)
        except FileNotFoundError:
            parent.mkdir(mode=0o700, exist_ok=True)
            info = _checked_stat(parent, private=False)
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(parent)

    # The digest identifies the build without using architecture overrides as paths.
    if os.name == "nt":
        cache, original = _windows_cache(root, digest)
        directory = Path(cache.name)
        if not os.path.samestat(original, _checked_stat(directory, private=True)):
            raise PermissionError(f"Executable cache directory changed at {directory}")
        return directory

    directory = root / f"svv-{os.geteuid()}-{digest}"
    directory.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(_checked_stat(directory, private=True).st_mode):
        raise NotADirectoryError(directory)
    return directory


def _cached_executable(exe: Path, root: Path, digest: str) -> Path:
    directory = _cache_directory(root, digest)
    cached = directory / exe.name
    with suppress(FileNotFoundError):
        info = _checked_stat(cached, private=True)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise PermissionError(f"Unsafe cached executable: {cached}")
        if _sha256(cached) == digest:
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
    context: str,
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

        for root in _run_roots(cache_name):
            try:
                cached = _cached_executable(exe, root, digest)
            except OSError as error:
                last_exec_error = error
                continue
            try:
                return launch(cached)
            except OSError as error:
                if not isinstance(error, (FileNotFoundError, PermissionError)) and not _is_exec_format_error(error):
                    raise
                last_exec_error = error

    tried = "\n  - ".join(str(p) for p in candidates)
    if last_exec_error is not None:
        raise RuntimeError(
            f"No compatible {name} executable could be executed {context}. Tried:\n  - {tried}\n"
            f"Last error: {last_exec_error}"
        ) from last_exec_error
    raise FileNotFoundError(f"{name} executable not found {context}. Tried:\n  - {tried}")
