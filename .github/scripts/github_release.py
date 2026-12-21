"""Record a verified PyPI release in Git and on GitHub."""

from __future__ import annotations

import subprocess

from release_version import VERSION_FILE_DEFAULT, ReleaseVersionError, write_version

MAIN = "refs/heads/main"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def remote_refs(tag: str) -> dict[str, str]:
    lines = git("ls-remote", "--refs", "origin", MAIN, tag).splitlines()
    return {ref: sha for sha, ref in (line.split() for line in lines)}


def record_version(source: str, current: str, version: str) -> str:
    """Publish the version bump based on the exact commit used for the build."""
    tag = f"refs/tags/{version}"
    refs = remote_refs(tag)
    if tag in refs or refs.get(MAIN) != source:
        raise ReleaseVersionError(f"Tag {version} already exists or main changed since the build")
    if git("rev-parse", "HEAD") != source or git("status", "--porcelain", "-uno"):
        raise ReleaseVersionError("Expected a clean checkout of the build commit")

    write_version(VERSION_FILE_DEFAULT, version, expected_current=current)
    git("diff", "--check", "--", str(VERSION_FILE_DEFAULT))
    git("commit", "-m", f"chore: bump version to {version}", "--", str(VERSION_FILE_DEFAULT))
    git("push", "--atomic", "origin", f"HEAD:{MAIN}", f"HEAD:{tag}")
    return git("rev-parse", "HEAD")
