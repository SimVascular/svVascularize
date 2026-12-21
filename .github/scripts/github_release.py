"""Record a verified PyPI release in Git and on GitHub."""

from __future__ import annotations

import subprocess

from release_version import VERSION_FILE_DEFAULT, ReleaseVersionError, write_version

MAIN = "refs/heads/main"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def remote_refs(tag: str) -> tuple[str, str | None]:
    """Return the remote main tip and the commit behind either kind of tag."""
    peeled = f"{tag}^{{}}"
    lines = git("ls-remote", "origin", MAIN, tag, peeled).splitlines()
    refs = {ref: sha for sha, ref in (line.split() for line in lines)}
    if MAIN not in refs:
        raise ReleaseVersionError("Missing main branch on origin")
    return refs[MAIN], refs.get(peeled, refs.get(tag))


def record_version(source: str, current: str, version: str) -> str:
    """Publish the version bump based on the exact commit used for the build."""
    tag = f"refs/tags/{version}"
    tip, tagged = remote_refs(tag)
    if tagged is None and tip != source:
        raise ReleaseVersionError("main changed since the build. Reconcile the PyPI upload first.")
    if git("rev-parse", "HEAD") != source or git("status", "--porcelain", "-uno"):
        raise ReleaseVersionError("Expected a clean checkout of the build commit")

    write_version(VERSION_FILE_DEFAULT, version, expected_current=current)
    if tagged is not None:
        # The clean build checkout plus this bump is the entire expected release tree.
        git("fetch", "--no-tags", "origin", MAIN, tag)
        if (
            git("show", "-s", "--format=%P", tagged) != source
            or git("diff", "--name-only", tagged)
            or git("merge-base", tagged, tip) != tagged
        ):
            raise ReleaseVersionError(f"Tag {version} is not the expected version commit on main")
        return tagged

    git("diff", "--check", "--", str(VERSION_FILE_DEFAULT))
    git("commit", "-m", f"chore: bump version to {version}", "--", str(VERSION_FILE_DEFAULT))
    git("push", "--atomic", "origin", f"HEAD:{MAIN}", f"HEAD:{tag}")
    return git("rev-parse", "HEAD")
