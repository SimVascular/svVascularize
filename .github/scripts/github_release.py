"""Record a verified PyPI release in Git and on GitHub."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from release_version import (
    VERSION_FILE_DEFAULT,
    ReleaseManifest,
    ReleaseVersionError,
    verify_pypi,
    write_version,
)

MAIN = "refs/heads/main"
RELEASE_QUERY = """
query($owner: String!, $repo: String!, $tag: String!) {
  repository(owner: $owner, name: $repo) {
    release(tagName: $tag) {
      isDraft
      isPrerelease
      releaseAssets(first: 100) { totalCount nodes { name digest } }
    }
  }
}
"""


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


def gh(*args: str) -> str:
    return subprocess.check_output(["gh", *args], text=True).strip()


def get_release(version: str) -> dict | None:
    # Look up drafts as well as published releases, including the asset digests.
    response = gh(
        "api", "graphql", "-f", f"query={RELEASE_QUERY}",
        "-F", "owner={owner}", "-F", "repo={repo}", "-f", f"tag={version}",
    )
    return json.loads(response)["data"]["repository"]["release"]


def missing_assets(release: dict | None, manifest: ReleaseManifest) -> list[str]:
    if release is None or release["isPrerelease"]:
        raise ReleaseVersionError(f"Expected a production release for {manifest.version}")
    assets = release["releaseAssets"]
    if assets["totalCount"] != len(assets["nodes"]):
        raise ReleaseVersionError("Incomplete GitHub release asset list")

    missing = {
        name: f"sha256:{digest}"
        for files in manifest.sha256.values()
        for name, digest in files.items()
    }
    for asset in assets["nodes"]:
        name = asset["name"]
        if name not in missing:
            raise ReleaseVersionError(f"Unexpected GitHub release asset: {name}")
        if asset["digest"] != missing.pop(name):
            raise ReleaseVersionError(f"GitHub release asset SHA-256 mismatch: {name}")
    return sorted(missing)


def publish_release(commit: str, manifest: ReleaseManifest, dist: Path) -> None:
    version = manifest.version
    release = get_release(version)
    if release is None:
        gh(
            "release", "create", version, "--draft", "--verify-tag", "--target", commit,
            "--title", f"svv {version}", "--generate-notes",
        )
        release = get_release(version)

    missing = missing_assets(release, manifest)
    if missing:
        gh("release", "upload", version, *(str(dist / name) for name in missing))
        release = get_release(version)
        if missing_assets(release, manifest):
            raise ReleaseVersionError(f"GitHub release {version} is still missing assets")

    if remote_refs(f"refs/tags/{version}")[1] != commit:
        raise ReleaseVersionError(f"Tag {version} changed during the GitHub release")
    if release and release["isDraft"]:
        gh("release", "edit", version, "--tag", version, "--verify-tag", "--draft=false")


def main() -> None:
    # A retry of this job can reuse an earlier successful verification job.
    dist = Path("release/dist")
    version = os.environ["RELEASE_VERSION"]
    manifest = verify_pypi(dist, version, index="pypi", manifest_path=dist.parent / "manifest.json")
    commit = record_version(os.environ["GITHUB_SHA"], os.environ["CURRENT_VERSION"], version)
    print(f"Verified PyPI release {version}. Git tag points to {commit}.", flush=True)
    publish_release(commit, manifest, dist)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ReleaseVersionError, subprocess.CalledProcessError) as exc:
        sys.exit(f"GitHub release stopped: {exc}")
