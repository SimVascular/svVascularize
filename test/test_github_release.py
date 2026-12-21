"""Exercise release recording against a local Git remote."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github" / "scripts"))
import github_release as release


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@pytest.fixture
def repository(tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    git("init", "--bare", "--initial-branch=main", remote)
    monkeypatch.chdir(tmp_path)
    git("init", "--initial-branch=main")
    git("config", "user.name", "Release Test")
    git("config", "user.email", "release@example.org")
    git("config", "commit.gpgsign", "false")
    git("remote", "add", "origin", remote)
    Path("svv").mkdir()
    Path("svv/__init__.py").write_text('__version__ = "1.2.3"\n')
    git("add", "svv/__init__.py")
    git("commit", "-m", "Build source")
    git("push", "origin", "main")
    return git("rev-parse", "HEAD")


def test_rejected_tag_leaves_both_remote_refs_unchanged(repository):
    hook = Path("remote.git/hooks/update")
    hook.write_text('#!/bin/sh\ntest "$1" != refs/tags/1.2.4\n')
    hook.chmod(0o755)
    with pytest.raises(subprocess.CalledProcessError, match="push"):
        release.record_version(repository, "1.2.3", "1.2.4")
    assert git("ls-remote", "--refs", "origin") == f"{repository}\trefs/heads/main"


def test_retry_reuses_the_version_commit_after_main_advances(repository):
    commit = release.record_version(repository, "1.2.3", "1.2.4")
    assert git("ls-remote", "origin", "refs/tags/1.2.4").split()[0] == commit
    git("commit", "--allow-empty", "-m", "Subsequent work")
    git("push", "origin", "main")
    git("switch", "--detach", repository)
    before = git("ls-remote", "--refs", "origin")
    assert release.record_version(repository, "1.2.3", "1.2.4") == commit
    assert git("ls-remote", "--refs", "origin") == before


@pytest.mark.parametrize("conflict", ["wrong parent", "extra change", "off main"])
def test_retry_rejects_an_unrelated_tag(repository, conflict):
    if conflict == "wrong parent":
        git("commit", "--allow-empty", "-m", "Different parent")
    extra = "# Other changes\n" if conflict == "extra change" else ""
    Path("svv/__init__.py").write_text('__version__ = "1.2.4"\n' + extra)
    git("commit", "-am", "Conflicting release")
    git("push", "origin", "HEAD:refs/tags/1.2.4")
    if conflict != "off main":
        git("push", "origin", "main")
    git("switch", "--detach", repository)
    with pytest.raises(release.ReleaseVersionError, match="1.2.4"):
        release.record_version(repository, "1.2.3", "1.2.4")
