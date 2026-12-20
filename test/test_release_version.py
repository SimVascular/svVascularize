"""Exercise the release checks with small, synthetic distributions."""

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github" / "scripts"))
import release_version as release


VERSION = "0.0.57"
PLATFORMS = (
    "macosx_11_0_universal2",
    "win_amd64",
    "manylinux_2_24_x86_64.manylinux_2_28_x86_64",
    "manylinux_2_17_aarch64.manylinux2014_aarch64",
    "musllinux_1_2_x86_64",
    "musllinux_1_2_aarch64",
)


def write_wheel(directory, project, tags):
    stem = f"{project}-{VERSION}"
    with zipfile.ZipFile(directory / f"{stem}-{tags}.whl", "w") as wheel:
        wheel.writestr(f"{stem}.dist-info/METADATA", f"Name: {project}\nVersion: {VERSION}\n")
        if project == "svv":
            wheel.writestr("svv/__init__.py", f'__version__ = "{VERSION}"\n')


@pytest.fixture
def dist(tmp_path):
    for platform in PLATFORMS:
        write_wheel(tmp_path, "svv", f"py3-none-{platform}")
        for minor in range(9, 14):
            write_wheel(tmp_path, "svv_accelerated", f"cp3{minor}-cp3{minor}-{platform}")

    with tarfile.open(tmp_path / f"svv-{VERSION}.tar.gz", "w:gz") as archive:
        for name, content in (
            ("PKG-INFO", f"Name: svv\nVersion: {VERSION}\n"),
            ("svv/__init__.py", f'__version__ = "{VERSION}"\n'),
        ):
            member = tarfile.TarInfo(f"svv-{VERSION}/{name}")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content.encode()))
    return tmp_path


def test_complete_release(dist):
    assert len(release.inspect_artifacts(dist, VERSION)) == 37


@pytest.mark.parametrize("pattern", ["*.tar.gz", "svv-*win*.whl", "*cp311*musllinux*aarch64.whl"])
def test_missing_distribution(dist, pattern):
    next(dist.glob(pattern)).unlink()
    with pytest.raises(release.ReleaseVersionError, match="Missing"):
        release.inspect_artifacts(dist, VERSION)


def test_duplicate_platform_cannot_mask_missing_platform(dist):
    next(dist.glob("svv-*win*.whl")).unlink()
    write_wheel(dist, "svv", "py3-none-macosx_12_0_universal2")
    with pytest.raises(release.ReleaseVersionError, match="Duplicate"):
        release.inspect_artifacts(dist, VERSION)


@pytest.mark.parametrize(
    "replacement",
    [
        "svv-0.0.58-py3-none-win_amd64.whl",
        "svv_accelerated-0.0.57-py3-none-win_amd64.whl",
        "svv-0.0.57-cp39-cp39-win_amd64.whl",
        "svv-0.0.57-py3-none-win_amd64.musllinux_1_2_aarch64.whl",
    ],
)
def test_unexpected_wheel_filename(dist, replacement):
    next(dist.glob("svv-*win*.whl")).rename(dist / replacement)
    with pytest.raises(release.ReleaseVersionError, match="Unexpected"):
        release.inspect_artifacts(dist, VERSION)


def test_mixed_versions_are_rejected(dist):
    with pytest.raises(release.ReleaseVersionError, match="Expected version"):
        release.inspect_artifacts(dist, "0.0.58")


def test_unrelated_artifact_is_rejected(dist):
    (dist / "debug.log").touch()
    with pytest.raises(release.ReleaseVersionError, match="Unexpected release artifact"):
        release.inspect_artifacts(dist, VERSION)


@pytest.mark.parametrize("index, host", [("testpypi", "test.pypi.org"), ("pypi", "pypi.org")])
def test_verify_both_projects_on_selected_index(dist, monkeypatch, index, host):
    requests = []

    def fake_index(request, timeout):
        requests.append(request.full_url)
        pattern = "svv_accelerated-*" if "/svv-accelerated/" in request.full_url else "svv-*"
        data = {"urls": [{"filename": path.name} for path in dist.glob(pattern)]}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(release.urllib.request, "urlopen", fake_index)
    args = ["verify-pypi", "--index", index, "--dist", str(dist), "--version", VERSION]
    assert release.main([*args, "--attempts", "1"]) == 0
    assert requests == [
        f"https://{host}/pypi/svv/{VERSION}/json",
        f"https://{host}/pypi/svv-accelerated/{VERSION}/json",
    ]


def test_index_missing_accelerator_is_not_success(dist, monkeypatch):
    def partial(index, project, version):
        return {p.name for p in dist.glob("svv-*")} if project == "svv" else set()

    monkeypatch.setattr(release, "_fetch_pypi_files", partial)
    with pytest.raises(release.ReleaseVersionError, match="svv-accelerated missing"):
        release.verify_pypi(dist, VERSION, index="testpypi", attempts=1)


def test_build_only_is_not_an_index():
    with pytest.raises(SystemExit) as exit_info:
        release.main(["verify-pypi", "--index", "build-only", "--version", VERSION])
    assert exit_info.value.code == 2


@pytest.mark.parametrize("occupied", [None, "svv", "svv-accelerated"])
def test_new_run_requires_unused_version_for_both_projects(monkeypatch, occupied):
    def fetch(index, project, version):
        assert index == "testpypi"
        assert version == VERSION
        return {"existing.whl"} if project == occupied else set()

    monkeypatch.setattr(release, "_fetch_pypi_files", fetch)
    status = release.main(["check-version", "--index", "testpypi", "--version", VERSION])
    assert status == (0 if occupied is None else 1)


@pytest.mark.parametrize("response", [b"not JSON", b"{}", b'{"urls": [{}]}'])
def test_invalid_index_response_is_not_an_available_version(monkeypatch, response):
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(response))
    assert release.main(["check-version", "--index", "pypi", "--version", VERSION]) == 1


def test_installed_wheel_cannot_use_a_system_executable(tmp_path):
    from validate_installed_tools import bundled_tool

    root = tmp_path / "svv"
    root.mkdir()
    external = tmp_path / "tool"
    external.touch()
    bundled = root / "tool"
    with pytest.raises(FileNotFoundError, match="Missing packaged"):
        bundled_tool(root, "tool", [external, bundled])
    bundled.touch()
    assert bundled_tool(root, "tool", [external, bundled]) == bundled
