"""Exercise the release checks with small, synthetic distributions."""

import io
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
