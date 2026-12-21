#!/usr/bin/env python3
"""Calculate release versions and validate release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from email.parser import BytesParser
from pathlib import Path


VERSION_FILE_DEFAULT = Path("svv/__init__.py")
SUPPORTED_PROJECTS = {"svv", "svv-accelerated"}
INDEX_HOSTS = {"pypi": "pypi.org", "testpypi": "test.pypi.org"}
# Several compatible deployment targets can appear on one wheel. Each wheel
# still fills exactly one platform slot in the release matrix.
PLATFORM_TAGS = {
    "win_amd64": r"win_amd64",
    "macosx_universal2": r"macosx_\d+_\d+_universal2",
    "manylinux_x86_64": r"manylinux(?:2014|_\d+_\d+)_x86_64",
    "manylinux_aarch64": r"manylinux(?:2014|_\d+_\d+)_aarch64",
    "musllinux_x86_64": r"musllinux_\d+_\d+_x86_64",
    "musllinux_aarch64": r"musllinux_\d+_\d+_aarch64",
}
ACCELERATOR_TAGS = ("cp39", "cp310", "cp311", "cp312", "cp313")
VERSION_ASSIGNMENT = re.compile(
    r"^(?P<prefix>__version__\s*=\s*)(?P<quote>['\"])(?P<version>[^'\"]+)"
    r"(?P=quote)(?P<trailing>[ \t]*)(?:\r)?$",
    re.MULTILINE,
)
RELEASE_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


class ReleaseVersionError(RuntimeError):
    """Raised when release version data is invalid or inconsistent."""


class IndexRequestError(ReleaseVersionError):
    """The index has not returned the requested release data yet."""


@dataclass(frozen=True)
class Artifact:
    path: Path
    project: str
    version: str


@dataclass(frozen=True)
class ReleaseManifest:
    version: str
    sha256: dict[str, dict[str, str]]

    @classmethod
    def from_artifacts(cls, artifacts: list[Artifact]) -> ReleaseManifest:
        hashes: dict[str, dict[str, str]] = {project: {} for project in SUPPORTED_PROJECTS}
        for artifact in artifacts:
            digest = hashlib.sha256()
            with artifact.path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
            hashes[artifact.project][artifact.path.name] = digest.hexdigest()
        return cls(artifacts[0].version, hashes)

    def as_bytes(self) -> bytes:
        return (json.dumps(asdict(self), indent=2, sort_keys=True) + "\n").encode("utf-8")

    def verify(self, path: Path) -> None:
        # Compare the complete canonical document, including both projects and the version.
        if path.read_bytes() != self.as_bytes():
            raise ReleaseVersionError(f"Distributions do not match the SHA-256 manifest {path}")


def _version_match(version: str) -> re.Match[str]:
    match = RELEASE_VERSION.fullmatch(version)
    if match is None:
        raise ReleaseVersionError(
            f"Expected a three-component numeric version, found {version!r}"
        )
    return match


def _version_assignment(text: str, source: str | Path) -> re.Match[str]:
    matches = list(VERSION_ASSIGNMENT.finditer(text))
    if len(matches) != 1:
        raise ReleaseVersionError(
            f"Expected exactly one __version__ assignment in {source}, found {len(matches)}"
        )
    _version_match(matches[0].group("version"))
    return matches[0]


def read_version(path: Path = VERSION_FILE_DEFAULT) -> str:
    return _version_assignment(path.read_text(encoding="utf-8"), path).group("version")


def bump_version(version: str, part: str) -> str:
    major, minor, patch = map(int, _version_match(version).groups())

    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ReleaseVersionError(f"Unsupported version increment: {part!r}")


def write_version(
    path: Path,
    version: str,
    *,
    expected_current: str | None = None,
) -> None:
    _version_match(version)
    text = path.read_text(encoding="utf-8")
    match = _version_assignment(text, path)
    current = match.group("version")
    if expected_current is not None and current != expected_current:
        raise ReleaseVersionError(
            f"Expected {path} to contain version {expected_current}, found {current}"
        )

    updated = text[: match.start("version")] + version + text[match.end("version") :]
    path.write_text(updated, encoding="utf-8")


def _canonical_project_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_metadata(payload: bytes, source: str) -> tuple[str, str]:
    metadata = BytesParser().parsebytes(payload)
    name = metadata.get("Name")
    version = metadata.get("Version")
    if not name or not version:
        raise ReleaseVersionError(f"Missing Name or Version metadata in {source}")
    return _canonical_project_name(name), version


def _check_runtime_version(payload: bytes, source: str, version: str) -> None:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReleaseVersionError(f"Unable to decode {source} as UTF-8") from exc
    runtime = _version_assignment(text, source).group("version")
    if runtime != version:
        raise ReleaseVersionError(
            f"Runtime version {runtime} does not match metadata version {version} in {source}"
        )


def _inspect_wheel(path: Path) -> Artifact:
    with zipfile.ZipFile(path) as archive:
        metadata_files = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_files) != 1:
            raise ReleaseVersionError(
                f"Expected one METADATA file in {path.name}, found {len(metadata_files)}"
            )
        project, version = _parse_metadata(
            archive.read(metadata_files[0]), f"{path.name}:{metadata_files[0]}"
        )
        if project == "svv":
            init_name = "svv/__init__.py"
            if init_name not in archive.namelist():
                raise ReleaseVersionError(f"Missing {init_name} in {path.name}")
            _check_runtime_version(archive.read(init_name), f"{path.name}:{init_name}", version)
    return Artifact(path=path, project=project, version=version)


def _inspect_sdist(path: Path) -> Artifact:
    with tarfile.open(path, mode="r:gz") as archive:
        files = [member for member in archive.getmembers() if member.isfile()]
        metadata_files = [
            member for member in files if member.name.endswith("/PKG-INFO")
        ]
        if not metadata_files:
            raise ReleaseVersionError(f"Missing PKG-INFO in {path.name}")
        metadata_member = min(metadata_files, key=lambda member: member.name.count("/"))
        metadata_stream = archive.extractfile(metadata_member)
        if metadata_stream is None:
            raise ReleaseVersionError(
                f"Unable to read {metadata_member.name} from {path.name}"
            )
        project, version = _parse_metadata(
            metadata_stream.read(), f"{path.name}:{metadata_member.name}"
        )
        if project == "svv":
            init_files = [
                member for member in files if member.name.endswith("/svv/__init__.py")
            ]
            if len(init_files) != 1:
                raise ReleaseVersionError(
                    f"Expected one svv/__init__.py in {path.name}, found {len(init_files)}"
                )
            init_stream = archive.extractfile(init_files[0])
            if init_stream is None:
                raise ReleaseVersionError(
                    f"Unable to read {init_files[0].name} from {path.name}"
                )
            _check_runtime_version(init_stream.read(), f"{path.name}:{init_files[0].name}", version)
    return Artifact(path=path, project=project, version=version)


def _wheel_target(artifact: Artifact) -> str:
    filename = artifact.path.name
    parts = filename.removesuffix(".whl").split("-")
    if len(parts) != 5 or parts[:2] != [artifact.project.replace("-", "_"), artifact.version]:
        raise ReleaseVersionError(f"Unexpected wheel filename for its metadata: {filename}")

    python, abi, tags = parts[2:]
    for platform, pattern in PLATFORM_TAGS.items():
        if all(re.fullmatch(pattern, tag) for tag in tags.split(".")):
            return f"{artifact.project}-{python}-{abi}-{platform}"
    raise ReleaseVersionError(f"Unexpected platform tags in {filename}")


def inspect_artifacts(dist_dir: Path, expected_version: str) -> list[Artifact]:
    _version_match(expected_version)
    paths = sorted(dist_dir.iterdir())
    if not paths:
        raise ReleaseVersionError(f"No wheel or source artifacts found in {dist_dir}")

    required = {f"svv-{expected_version}.tar.gz"}
    for platform in PLATFORM_TAGS:
        required.add(f"svv-py3-none-{platform}")
        for tag in ACCELERATOR_TAGS:
            required.add(f"svv-accelerated-{tag}-{tag}-{platform}")

    present: set[str] = set()
    artifacts: list[Artifact] = []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ReleaseVersionError(f"Expected a regular distribution file: {path.name}")
        if path.name.endswith(".whl"):
            artifact = _inspect_wheel(path)
            target = _wheel_target(artifact)
        elif path.name == f"svv-{expected_version}.tar.gz":
            artifact = _inspect_sdist(path)
            if artifact.project != "svv":
                raise ReleaseVersionError(f"Unexpected source package in {path.name}")
            target = path.name
        else:
            raise ReleaseVersionError(f"Unexpected release artifact: {path.name}")
        if artifact.project not in SUPPORTED_PROJECTS:
            raise ReleaseVersionError(
                f"Unexpected project {artifact.project!r} in {artifact.path.name}"
            )
        if artifact.version != expected_version:
            raise ReleaseVersionError(
                f"Expected version {expected_version}, found {artifact.version} in "
                f"{artifact.path.name}"
            )
        if target not in required:
            raise ReleaseVersionError(f"Unexpected release target: {path.name}")
        if target in present:
            raise ReleaseVersionError(f"Duplicate release target: {target}")
        present.add(target)
        artifacts.append(artifact)

    missing = sorted(required - present)
    if missing:
        raise ReleaseVersionError(f"Missing required release artifacts: {', '.join(missing)}")
    return artifacts


def _index_json(index: str, *parts: str) -> dict | None:
    path = "/".join(urllib.parse.quote(part, safe="") for part in parts)
    url = f"https://{INDEX_HOSTS[index]}/{path}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "svv-release-workflow"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise IndexRequestError(f"{url} returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise IndexRequestError(f"Unable to query {url}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReleaseVersionError(f"Invalid JSON object from {url}")
    return payload


def _fetch_pypi_files(index: str, project: str, version: str) -> dict[str, str]:
    payload = _index_json(index, "pypi", project, version, "json")
    if payload is None:
        return {}
    files = payload.get("urls")
    if not isinstance(files, list):
        raise ReleaseVersionError(f"Invalid distribution list for {project} {version} on {index}")
    published = {}
    for item in files:
        name = item.get("filename") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name or name in published:
            raise ReleaseVersionError(
                f"Invalid or duplicate filename for {project} on {index}: {name!r}"
            )
        digests = item.get("digests")
        digest = digests.get("sha256") if isinstance(digests, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ReleaseVersionError(f"Invalid SHA-256 for {name} on {index}")
        published[name] = digest.lower()
    return published


def _missing_files(index: str, manifest: ReleaseManifest) -> dict[str, set[str]]:
    missing = {}
    for project, expected in sorted(manifest.sha256.items()):
        published = _fetch_pypi_files(index, project, manifest.version)
        for name, digest in published.items():
            if name not in expected:
                raise ReleaseVersionError(f"Unexpected file for {project} on {index}: {name}")
            if digest != expected[name]:
                raise ReleaseVersionError(f"SHA-256 mismatch for {name} on {index}")
        missing[project] = expected.keys() - published.keys()
    return missing


def _verify_provenance(index: str, artifact: Artifact) -> None:
    # Keep build and version selection independent of the release verifier.
    import pypi_attestations as attestations

    name = artifact.path.name
    data = _index_json(index, "integrity", artifact.project, artifact.version, name, "provenance")
    if data is None:
        raise IndexRequestError(f"Missing provenance for {name} on {index}")

    expected = attestations.GitHubPublisher(
        repository="SimVascular/svVascularize", workflow="pypi.yml", environment=index
    )
    try:
        provenance = attestations.Provenance.model_validate(data)
        distribution = attestations.Distribution.from_file(artifact.path)
        for bundle in provenance.attestation_bundles:
            if bundle.publisher != expected:
                continue
            for attestation in bundle.attestations:
                predicate, _ = attestation.verify(expected, distribution)
                if predicate == attestations.AttestationType.PYPI_PUBLISH_V1:
                    return
    except (ValueError, attestations.AttestationError) as exc:
        raise ReleaseVersionError(f"Invalid provenance for {name} on {index}: {exc}") from exc
    raise ReleaseVersionError(f"No matching publish provenance for {name} on {index}")


def _wait_for_index(
    index: str,
    manifest: ReleaseManifest,
    *,
    required_projects: set[str],
    provenance: list[Artifact] | None = None,
    attempts: int = 12,
    delay: float = 5.0,
) -> dict[str, set[str]]:
    if attempts < 1:
        raise ReleaseVersionError("PyPI verification attempts must be at least 1")
    pending = list(provenance or [])
    for attempt in range(1, attempts + 1):
        try:
            missing = _missing_files(index, manifest)
            problems = [
                f"{project} missing: {', '.join(sorted(names))}"
                for project, names in missing.items()
                if project in required_projects and names
            ]
            if problems:
                raise IndexRequestError("; ".join(problems))
            # Retry delayed index entries without checking signed files twice.
            while pending:
                _verify_provenance(index, pending[-1])
                pending.pop()
            return missing
        except IndexRequestError as exc:
            if attempt == attempts:
                raise ReleaseVersionError(
                    f"Unable to verify {manifest.version} on {index} after {attempts} attempts: {exc}"
                ) from exc
            print(f"{index} verification attempt {attempt}/{attempts} incomplete: {exc}", flush=True)
            time.sleep(delay)


def stage_upload(
    dist_dir: Path,
    expected_version: str,
    *,
    index: str,
    project: str,
    manifest_path: Path,
    upload_dir: Path,
) -> None:
    artifacts = inspect_artifacts(dist_dir, expected_version)
    manifest = ReleaseManifest.from_artifacts(artifacts)
    manifest.verify(manifest_path)

    # Check both projects before staging either. svv[accel] needs every matching wheel.
    missing = _wait_for_index(
        index, manifest, required_projects={"svv-accelerated"} if project == "svv" else set()
    )
    # Always start with a new directory so stale files cannot be uploaded on a retry.
    upload_dir.mkdir()
    for name in sorted(missing[project]):
        shutil.copyfile(dist_dir / name, upload_dir / name)
    print(f"Staged {len(missing[project])} missing files for {project} {expected_version} on {index}")


def verify_pypi(
    dist_dir: Path,
    expected_version: str,
    *,
    index: str = "pypi",
    attempts: int = 12,
    delay: float = 5.0,
    require_provenance: bool = False,
    manifest_path: Path | None = None,
) -> ReleaseManifest:
    artifacts = inspect_artifacts(dist_dir, expected_version)
    manifest = ReleaseManifest.from_artifacts(artifacts)
    if manifest_path is not None:
        manifest.verify(manifest_path)
    _wait_for_index(
        index,
        manifest,
        required_projects=SUPPORTED_PROJECTS,
        provenance=artifacts if require_provenance else None,
        attempts=attempts,
        delay=delay,
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    current = subparsers.add_parser("current", help="Print the current source version")
    current.add_argument("--path", type=Path, default=VERSION_FILE_DEFAULT)

    next_version = subparsers.add_parser("next", help="Print the next release version")
    next_version.add_argument("--path", type=Path, default=VERSION_FILE_DEFAULT)
    next_version.add_argument(
        "--bump", choices=("patch", "minor", "major"), required=True
    )

    set_version = subparsers.add_parser("set", help="Update the source version")
    set_version.add_argument("--path", type=Path, default=VERSION_FILE_DEFAULT)
    set_version.add_argument("--version", required=True)
    set_version.add_argument("--expected-current")

    check_version = subparsers.add_parser(
        "check-version", help="Reject a fresh build of a version already on the selected index"
    )
    check_version.add_argument("--index", choices=tuple(INDEX_HOSTS), required=True)
    check_version.add_argument("--version", required=True)

    verify_dist = subparsers.add_parser(
        "verify-dist", help="Validate built artifact names and embedded versions"
    )
    verify_dist.add_argument("--dist", type=Path, default=Path("dist"))
    verify_dist.add_argument("--version", required=True)
    manifest = verify_dist.add_mutually_exclusive_group()
    manifest.add_argument("--write-manifest", type=Path, help="Save the validated SHA-256 hashes")
    manifest.add_argument("--manifest", type=Path, help="Check against a saved release manifest")

    stage = subparsers.add_parser(
        "stage-upload", help="Check both projects and stage only missing distributions"
    )
    stage.add_argument("--index", choices=tuple(INDEX_HOSTS), required=True)
    stage.add_argument("--project", choices=sorted(SUPPORTED_PROJECTS), required=True)
    stage.add_argument("--version", required=True)
    stage.add_argument("--dist", type=Path, default=Path("dist"))
    stage.add_argument("--manifest", type=Path, required=True)
    stage.add_argument("--upload-dir", type=Path, default=Path("upload"))

    verify_index = subparsers.add_parser(
        "verify-pypi", help="Require exact filenames and SHA-256 hashes for both packages"
    )
    verify_index.add_argument("--index", choices=tuple(INDEX_HOSTS), default="pypi")
    verify_index.add_argument("--dist", type=Path, default=Path("dist"))
    verify_index.add_argument("--version", required=True)
    verify_index.add_argument("--manifest", type=Path, help="Check the original release manifest")
    verify_index.add_argument("--attempts", type=int, default=12)
    verify_index.add_argument("--delay", type=float, default=5.0)
    verify_index.add_argument(
        "--require-provenance",
        action="store_true",
        help="Verify each file's publish attestation against the expected GitHub publisher",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "current":
            print(read_version(args.path))
        elif args.command == "next":
            print(bump_version(read_version(args.path), args.bump))
        elif args.command == "set":
            write_version(
                args.path,
                args.version,
                expected_current=args.expected_current,
            )
            print(args.version)
        elif args.command == "check-version":
            _version_match(args.version)
            for project in sorted(SUPPORTED_PROJECTS):
                if _fetch_pypi_files(args.index, project, args.version):
                    raise ReleaseVersionError(
                        f"{project} {args.version} already has files on {args.index}. "
                        "For an interrupted release, retry the original run's failed jobs."
                    )
        elif args.command == "verify-dist":
            artifacts = inspect_artifacts(args.dist, args.version)
            if args.write_manifest:
                if args.write_manifest.resolve().is_relative_to(args.dist.resolve()):
                    raise ReleaseVersionError("Save the manifest outside the distribution directory")
                manifest = ReleaseManifest.from_artifacts(artifacts)
                with args.write_manifest.open("xb") as output:
                    output.write(manifest.as_bytes())
            elif args.manifest:
                ReleaseManifest.from_artifacts(artifacts).verify(args.manifest)
            print(f"Validated {len(artifacts)} release artifacts for {args.version}")
        elif args.command == "stage-upload":
            stage_upload(
                args.dist,
                args.version,
                index=args.index,
                project=args.project,
                manifest_path=args.manifest,
                upload_dir=args.upload_dir,
            )
        elif args.command == "verify-pypi":
            verify_pypi(
                args.dist,
                args.version,
                index=args.index,
                attempts=args.attempts,
                delay=args.delay,
                require_provenance=args.require_provenance,
                manifest_path=args.manifest,
            )
            checks = "artifacts and provenance" if args.require_provenance else "artifacts"
            print(f"Verified all {args.version} release {checks} on {args.index}")
        else:  # pragma: no cover - argparse restricts command values
            raise ReleaseVersionError(f"Unsupported command: {args.command}")
    except (OSError, ReleaseVersionError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
