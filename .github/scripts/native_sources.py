"""Stage verified native tool archives for extraction."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional
from urllib.request import urlopen


MANIFEST = Path(__file__).resolve().parents[2] / "native_sources.json"


def _trusted_source(tool: str, version: str) -> tuple[str, str]:
    if tool == "TetGen CLI" and "SVV_TETGEN_CLI_URL" in os.environ:
        url = os.environ["SVV_TETGEN_CLI_URL"].strip()
        origin = "SVV_TETGEN_CLI_SHA256"
        expected = os.environ.get(origin)
    else:
        sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
        try:
            source = sources[tool][version]
        except KeyError:
            raise ValueError(f"No trusted source for {tool} v{version} in {MANIFEST.name}") from None
        url = source.get("url")
        origin = MANIFEST.name
        expected = source.get("sha256")

    if not isinstance(url, str) or not url:
        raise ValueError(f"Missing source URL for {tool} v{version}")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(f"Missing or invalid SHA-256 for {tool} v{version} in {origin}")
    return url, expected.lower()


def download_source(tool: str, version: str, destination: Path, *, cache: Optional[Path] = None) -> None:
    url, expected = _trusted_source(tool, version)
    if cache is not None and cache.exists():
        if not cache.is_file():
            raise ValueError(f"Expected a regular archive file at {cache}")
        response = cache.open("rb")
    else:
        print(f"Downloading {tool} v{version}...", flush=True)
        response = urlopen(url)

    # Extract the bytes we hash, even if the cache changes during the build.
    digest = hashlib.sha256()
    with response, destination.open("wb") as archive:
        while chunk := response.read(1024 * 1024):
            archive.write(chunk)
            digest.update(chunk)

    actual = digest.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {tool} v{version}: expected {expected}, got {actual}")
