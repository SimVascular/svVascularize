"""Download native tool archives pinned in the source manifest."""

import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen


MANIFEST = Path(__file__).resolve().parents[2] / "native_sources.json"


def download_source(tool: str, version: str, destination: Path) -> None:
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    try:
        source = sources[tool][version]
    except KeyError:
        raise ValueError(f"No trusted source for {tool} v{version} in {MANIFEST.name}") from None

    expected = source.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(f"Missing or invalid SHA-256 for {tool} v{version} in {MANIFEST.name}")

    print(f"Downloading {tool} v{version}...", flush=True)
    digest = hashlib.sha256()
    with urlopen(source["url"]) as response, destination.open("wb") as archive:
        while chunk := response.read(1024 * 1024):
            archive.write(chunk)
            digest.update(chunk)

    actual = digest.hexdigest()
    if actual != expected.lower():
        raise RuntimeError(f"SHA-256 mismatch for {tool} v{version}: expected {expected}, got {actual}")
