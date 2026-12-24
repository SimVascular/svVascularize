"""Check external actions used by the PyPI workflow."""

import re
from pathlib import Path

import yaml


WORKFLOW = Path(".github/workflows/pypi.yml")
PIN = re.compile(r"([\w.-]+/[\w.-]+)(?:/[^@\s]+)?@([0-9a-fA-F]{40})")


def action_pins() -> set[tuple[str, str]]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    pins = set()
    for name, job in workflow["jobs"].items():
        for entry in [job, *job.get("steps", [])]:
            ref = entry.get("uses")
            if ref is None or ref.startswith("./"):
                continue
            match = PIN.fullmatch(ref)
            if not match:
                raise SystemExit(f"{WORKFLOW} ({name}): pin {ref!r} to a full commit SHA")
            pins.add((match[1], match[2].lower()))
    return pins


if __name__ == "__main__":
    print(f"Checked {len(action_pins())} distinct external action pins in {WORKFLOW}.")
