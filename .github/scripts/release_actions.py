"""Check external actions used by the PyPI workflow."""

import argparse
import re
import subprocess
from pathlib import Path

import yaml


WORKFLOW = Path(".github/workflows/pypi.yml")
PIN = re.compile(r"([\w.-]+/[\w.-]+)(?:/[^@\s]+)?@([0-9a-fA-F]{40})")
VERSION = re.compile(r"v?\d+\.\d+\.\d+")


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


def api(endpoint: str, query: str) -> list[str]:
    command = ["gh", "api", endpoint, "--paginate", "--jq", query]
    return subprocess.check_output(command, text=True).splitlines()


def review_pin(repo: str, sha: str, mode: str) -> str:
    # Advisory ranges use versions. Resolve the pinned commit against upstream
    # tags, including annotated tags, independently of the workflow comments.
    rows = api(f"repos/{repo}/tags?per_page=100", ".[] | [.name, .commit.sha] | @tsv")
    tags = dict(row.split("\t") for row in rows)
    version = next(
        (tag for tag, commit in tags.items() if commit == sha and VERSION.fullmatch(tag)), None
    )
    if not version:
        return f"No upstream release tag matches `{repo}@{sha}`."

    package = f"{repo}@{version.removeprefix('v')}"
    endpoint = f"advisories?ecosystem=actions&affects={package}&is_withdrawn=false"
    alerts = []
    for kind in ("reviewed", "unreviewed", "malware"):
        alerts.extend(api(f"{endpoint}&type={kind}", ".[].html_url"))
    if mode == "advisories" and not alerts:
        return ""

    (latest,) = api(f"repos/{repo}/releases/latest", ".tag_name")
    if tags[latest] == sha and not alerts:
        return ""
    reason = ", ".join(alerts) or "New release"
    release = f"[{latest}](https://github.com/{repo}/releases/tag/{latest})"
    return f"{reason} — `{repo}@{sha}` ({version}), latest {release} at `{tags[latest]}`."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", choices=("advisories", "updates"))
    args = parser.parse_args()
    pins = action_pins()
    print(f"Checked {len(pins)} distinct external action pins in {WORKFLOW}.")
    if not args.review:
        return

    findings = []
    for repo, sha in sorted(pins):
        try:
            finding = review_pin(repo, sha, args.review)
        except (subprocess.CalledProcessError, KeyError) as exc:
            finding = f"Could not check `{repo}@{sha}` ({exc})."
        if finding:
            findings.append(f"- {finding}")
    if findings:
        print("\n### Action pins to review\n", *findings, sep="\n")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
