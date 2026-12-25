"""Check external actions used by the PyPI workflow."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml


WORKFLOW = Path(".github/workflows/pypi.yml")
ACTION = re.compile(r"([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)(?:/[^@\s]+)?@([^@\s]+)")
SHA = re.compile(r"[0-9a-fA-F]{40}")
VERSION = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


def external_actions(workflow: dict, *, strict: bool = False):
    for name, job in workflow["jobs"].items():
        for entry in [job, *job.get("steps", [])]:
            ref = entry.get("uses")
            if ref is None or ref.startswith("./"):
                continue
            match = ACTION.fullmatch(ref)
            if not match or (strict and not SHA.fullmatch(match[2])):
                raise ValueError(f"{WORKFLOW} ({name}): pin {ref!r} to a full commit SHA")
            repo, revision = match.groups()
            yield entry, repo, revision.lower() if SHA.fullmatch(revision) else revision


def action_pins(text: str, *, strict: bool = True) -> set[tuple[str, str]]:
    return {(repo, ref) for _, repo, ref in external_actions(yaml.safe_load(text), strict=strict)}


def verify_edits(update: dict) -> None:
    """Check the textual patch against the intended change to the parsed workflows."""
    from release_action_update import WORKFLOWS, updated_files

    edits = updated_files(update)
    for path in WORKFLOWS:
        text = Path(path).read_text(encoding="utf-8")
        expected = yaml.safe_load(text)
        for entry, repo, ref in external_actions(expected):
            if repo == update["repo"] and ref == update["ref"]:
                entry["uses"] = entry["uses"].rsplit("@", 1)[0] + "@" + update["sha"]
        if yaml.safe_load(edits.get(path, text)) != expected:
            raise ValueError(f"Could not isolate the action change in {path}")


def api(endpoint: str, query: str) -> list[str]:
    command = ["gh", "api", endpoint, "--paginate", "--jq", query]
    for attempt in range(3):
        try:
            return subprocess.check_output(command, text=True, timeout=60).splitlines()
        except subprocess.SubprocessError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def advisories(repo: str, tag: str) -> dict[str, str]:
    package = f"{repo}@{tag.removeprefix('v')}"
    endpoint = f"advisories?ecosystem=actions&affects={package}&is_withdrawn=false"
    query = (
        f'.[] | [.ghsa_id, (.vulnerabilities[] | select(.package.name == "{repo}") '
        '| .first_patched_version // "")] | @tsv'
    )
    alerts = {}
    for kind in ("reviewed", "unreviewed", "malware"):
        for row in api(f"{endpoint}&type={kind}", query):
            identifier, _, patched = row.partition("\t")
            alerts[identifier] = patched
    return alerts


def previous_pin(repo: str, versions: dict[str, str]) -> str | None:
    """Recover only an unambiguous, previously committed release of this action."""
    history = subprocess.check_output(["git", "log", "--format=%H", "--", WORKFLOW], text=True)
    for commit in history.splitlines()[1:]:
        text = subprocess.check_output(["git", "show", f"{commit}:{WORKFLOW}"], text=True)
        try:
            pins = {ref for owner, ref in action_pins(text, strict=False) if owner == repo}
        except (ValueError, yaml.YAMLError):
            continue
        if len(pins) == 1 and pins <= versions.keys():
            return versions[pins.pop()]
    return None


def release(repo: str, tag: str, sha: str) -> bool:
    """Require a published stable release and a verified commit at the same tag."""
    published = api(
        f"repos/{repo}/releases/tags/{tag}", "select(.draft or .prerelease | not) | .tag_name"
    )
    return published == [tag] and api(
        f"repos/{repo}/commits/{tag}", "select(.commit.verification.verified) | .sha"
    ) == [sha]


def review_pin(repo: str, ref: str, mode: str) -> dict | None:
    rows = api(f"repos/{repo}/tags?per_page=100", ".[] | [.name, .commit.sha] | @tsv")
    tags = dict(row.split("\t") for row in rows)
    versions = {sha: tag for tag, sha in tags.items() if VERSION.fullmatch(tag)}
    current = versions.get(ref)
    alerts = advisories(repo, current) if current else {}
    if current and not alerts and mode == "advisories":
        return None

    (latest,) = api(f"repos/{repo}/releases/latest", ".tag_name")
    if current and not alerts and tags[latest] == ref:
        return None

    if alerts:
        reason = ", ".join(f"https://github.com/advisories/{key}" for key in alerts)
    elif current:
        reason = "New release"
    else:
        reason = "No upstream release tag matches this pin" if SHA.fullmatch(ref) else "Floating reference"
    finding = dict(repo=repo, ref=ref, version=current, reason=reason, alerts=list(alerts))
    candidates = []
    if not current:
        candidates.append(previous_pin(repo, versions))
    candidates.append(latest)
    candidates.extend(tag for tag in tags if tag.removeprefix("v") in alerts.values())
    for tag in dict.fromkeys(candidates):
        if not tag or not VERSION.fullmatch(tag):
            continue
        sha = tags[tag]
        if sha == ref or not SHA.fullmatch(sha):
            continue
        if current and version_number(tag) <= version_number(current):
            continue
        if not advisories(repo, tag) and release(repo, tag, sha):
            finding.update(tag=tag, sha=sha)
            break
    return finding


def version_number(tag: str) -> tuple[int, ...]:
    return tuple(map(int, VERSION.fullmatch(tag).groups()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", choices=("advisories", "updates"))
    args = parser.parse_args()
    pins = action_pins(WORKFLOW.read_text(encoding="utf-8"), strict=not args.review)
    print(f"Checked {len(pins)} distinct external action pins in {WORKFLOW}.")
    if not args.review:
        return

    findings = []
    updates = []
    issues = []
    for repo, ref in sorted(pins):
        try:
            finding = review_pin(repo, ref, args.review)
            if finding and "sha" in finding:
                verify_edits(finding)
        except (subprocess.SubprocessError, KeyError, ValueError, yaml.YAMLError) as exc:
            findings.append(f"- Could not check `{repo}@{ref}` ({exc}).")
            continue
        if not finding:
            continue
        line = f"- {finding['reason']} — `{repo}@{ref}`"
        if "sha" in finding:
            tag = finding["tag"]
            line += f" → [{tag}](https://github.com/{repo}/releases/tag/{tag}) at `{finding['sha']}`."
            updates.append(finding)
        else:
            line += " — no verified replacement."
            if finding["alerts"]:
                issues.append(finding)
        findings.append(line)

    if findings:
        print("\n### Action pins to review\n", *findings, sep="\n")
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                for name, items in (("updates", updates), ("issues", issues)):
                    if items:
                        print(f"{name}={json.dumps(items)}", file=output)
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
