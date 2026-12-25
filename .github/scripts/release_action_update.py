"""Propose verified changes to release action pins from the scheduled review."""

import base64
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


REPOSITORY = "SimVascular/svVascularize"
WORKFLOWS = (".github/workflows/pypi.yml", ".github/workflows/release-actions.yml")
COMMIT = """
mutation($input: CreateCommitOnBranchInput!) {
  createCommitOnBranch(input: $input) { commit { oid } }
}
"""


def api(path: str, method: str = "GET", **data):
    endpoint = path if path in ("graphql", "installation/repositories") else f"repos/{REPOSITORY}/{path}"
    command = ["gh", "api", endpoint, "--method", method]
    if data:
        command.extend(["--input", "-"])
    return json.loads(subprocess.check_output(command, input=json.dumps(data), text=True, timeout=60))


def updated_files(update: dict) -> dict[str, str]:
    """Change only matching uses lines, preserving YAML anchors, paths and quotes."""
    repo, ref = update["repo"], update["ref"]
    sha, tag = update["sha"], update["tag"]
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo) or not re.fullmatch(r"[\w./-]+", ref):
        raise ValueError("Invalid action reference")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
        raise ValueError("Expected a full commit SHA and a release version")
    match_ref = f"(?i:{ref})" if re.fullmatch(r"[0-9a-f]{40}", ref) else re.escape(ref)
    pattern = re.compile(
        rf"^([ \t]*(?:-[ \t]+)?uses:[ \t]*)(['\"]?)"
        rf"({re.escape(repo)}(?:/[^@\s]+)?@){match_ref}\2"
        r"(?:[ \t]+#[ \t]*v?\d+\.\d+\.\d+)?(?=[ \t]*(?:#|$))",
        re.MULTILINE,
    )
    files = {}
    for path in WORKFLOWS:
        text = Path(path).read_text(encoding="utf-8")
        changed = pattern.sub(rf"\g<1>\2\g<3>{sha}\2 # {tag}", text)
        if changed != text:
            files[path] = changed
    if WORKFLOWS[0] not in files:
        raise ValueError(f"No matching uses line for {repo}@{ref}")
    return files


def proposal(update: dict) -> str:
    repo, ref = update["repo"], update["ref"]
    tag, sha = update["tag"], update["sha"]
    return f"""## Current situation

{update['reason']} for `{repo}`.

## Release Notes

Update to [{tag}](https://github.com/{repo}/releases/tag/{tag}).

- Previous reference — `{ref}`
- Proposed commit — `{sha}`

## Documentation

[Release action review](https://github.com/SimVascular/svVascularize/blob/main/docs/PYPI_RELEASE.md#update-a-release-action)

## Testing

- [ ] Confirm `build-only` and `validate` pass for `svv` and `svv-accelerated`.
- [ ] Independently verify the upstream repository, release and commit before merging.

## Code of Conduct & Contributing Guidelines

- [ ] Follow the [Code of Conduct](https://github.com/SimVascular/.github/blob/main/CODE_OF_CONDUCT.md) and [Contributing Guidelines](https://github.com/SimVascular/.github/blob/main/CONTRIBUTING.md).
"""


def commit_files(branch: str, head: str, title: str, files: dict[str, str]) -> None:
    additions = [
        {"path": path, "contents": base64.b64encode(text.encode()).decode()}
        for path, text in files.items()
    ]
    # GitHub rejects the entire change if the branch moved during the review.
    change = {
        "branch": {"repositoryNameWithOwner": REPOSITORY, "branchName": branch},
        "expectedHeadOid": head,
        "message": {"headline": title},
        "fileChanges": {"additions": additions},
    }
    api("graphql", "POST", query=COMMIT, variables={"input": change})


def propose(update: dict) -> str:
    repo, ref = update["repo"], update["ref"]
    source = os.environ["GITHUB_SHA"]
    bot = os.environ["APP_SLUG"] + "[bot]"
    key = hashlib.sha256(ref.encode()).hexdigest()[:12]
    branch = f"security/{repo}-{key}"
    title = f"Pin {repo} to {update['tag']} for PyPI releases"
    body = proposal(update)
    files = updated_files(update)

    installation = api("installation/repositories")
    if installation["total_count"] != 1 or installation["repositories"][0]["full_name"] != REPOSITORY:
        raise SystemExit("The security App token must be scoped to this repository")
    if api("git/ref/heads/main")["object"]["sha"] != source:
        raise SystemExit("main advanced during the review")
    pulls = api(f"pulls?head=SimVascular:{branch}&base=main&state=all")
    pr = pulls[0] if pulls else None
    if pr and (pr["user"]["login"] != bot or pr["state"] != "open"):
        raise SystemExit(f"Review the existing pull request at {pr['html_url']}")

    refs = api(f"git/matching-refs/heads/{branch}")
    head = next(
        (item["object"]["sha"] for item in refs if item["ref"] == f"refs/heads/{branch}"), None
    )
    if not head:
        api("git/refs", "POST", ref=f"refs/heads/{branch}", sha=source)
        head = source
    elif head != source:
        diff = api(f"compare/{source}...{head}")
        commits = diff["commits"]
        if not commits or len(commits) != diff["total_commits"] or any(
            (commit["author"] or {}).get("login") != bot for commit in commits
        ):
            raise SystemExit(f"Refusing to replace manual edits on {branch}")
        for path in list(files):
            previous = api(f"contents/{path}?ref={head}")
            if base64.b64decode(previous["content"]) == files[path].encode():
                del files[path]
    if files:
        commit_files(branch, head, title, files)

    if not pr:
        pr = api("pulls", "POST", base="main", head=branch, title=title, body=body)
    elif pr["title"] != title:
        api(f"pulls/{pr['number']}", "PATCH", title=title, body=body)
    return pr["html_url"]


def track_advisories(findings: list[dict]) -> None:
    """Keep one open issue per affected action and advisory without a verified fix."""
    existing = {}
    page = 1
    while True:
        issues = api(f"issues?creator=github-actions%5Bbot%5D&state=open&per_page=100&page={page}")
        existing.update({issue["title"]: issue["html_url"] for issue in issues})
        if len(issues) < 100:
            break
        page += 1

    for finding in findings:
        repo, ref = finding["repo"], finding["ref"]
        for advisory in finding["alerts"]:
            title = f"Review {advisory} for {repo}"
            if title not in existing:
                body = (
                    f"https://github.com/advisories/{advisory} affects `{repo}@{ref}` "
                    f"({finding['version']}) in `pypi.yml`. No verified replacement was found.\n\n"
                    "Review the upstream guidance and decide whether to pause releases or "
                    "replace the action. Close this issue once the affected pin is removed."
                )
                existing[title] = api("issues", "POST", title=title, body=body)["html_url"]
            print(existing[title])


if __name__ == "__main__":
    if (
        os.environ["GITHUB_REPOSITORY"] != REPOSITORY
        or os.environ["GITHUB_REF"] != "refs/heads/main"
        or os.environ["GITHUB_EVENT_NAME"] != "schedule"
    ):
        raise SystemExit("Only scheduled reviews on main may propose updates")
    if "ISSUES" in os.environ:
        track_advisories(json.loads(os.environ["ISSUES"]))
    else:
        print(propose(json.loads(os.environ["UPDATE"])))
