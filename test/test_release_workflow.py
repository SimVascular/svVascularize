"""Run the release workflow's Bash steps locally without a runner or upload access."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="Workflow tests use PyYAML")
ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/pypi.yml"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="Release jobs use Bash")


@pytest.fixture(scope="module")
def workflow():
    # Keep the "on" key and expression strings in their original form.
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def script(workflow, job, step_id):
    steps = workflow["jobs"][job]["steps"]
    return next(step["run"] for step in steps if step.get("id") == step_id)


def plan(workflow, tmp_path, **overrides):
    # Use a known starting version without modifying the checkout.
    scripts = tmp_path / ".github/scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / ".github/scripts/release_version.py", scripts)
    (tmp_path / "svv").mkdir()
    (tmp_path / "svv/__init__.py").write_text('__version__ = "1.2.3"\n')
    output = tmp_path / "outputs"
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REPOSITORY": "SimVascular/svVascularize",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": "abc123",
        "GITHUB_RUN_ID": "20",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "DEFAULT_BRANCH": "main",
        "DESTINATION": "testpypi",
        "VERSION_BUMP": "patch",
        **overrides,
    }
    subprocess.run(
        [BASH, "-c", script(workflow, "prepare_release", "plan")],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


def test_manual_defaults(workflow):
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["destination"]["default"] == "testpypi"
    assert inputs["destination"]["options"] == ["build-only", "testpypi", "pypi"]
    assert inputs["version_bump"]["default"] == "patch"
    assert inputs["version_bump"]["options"] == ["patch", "minor", "major"]


def test_only_production_can_write_to_the_repository(workflow):
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    assert [
        name for name, job in jobs.items() if job.get("permissions", {}).get("contents") == "write"
    ] == ["github_release"]
    assert "validate" in jobs["publish"]["needs"]
    assert "publish" in jobs["github_release"]["needs"]
    assert "github.event_name == 'workflow_dispatch'" in jobs["publish"]["if"]
    assert "needs.prepare_release.outputs.destination == 'pypi'" in jobs["github_release"]["if"]
    assert "testpypi" not in jobs["github_release"]["if"]


@pytest.mark.parametrize("destination", ["pypi", "testpypi"])
@pytest.mark.parametrize(
    "bump, expected", [("patch", "1.2.4"), ("minor", "1.3.0"), ("major", "2.0.0")]
)
def test_upload_versions(workflow, tmp_path, destination, bump, expected):
    assert plan(workflow, tmp_path, DESTINATION=destination, VERSION_BUMP=bump) == {
        "current_version": "1.2.3",
        "release_version": expected,
        "destination": destination,
    }


@pytest.mark.parametrize(
    "inputs",
    [
        {"GITHUB_EVENT_NAME": "pull_request", "DESTINATION": "pypi"},
        {"DESTINATION": "build-only", "GITHUB_REF": "refs/heads/feature"},
    ],
)
def test_builds_keep_the_checked_in_version(workflow, tmp_path, inputs):
    result = plan(workflow, tmp_path, **inputs)
    assert result["destination"] == "build-only"
    assert result["release_version"] == result["current_version"] == "1.2.3"


@pytest.mark.parametrize(
    "inputs",
    [
        {"GITHUB_REF": "refs/heads/feature"},
        {"GITHUB_REF": "refs/tags/main", "DESTINATION": "pypi"},
        {"GITHUB_REPOSITORY": "fork/svVascularize"},
        {"DESTINATION": "unknown"},
        {"VERSION_BUMP": "build"},
    ],
)
def test_unsafe_dispatch_stops_before_build(workflow, tmp_path, inputs):
    with pytest.raises(subprocess.CalledProcessError):
        plan(workflow, tmp_path, **inputs)
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("destination", ["pypi", "testpypi"])
@pytest.mark.parametrize("missing", [None, "SVV_TOKEN", "ACCEL_TOKEN"])
@pytest.mark.parametrize("attempt, validated", [("1", "1"), ("2", "1"), ("2", "2")])
def test_upload_routes_each_project_to_its_own_token(
    workflow, tmp_path, destination, missing, attempt, validated
):
    (tmp_path / "dist").mkdir()
    for name in ("svv-1.whl", "svv-1.tar.gz", "svv_accelerated-1.whl"):
        (tmp_path / "dist" / name).touch()
    # Empty PATH ensures that no external uploader can run, even if the command changes.
    stub = 'python() { echo "$TWINE_PASSWORD $*" >> calls; }\n'
    env = {"PATH": "", "SVV_TOKEN": "base", "ACCEL_TOKEN": "accel", "DESTINATION": destination}
    env["GITHUB_RUN_ATTEMPT"] = attempt
    env["VALIDATED_ATTEMPT"] = validated
    if missing:
        env[missing] = ""
    result = subprocess.run(
        [BASH, "-c", stub + script(workflow, "publish", "upload")],
        cwd=tmp_path,
        env=env,
        check=False,
    )
    calls = tmp_path / "calls"
    if missing:
        assert result.returncode != 0
        assert not calls.exists()
    else:
        assert result.returncode == 0
        command = f"-m twine upload --non-interactive --repository {destination}"
        if attempt != validated:
            command += " --skip-existing"
        assert calls.read_text().splitlines() == [
            f"accel {command} dist/svv_accelerated-1.whl",
            f"base {command} dist/svv-1.whl dist/svv-1.tar.gz",
        ]
