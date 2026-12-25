# Releasing svVascularize

Open **Actions → Build and publish Python packages → Run workflow** in
`SimVascular/svVascularize`. Select `main` to check the release App or upload
packages. Both packages use the same source commit and version.

| Release mode | Version | Result |
| --- | --- | --- |
| `build-only` | Checked-in version | Validate and save the distributions on GitHub Actions. |
| `check-release-app` | Unchanged | Verify the release App's access without building or publishing packages. |
| `testpypi` (default) | Next version | Upload both packages to TestPyPI. Leave Git unchanged. |
| `pypi` | Next version | Upload both packages to PyPI and verify them before recording the version, tag and GitHub release. |

The next version comes from `svv/__init__.py`. Choose `patch` (default), `minor`
or `major`. For example, `0.0.57` becomes `0.0.58`, `0.1.0` or `1.0.0`.
Use the run ID and attempt in the job summary to distinguish builds.
A [wheel build number](https://packaging.python.org/en/latest/specifications/binary-distribution-format/#file-name-convention)
only distinguishes wheels and would leave the source distribution unchanged.

## Configure Trusted Publishing

Before the first upload, a repository administrator must configure both
[GitHub environments](https://github.com/SimVascular/svVascularize/settings/environments).
Before building, the workflow checks that the selected environment exists
and allows deployments only from `main`.

1. Create `testpypi` and `pypi`. For each, set **Deployment branches and tags**
   to **Selected branches and tags**. Add exactly one rule of type **Branch**
   with the name `main`. Leave the tag list empty.
2. To require independent approval on `pypi`, enable **Required reviewers**
   and choose a person or team. Enable **Prevent self-review** and
   clear **Allow administrators to bypass configured protection rules**.
   [Save the protection rules](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).
   GitHub enforces these rules when the publish job starts. Without required
   reviewers, production uploads can proceed without a second person's approval.

On each index, a project owner must open **Manage → Publishing** for each
package and [add a GitHub Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).
Use owner `SimVascular`, repository `svVascularize` and workflow filename
`pypi.yml` for all four registrations. Set the environment explicitly.

| Index | Projects to register separately | GitHub environment |
| --- | --- | --- |
| TestPyPI | [svv](https://test.pypi.org/project/svv/) and [svv-accelerated](https://test.pypi.org/project/svv-accelerated/) | `testpypi` |
| PyPI | [svv](https://pypi.org/project/svv/) and [svv-accelerated](https://pypi.org/project/svv-accelerated/) | `pypi` |

Check both registrations before uploading to an index. A missing registration
can leave a partial release. The `publish` job uses OIDC in the selected
index environment and has no repository write access. The two jobs that
authenticate as the release App use OIDC in the separate `release` environment.

## Configure release recording

1. Register `svv-release` as a private GitHub App owned by `SimVascular`.
   Request only **Contents: Read and write**, disable webhooks and install
   it only on `SimVascular/svVascularize`.
2. Restrict the `release` environment to the `main` branch and set its
   `RELEASE_APP_CLIENT_ID` variable to the App's client ID. No private key is needed.
3. In **Credentials → Workload federation**, [create a policy](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/creating-a-workload-federation-policy-for-a-github-app)
   for `.github/workflows/pypi.yml` in `SimVascular/svVascularize` on `main`.
   Select only `workflow_dispatch`. Set `environment_node_id` to the output of
   `gh api repos/SimVascular/svVascularize/environments/release --jq .node_id`.
4. Select **Release mode → check-release-app** on `main`. Confirm
   `check_release_app` succeeds and the build, upload and recording jobs are
   skipped. The default mode uploads to TestPyPI.

The check requests a short-lived token with Contents write access and verifies
its repository scope. Production repeats this check before upload. Once
`verify_upload` succeeds, `github_release` requests a fresh token to push the
version and tag and publish the release.

To prepare branch protection, set `RELEASE_APP_ID` to the numeric App ID and run
`jq -nc --argjson app_id "$RELEASE_APP_ID" -f .github/rulesets/main.jq`.
Each line is a disabled ruleset for the GitHub REST API. Before activation,
confirm the `Smoke tests` result on passing and failing pull requests and
check the App's bypass permissions. A valid token alone does not guarantee
that the version push will succeed.

## Configure the security App

1. Install the private `svv-release-security` App only on `SimVascular/svVascularize`.
   Grant write access to **Contents**, **Workflows** and **Pull requests**.
   Keep webhooks and branch protection bypasses disabled.
2. Restrict the `release-security` environment to `main` and set its
   `SECURITY_APP_CLIENT_ID` variable to the App's client ID.
3. In **Workload federation**, trust only `schedule` runs of
   `.github/workflows/release-actions.yml` on this repository's `main` branch.
   Set `environment_node_id` to the output of
   `gh api repos/SimVascular/svVascularize/environments/release-security --jq .node_id`.

## Update a release action

[Scheduled checks](../.github/workflows/release-actions.yml) review advisories
daily and releases monthly. They open PRs for verified updates and issues
for unpatched advisories.

1. Update each matching SHA and version comment in `pypi.yml` and `release-actions.yml`.
2. In the PR, link the upstream release, list both full SHAs and explain the change.
3. Before merging, have a second reviewer verify the repository and new SHA.
   Confirm `build-only` passes for both `svv` and `svv-accelerated`, including `validate`.
4. For App PRs, use **Rebase and merge** or **Create a merge commit** to preserve
   the unlinked Git author. Squashing can credit the App.

## Update a native tool

CI and `setup.py` verify MMG, svZeroDSolver and TetGen CLI archives against
[`native_sources.json`](../native_sources.json) before extraction. The source
distribution includes this manifest.

`setup.py` checks for `mmg.tar.gz`, `svZeroDSolver.tar.gz` and `tetgen-cli.tar.gz`
in the working directory before downloading. It verifies a private copy and
extracts it into a fresh directory for each build. If a cached archive fails
verification, investigate the mismatch and move the file aside before retrying.

If you set `SVV_TETGEN_CLI_URL`, also set `SVV_TETGEN_CLI_SHA256` to the
64-digit hexadecimal SHA-256 of the reviewed compressed archive. This digest
also applies to a cached `tetgen-cli.tar.gz`. Without a URL override, the
manifest supplies the digest.

Compare the proposed archive with the reviewed commit in an independent
upstream clone. For example, with `pyvista/tetgen` cloned into `tetgen/`,
check TetGen CLI 0.8.3 in Bash.

```bash
version=0.8.3
commit=af5ff36f069f7f203db031c24e1f05d109d8c25c
url="https://github.com/pyvista/tetgen/archive/refs/tags/v$version.tar.gz"
curl -fsSL "$url" -o tetgen.tar.gz &&
  gzip -t tetgen.tar.gz &&
  git -C tetgen archive --prefix="tetgen-$version/" "$commit" |
    cmp - <(gzip -dc tetgen.tar.gz) &&
  sha256sum tetgen.tar.gz
```

Only after the contents match, record the URL and SHA-256 of the **compressed**
file under the tool and version. Update the version in `setup.py`. For MMG and
svZeroDSolver, also update the build script's default and `--version` in both
workflows. For TetGen CLI, check that `_patch_tetgen_cli_source` still applies.

## Verify a release

1. Run `build-only` first. Packaging pull requests also run in this mode.
   The `python-distributions` artifact contains `manifest.json` alongside
   `dist/`, which holds six base wheels, thirty accelerator wheels
   (CPython 3.9–3.13) and one `svv` source archive. The manifest records the
   shared version and each file's SHA-256 hash grouped by project.
2. Run `testpypi` once for the intended version. Wait for `verify_upload` to
   succeed. Confirm both projects list the new version and that the branch,
   tags and GitHub releases are unchanged.
3. For production, select `pypi` with the same commit and bump. Each run
   rebuilds the packages. If GitHub requests approval, the reviewer should
   check the commit, version and validated files before approving deployment.
   The accelerator goes first because `svv[accel]` requires its exact version.
4. Check `verify_upload` on PyPI. Confirm the unprefixed `X.Y.Z` tag points to
   the version commit and the GitHub release includes both projects' files.

Before each upload, the workflow checks the saved files against the manifest
and compares both projects on the selected index. It stages only missing files
and stops on an unexpected filename or SHA-256 mismatch.

After upload, `verify_upload` requires an exact match for both projects and
verifies each [publish attestation](https://docs.pypi.org/attestations/consuming-attestations/)
against the saved file, repository, workflow and environment. It makes up to
12 attempts, waiting five seconds between attempts for delayed entries.
Check the Trusted Publisher and linked source commit on each project's file
details page against the run summary.

For production, `github_release` rechecks both packages on PyPI and confirms
that `main` still points to the build commit before creating a version commit.
It changes only `svv/__init__.py` and pushes the commit and its `X.Y.Z` tag
atomically. If Git rejects either update, neither ref changes. The job creates
a draft from the tag and publishes it once all 37 asset names and SHA-256
hashes match the validated manifest.

### Retire the old credentials once per index

After verifying **both** projects on TestPyPI, revoke the two old TestPyPI
tokens there and delete `TEST_PYPI_PASSWORD_SVV` and `TEST_PYPI_PASSWORD_ACCEL`
from GitHub Actions secrets. After the first PyPI release passes
the same checks, revoke the two production tokens on PyPI and delete
`PYPI_PASSWORD_SVV` and `PYPI_PASSWORD_ACCEL` from GitHub Actions secrets.

## Recover an interrupted run

- If the branch advances before any files upload, start from the latest commit.
  If some files already uploaded, reconcile that version before building again.
- A new upload run stops if either project already has files for that version.
  Use **Re-run failed jobs** on the original run to resume a partial upload
  while the source commit is still current. This reuses the validated artifact
  by ID. If the artifact has expired or any hashes conflict, stop and reconcile
  the published files before choosing a new version.
- If verification fails, inspect the publisher identity and the affected file
  on the selected index. Investigate any mismatch before recording a release
  or revoking tokens. Retry a transient index error on the original run.
- If PyPI succeeded but `github_release` stopped, choose **Re-run failed jobs**
  on the original run. This rechecks PyPI without uploading packages again.
  - If the push was rejected, resolve the rejection first. If `main` advanced
    before the push, stop and reconcile the published version with the build
    commit. Never force-push a version change.
  - If the tag exists, its commit must be in the history of `main`, have the
    build commit as its only parent and contain exactly the expected version
    bump. Later commits on `main` do not block recovery.
  - The job checks existing assets and attaches only missing files. Investigate
    any unexpected file or hash mismatch against the original `manifest.json`
    before retrying. The workflow never moves a tag or overwrites an asset.
