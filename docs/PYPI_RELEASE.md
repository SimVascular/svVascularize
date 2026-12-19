# Releasing svVascularize

Open **Actions → Build and publish Python packages → Run workflow** in
`SimVascular/svVascularize`. Select `main` for an upload. The workflow builds
`svv` and `svv-accelerated` from the same commit with the same version.

| Destination | Version | Result |
| --- | --- | --- |
| `build-only` | Checked-in version | Validate and save the distributions on GitHub Actions. |
| `testpypi` (default) | Next version | Upload both packages to TestPyPI. Leave Git unchanged. |
| `pypi` | Next version | Upload both packages to PyPI, then record the version, tag and GitHub release. |

The next version comes from `svv/__init__.py`. Choose `patch` (default), `minor`
or `major`. For example, `0.0.57` becomes `0.0.58`, `0.1.0` or `1.0.0`.
Use the run ID and attempt in the job summary to distinguish builds.
A [wheel build number](https://packaging.python.org/en/latest/specifications/binary-distribution-format/#file-name-convention)
only distinguishes wheels and would leave the source distribution unchanged.

## Verify a release

1. Run `build-only` first. Packaging pull requests also run in this mode.
   Check the `python-distributions` artifact for six base wheels, thirty
   accelerator wheels (CPython 3.9–3.13) and one `svv` source archive.
2. Check that the repository has a project token for each package on the
   selected index. TestPyPI uses `TEST_PYPI_PASSWORD_SVV` and
   `TEST_PYPI_PASSWORD_ACCEL`. PyPI uses `PYPI_PASSWORD_SVV` and
   `PYPI_PASSWORD_ACCEL`.
3. Run `testpypi` once for the intended version. Confirm both projects list
   that version and that the branch, tags and GitHub releases are unchanged.
4. When ready for production, select `pypi` with the same commit and bump.
   Each run rebuilds the packages. The workflow uploads the accelerator
   first because `svv[accel]` requires its exact version.
5. Confirm the unprefixed `X.Y.Z` tag points to the version commit and the
   GitHub release includes both projects' files.

## Recover an interrupted run

- If the branch advances before upload, start again from the latest commit.
- A new upload run stops if either project already has files for that version.
  Use **Re-run failed jobs** on the original run to resume a partial upload
  using its saved distributions. Index verification checks filenames only.
- If production upload succeeded but recording the release failed, reconcile
  the version commit, tag and release assets with that run before starting
  another release. Never force-push a version change.
