# Releasing

Releases are built and uploaded by GitHub Actions (`.github/workflows/release.yml`) with
PyPI **Trusted Publishing**: PyPI trusts this repository's workflow directly, so no API
token is created or stored anywhere.

The library lives on the branch `library-package`. **Do not merge it into `main`**: `main`
holds the original app that people start in GitHub Codespaces. Releases are started by
pushing a tag, which works without `main`:

| Tag | Uploads to |
|---|---|
| `lib-test-vX.Y.Z` | TestPyPI (rehearsal) |
| `lib-vX.Y.Z` | PyPI (real release) |

The tag `v0.1.0` belongs to the original app. Do not create a GitHub release for the
library: GitHub could show it as the "Latest" release in place of the original app's.

## One-time setup

1. Create accounts on <https://pypi.org> and <https://test.pypi.org> and turn on two-factor
   authentication (PyPI requires it).
2. On each of the two sites, open **Your account → Publishing → Add a new pending
   publisher** and enter:

   | Field | Value |
   |---|---|
   | PyPI project name | `llm-noise-bias-audit` |
   | Owner | `DarianVoester` |
   | Repository name | `llm_noise_bias_audit` |
   | Workflow name | `release.yml` |
   | Environment name | `testpypi` on test.pypi.org, `pypi` on pypi.org |

3. On GitHub, open **Settings → Environments** and create the environments `testpypi` and
   `pypi`. In each, tick **Required reviewers** and add yourself, so every upload waits for
   your approval. Leave **Prevent self-review** off, or you cannot approve your own
   uploads. Under **Deployment branches and tags**, allow only tags `lib-test-v*` for
   `testpypi` and only tags `lib-v*` for `pypi`.

   Do this before you push the first tag. GitHub creates a missing environment without any
   protection, and the upload would then not wait for your approval.

## Every release

1. Update the version in `src/llm_noise_bias_audit/__init__.py` and move the entries in
   `CHANGELOG.md` from "unreleased" to the version with today's date. Push that to
   `library-package` and wait until CI is green.
2. Rehearsal on TestPyPI: push a test tag that matches the version (here `0.1.0`). The
   upload gets the version `0.1.0.devN` (N = the run number shown in **Actions**), so the
   real version stays free and you can rehearse as often as you like; a second rehearsal
   uses the tag `lib-test-v0.1.0-2`, then `-3`, and so on:

   ```bash
   git switch library-package && git pull --ff-only
   git tag lib-test-v0.1.0
   git push origin lib-test-v0.1.0
   ```

   Open the run under **Actions**, choose **Review deployments** and approve `testpypi`.
   Check <https://test.pypi.org/p/llm-noise-bias-audit> and try the package. Only this
   package comes from TestPyPI. Its dependencies come from PyPI, because anyone can upload
   packages with well-known names to TestPyPI:

   ```bash
   python -m venv /tmp/try && . /tmp/try/bin/activate
   pip install "pandas>=2.2" "numpy>=1.26" "scipy>=1.11" "pydantic>=2.6" "httpx>=0.27" \
       "openpyxl>=3.1" "defusedxml>=0.7.1" "streamlit>=1.54" "plotly>=5.20"
   pip install --no-deps --index-url https://test.pypi.org/simple/ \
       "llm-noise-bias-audit==0.1.0.devN"        # N from the run, see above
   pip check
   llm-noise-bias-audit "Is this email spam?" --save report.html
   llm-noise-bias-audit app
   ```

3. Real release: push the tag `lib-vX.Y.Z` (matching the version) for the tested commit.
   The workflow tests, builds and waits for your approval of the `pypi` deployment:

   ```bash
   git tag lib-v0.1.0
   git push origin lib-v0.1.0
   ```

A release on PyPI cannot be replaced. If something is wrong, publish a new version; a
broken version can be *yanked* on pypi.org so that installers skip it.
