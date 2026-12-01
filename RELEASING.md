# Releasing

Releases are built and uploaded by GitHub Actions (`.github/workflows/release.yml`) with
PyPI **Trusted Publishing**: PyPI trusts this repository's workflow directly, so no API
token is created or stored anywhere.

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
   your approval. For `pypi`, also limit **Deployment branches and tags** to tags `v*`.

## Every release

1. Update the version in `src/llm_noise_bias_audit/__init__.py` and move the entries in
   `CHANGELOG.md` from "unreleased" to the version with today's date. Merge that to `main`.
2. Rehearsal on TestPyPI: **Actions → Release → Run workflow** on `main`, then approve the
   `testpypi` deployment. Check <https://test.pypi.org/p/llm-noise-bias-audit> and try:

   ```bash
   python -m venv /tmp/try && . /tmp/try/bin/activate
   pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ \
       "llm-noise-bias-audit[ui]"
   llm-noise-bias-audit-app
   ```

   A version can be uploaded to TestPyPI only once. To rehearse again, raise the version
   (e.g. `0.1.0rc2`) first.
3. Real release: on GitHub, **Releases → Draft a new release**, create the tag `vX.Y.Z`
   (matching the version), paste the changelog entry and publish. The workflow tests,
   builds and waits for your approval of the `pypi` deployment.

A release on PyPI cannot be replaced. If something is wrong, publish a new version; a
broken version can be *yanked* on pypi.org so that installers skip it.
