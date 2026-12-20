# How to publish a release

**Pushing a tag that starts with `v` starts the upload to PyPI.** Do it last, after CI is green.

Nothing here needs a stored password. PyPI trusts the workflow of this repository directly (*Trusted Publishing*).

## Once, before the first release

1. Create an empty public repository named `alrust` on GitHub, without a README.
2. Put its address into the project:

    ```text
    python scripts/set_repository.py https://github.com/your-name/alrust
    ```

3. Check the name in `LICENSE-MIT` and under `authors` in `pyproject.toml`. Both say "alrust contributors". Then run
   `python scripts/check_release.py`: it compares `LICENSE` with `LICENSE-MIT`.
4. Upload the project (run in the project folder):

    ```text
    git init -b main
    git add .
    git status
    git commit -m "alrust 0.1.0"
    git remote add origin https://github.com/your-name/alrust.git
    git push -u origin main
    ```

    Read the output of `git status` before the commit. `.venv`, `target`, `reports` and `dist` must not be in it.

5. On GitHub, wait until **Actions > CI** is green. It is the first test on other computers, so expect to fix something.
6. **Settings > Environments:** create `testpypi` and `pypi`. Add yourself as a *required reviewer* of `pypi`, so that nothing is
   published without your click.
7. **Settings > Pages > Source:** choose *GitHub Actions* for the guide. Then run **Actions > Docs** once.
8. Make an account on [test.pypi.org](https://test.pypi.org) and one on [pypi.org](https://pypi.org), with two-factor login.
   On each, open **Your account > Publishing** and add a pending publisher for GitHub:

    | Field | Value |
    | :--- | :--- |
    | PyPI project name | `alrust` |
    | Owner, repository name | yours, `alrust` |
    | Workflow name | `publish.yml` |
    | Environment name | `testpypi` on test.pypi.org, `pypi` on pypi.org |

## Every release

1. Choose the version: `0.1.1` for fixes, `0.2.0` for new features or anything that can break a user's code.
2. Change it in `pyproject.toml` **and** `Cargo.toml`, then run `cargo check` so that `Cargo.lock` follows.
3. In `CHANGELOG.md`, write the date: `## [0.1.0] - 2026-12-31`.
4. Run everything on the reference machine, then the release check:

    ```text
    python scripts/run_phase1.py
    python scripts/check_release.py
    ```

5. Commit, push, and wait for a green CI.
6. **Rehearsal:** **Actions > Publish > Run workflow**. It builds and tests all packages and uploads them to TestPyPI. Try the
   result in a new virtual environment, best on another computer:

    ```text
    pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ alrust
    python -c "import alrust; print(alrust.__version__)"
    ```

7. **Publish.** This cannot be undone: a version number can never be used again on PyPI, even after deleting it.

    ```text
    git tag v0.1.0
    git push origin v0.1.0
    ```

    Then approve the `pypi` step under **Actions**.
8. On GitHub, **Releases > Draft a new release**, choose the tag and paste the part of the changelog.

## If something is wrong after publishing

Do not delete the release. On PyPI, choose **Yank** for that version: new installs skip it, existing users are not broken. Then
publish a fixed version with a new number.

## Build packages on your own computer

```text
python scripts/check_wheel.py --keep dist
```

builds the source package and the wheel for your system, tests the wheel, and puts both into `dist`. `scripts/build_wheels.ps1`
(Windows) and `scripts/build_wheels.sh` (Linux, macOS) do this and check the result with `twine`. A wheel works only on
the system it was built for; the workflow builds all of them.

There is no `MANIFEST.in`: maturin does not read it. The contents of the source package are set by `include` in `pyproject.toml`.

By hand, with `maturin` and `twine` installed:

```text
maturin build --release --strip --out dist
maturin sdist --out dist
twine check --strict dist/*
twine upload --repository testpypi dist/*
twine upload dist/*
```

The last two commands publish and need an API token. The workflow above needs none.
