# Contributing

That would be awesome if you want to contribute something to TileLang!

## Table of Contents  <!-- omit in toc --> <!-- markdownlint-disable heading-increment -->

- [Report Bugs](#report-bugs)
- [Ask Questions](#ask-questions)
- [Submit Pull Requests](#submit-pull-requests)
- [Coding Style](#coding-style)
- [Setup Development Environment](#setup-development-environment)
- [Install Develop Version](#install-develop-version)
- [Lint Check](#lint-check)
- [Test Locally](#test-locally)
- [Build Wheels](#build-wheels)
- [Documentation](#documentation)

## Report Bugs

If you run into any weird behavior while using TileLang, feel free to open a new issue in this repository! Please run a **search before opening** a new issue, to make sure that someone else hasn't already reported or solved the bug you've found.

Any issue you open must include:

- Code snippet that reproduces the bug with a minimal setup.
- A clear explanation of what the issue is.

## Ask Questions

Please ask questions in issues.

## Submit Pull Requests

All pull requests are super welcomed and greatly appreciated! Issues in need of a solution are marked with a [`♥ help`](https://github.com/ianstormtaylor/TileLang/issues?q=is%3Aissue+is%3Aopen+label%3A%22%E2%99%A5+help%22) label if you're looking for somewhere to start.

If you're new to contributing to TileLang, you can follow the following guidelines before submitting a pull request.

> [!NOTE]
> Please include tests and docs with every pull request if applicable!

## Coding Style

Run the repository formatter on the files touched by your pull request:

```bash
bash format.sh --files <changed-file>...
```

Python code is checked with Ruff through pre-commit. C and C++ code is checked
with clang-format, and TileLang-owned C++ APIs should follow the
[C++ Style Guide](docs/developer_guide/cpp_style.md) for naming, TVM object
usage, header boundaries, and incremental migration.

For a focused C++ API naming or header-boundary cleanup, run the advisory audit
locally:

```bash
python3 maint/scripts/audit_cpp_api_style.py
```

The audit is a review aid, not a blanket rename command. Check each finding for
FFI visibility, generated code, backend shims, and external API constraints
before changing it.

## Setup Development Environment

Before contributing to TileLang, please follow the instructions below to setup.

1. Fork TileLang ([fork](https://github.com/tile-ai/tilelang/fork)) on GitHub and clone the repository.

    ```bash
    git clone --recurse-submodules git@github.com:<your username>/tilelang.git  # use the SSH protocol
    cd tilelang

    git remote add upstream git@github.com:tile-ai/tilelang.git
    ```

2. Setup a development environment:

    ```bash
    uv venv --seed .venv  # use `python3 -m venv .venv` if you don't have `uv`

    source .venv/bin/activate
    python3 -m pip install --upgrade pip setuptools wheel "build[uv]"
    uv pip install --requirements requirements-dev.txt
    ```

3. Install the [`pre-commit`](https://pre-commit.com) hooks once per clone with
   the development environment active. The first run downloads the hook
   environments and installs both `pre-commit` and `pre-push`.

    ```bash
    maint/scripts/setup_dev_hooks.sh
    ```

    Run the script again if you replace the Python environment. Git worktrees
    attached to the same clone share the installed hooks.

## Install Develop Version

To install TileLang in an "editable" mode, run:

```bash
python3 -m pip install --no-build-isolation --verbose --editable .
```

in the main directory. This installation is removable by:

```bash
python3 -m pip uninstall tilelang
```

We also recommend installing TileLang in a more manual way for better control over the build process, by compiling the C++ extensions first and set the `PYTHONPATH`. See [Working from Source via `PYTHONPATH`](https://tilelang.com/get_started/Installation.html#working-from-source-via-pythonpath) for detailed instructions.

## Lint Check

The commit hook checks staged files. The push hook checks files changed by
the outgoing commits. Both run the formatters and lint checks in
[`.pre-commit-config.yaml`](.pre-commit-config.yaml). If a hook edits files,
review `git diff`, stage the fixes, and commit them before pushing again.
The compiler build and test suite run separately in CI.

To validate the configuration and check both installed hook scripts without
changing them, run the following command from the repository root.

```bash
maint/scripts/setup_dev_hooks.sh --check
```

For a Tenstorrent pull request targeting `dev/main`, check the full branch
diff from a clean working tree. Use the remote that hosts the target branch
if it differs from `origin`.

```bash
git fetch origin dev/main
python -m pre_commit run --from-ref origin/dev/main --to-ref HEAD --show-diff-on-failure
```

To check all tracked files, run the following command.

```bash
python -m pre_commit run --all-files
```

### Troubleshooting hooks

- If Python cannot find `pre_commit` or rejects the configured stages, activate
  the development environment, install `requirements-dev.txt` and rerun the
  setup script. Use `python -m pre_commit --version` to verify the active copy.
- If Git uses a custom hook directory, inspect
  `git config --show-origin --get core.hooksPath` before integrating with
  the existing hook manager. The setup script leaves that setting intact.
- If an environment download fails, check access to the hook repositories
  and package index, then rerun the script.

## Test Locally

To run the tests, start by building the project as described in the [Setup Development Environment](#setup-development-environment) section.

Then you can rerun the tests with:

```bash
python3 -m pytest testing
```

## Build Wheels

_TBA_

## Documentation

_TBA_
