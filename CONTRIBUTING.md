# Contributing to nvForest

Contribute to nvForest by reporting problems, proposing improvements, or submitting
code and documentation changes. Start by describing the problem and, before
implementing a nontrivial change, agreeing on the scope with maintainers. Use
the [build-from-source guide](BUILD.md) for implementation and validation details.

## Report a bug or request a change

Open an [issue](https://github.com/rapidsai/nvforest/issues/new) describing the
problem or proposed change. For bugs, include a minimal reproducer, expected and
actual behavior, and relevant environment details: nvForest version, installation
method, operating system, Python version, and whether inference runs on CPU or
GPU. For GPU issues, include the GPU model, driver, and CUDA versions.

Explain the user impact: how the problem affects your use of nvForest. If you found
it through automated analysis rather than actual use, say so. The nvForest team
uses this context to triage and prioritize issues. If an issue needs priority
attention, comment with concrete impact information.

Report security vulnerabilities privately by following [SECURITY.md](SECURITY.md),
not through public issues.

## Agree on the scope

Discuss new features in an issue and agree on the design and implementation
plan with maintainers before starting work.

Prefer issues labeled
[Contributions welcome](https://github.com/rapidsai/nvforest/issues?q=is%3Aissue+is%3Aopen+label%3A%22Contributions+welcome%22).
Anyone may open a pull request addressing the stated scope of one of these
issues without prior assignment. Consider commenting before starting to reduce
the risk of duplicate work.

For other existing issues, consider volunteering only when the issue affects
your work or you have another concrete reason to take it on; for example, you
bring relevant domain expertise or have a very specific learning goal. Access
to AI or other automated tools is not by itself a reason to take on an issue.
Comment with your proposed scope and rationale, ask to be assigned, and wait
for assignment before starting work.

Except for trivial changes, pull requests should close an issue to which the
author is assigned, unless the issue is labeled `Contributions welcome`.
Maintainers may close a PR without review if it does not meet this requirement.

## Prepare your contribution

Work on a branch in your own fork. Follow the [build-from-source guide](BUILD.md)
to set up your development environment and build nvForest. The guide covers
building the C++/CUDA library and Python package, running tests, CPU-only build
options, and building the documentation. [Development containers](.devcontainer/README.md)
are also available.

Keep changes focused on the agreed scope. Add or update tests for changed
behavior and update affected documentation.

### Code quality

Install [pre-commit](https://pre-commit.com/) and run these commands from the
repository root to install the hooks and check formatting, lint, and spelling:

```bash
pre-commit install
pre-commit run --all-files --show-diff-on-failure
```

The checks are configured in [.pre-commit-config.yaml](.pre-commit-config.yaml).
Review any automatic fixes and rerun the checks before committing.

### Tests and documentation

After building and installing nvForest in your development environment, run
relevant tests from the repository root. With the default C++ build directory:

```bash
ctest --test-dir cpp/build --output-on-failure
pytest -v python/nvforest/tests
```

Python tests marked `unit` run by default; tests marked `quality` or `stress`
require `--run_quality` or `--run_stress`, respectively. Use `--run_unit` alongside
those flags to include unit tests as well. Test relevant CPU and GPU inference
paths when changing shared behavior, and identify anything you could not validate.

For documentation changes, follow the
[documentation build instructions](docs/source/build.rst#building-the-documentation),
including the warning-as-error and doctest checks used in CI. The Sphinx build
requires an installed `nvforest` package and generated Doxygen XML; see the guide
for prerequisites and commands.

## Open a pull request and work through review

Open a [pull request](https://github.com/rapidsai/nvforest/compare) when your change
is ready for review. Link the issue it closes, explain the problem and key
implementation choices, and summarize the validation performed and any gaps.

### Target branch

Target `main` by default. Changes for a soon-to-be-released version may target
`release/YY.MM`. See the
[RAPIDS release process](https://docs.nvidia.com/datascience/releases/process/)
for details, and ask maintainers if the appropriate target is unclear.

### PR labels

Each PR needs the labels described in the
[RAPIDS label checker documentation](https://docs.nvidia.com/datascience/resources/label-checker/):
a `breaking` or `non-breaking` label and a `bug`, `doc`, `feature request`, or
`improvement` label. If you cannot apply labels, comment on the PR to request
them.

A breaking change modifies the public, non-experimental Python API in a
backward-incompatible way. Backward-compatible additions do not require a
`breaking` label. The C++ API currently has no backward-compatibility guarantee,
so C++ API changes are not typically considered breaking.

Apply the `Deprecation!` label to PRs that introduce deprecations. These PRs
are typically `non-breaking`, unless they also introduce backward-incompatible
changes.

### Review and merge

Check CI results and address failures. Respond to review feedback and update
your contribution as needed. Do not use GitHub's **Update branch** button only
to bring the PR up to date with its base branch. Resolve conflicts when needed;
otherwise, let maintainers update the branch when necessary. Unnecessary base
branch merges trigger costly CI runs and can delay the PR.

An nvForest maintainer will merge the PR once it is reviewed and approved and the
required checks pass.

## Automated and AI-assisted contributions

Tools that help analyze code, draft text, or implement changes are welcome.
They do not replace human judgment and communication.

- Do not submit issues, pull requests, or review responses through a fully
  autonomous process. A human contributor must remain available and engaged.
- Understand and take responsibility for everything submitted under your
  account, including generated descriptions and replies. Review or otherwise
  validate every change, and disclose which parts you did not review line by
  line and how you validated them. Communication must accurately represent your
  judgment. Be able to explain the problem, the implementation, its fit with
  nvForest's goals, and the validation performed.
- Run relevant checks, remove irrelevant generated content, and keep
  contributions narrowly scoped before requesting maintainer attention.

Maintainers may close submissions without technical review when they appear
unvetted, misleading, or otherwise impose disproportionate review cost. Repeated
submissions of this kind may result in account blocking.

## Attribution

Adapted from the [cuML contribution guidelines](https://github.com/NVIDIA/cuml/blob/main/CONTRIBUTING.md).
The automated-contribution guidance was informed by the contribution policies of [scikit-learn](https://scikit-learn.org/stable/developers/contributing.html#automated-contributions-policy) and [Dask](https://github.com/dask/dask/pull/12320).
