# nvforest 26.12.00 (9 Dec 2026)

### 🚨 Breaking Changes
* Remove RMM dependency and prepare for RAFT removal, Part 1 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/219
* Remove RMM dependency and prepare for RAFT removal, Part 2 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/193
* Depend on cuda-core with CUDA version specific extras by @betatim in https://github.com/rapidsai/nvforest/pull/277
### 🐛 Bug Fixes
* Remove `rapidsai` from channel resolution to avoid `rapids-xgboost` by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/221
* Fix single-precision routing for models with float64 thresholds by @victor-ab in https://github.com/rapidsai/nvforest/pull/245
* Fix categorical split evaluation for negative float inputs by @nateGeorge in https://github.com/rapidsai/nvforest/pull/247
* Migrate conda recipes to rattler-build staging outputs by @csadorf in https://github.com/rapidsai/nvforest/pull/253
* Align CUDA bindings minimums with oldest tests by @vyasr in https://github.com/rapidsai/nvforest/pull/254
* Declare libgomp as a libnvforest and libnvforest-tests host dependency by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/257
* Exclude localhost from lychee link checks by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/272
* Order GPU inference after pending work on CuPy's current stream by @0z5a in https://github.com/rapidsai/nvforest/pull/278
* Avoid CMake 4.5 CUDA target export incompatibility by @vyasr in https://github.com/rapidsai/nvforest/pull/286
### 📖 Documentation
* Remove RAPIDS branding from docs by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/229
* Add initial blog post for nvForest by @btepera in https://github.com/rapidsai/nvforest/pull/211
* Enable agent-friendly documentation by @jacobtomlinson in https://github.com/rapidsai/nvforest/pull/239
* add build docs instructions by @ncclementi in https://github.com/rapidsai/nvforest/pull/262
### 🛠️ Improvements
* Update devcontainers to 26.12 by @msarahan in https://github.com/rapidsai/nvforest/pull/218
* docs-build: switch to RTX Pro 6000 by @jameslamb in https://github.com/rapidsai/nvforest/pull/220
* Add scheduled Lychee link check by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/206
* RM unused version-map parameter from GHA workflows by @josephine-wolf-oberholtzer in https://github.com/rapidsai/nvforest/pull/234
* Use new `verify-dependencies` hook from pre-commit-hooks by @KyleFromNVIDIA in https://github.com/rapidsai/nvforest/pull/237
* Update Doxygen to 1.18.0 by @vuule in https://github.com/rapidsai/nvforest/pull/232
* Update Treelite to 4.7.2 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/238
* Seed pre-commit cache from main builds by @bdice in https://github.com/rapidsai/nvforest/pull/242
* ci: use proxy cache for pypi.anaconda.org, remove pip indices from dependencies.yaml by @jameslamb in https://github.com/rapidsai/nvforest/pull/244
* [CI] Use the default cpu8 node by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/243
* Drop Python 3.11 support by @jameslamb in https://github.com/rapidsai/nvforest/pull/249
* benchmarks: adjust to LightGBM not supporting GPU inference by @jameslamb in https://github.com/rapidsai/nvforest/pull/251
* Remove per-iteration barrier in GPU inference task loop by @nateGeorge in https://github.com/rapidsai/nvforest/pull/250
* Use rapids-github-fetch in ci/check_style.sh by @bdice in https://github.com/rapidsai/nvforest/pull/255
* Use new `constraints` type from DFG by @KyleFromNVIDIA in https://github.com/rapidsai/nvforest/pull/260
* Support vector leaf regressor from XGBoost. by @trivialfis in https://github.com/rapidsai/nvforest/pull/259
* Remove CI telemetry setup and reporting by @msarahan in https://github.com/rapidsai/nvforest/pull/256
* Remove `constraints` argument from `rapids-generate-pip-constraints` by @KyleFromNVIDIA in https://github.com/rapidsai/nvforest/pull/261
* Improve Treelite pinning; Use Treelite 4.8.1 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/263
* Build and test with CUDA 13.4.3 by @jameslamb in https://github.com/rapidsai/nvforest/pull/265
* ci: Revert matrix_type overrides in for CUDA 13.4 by @jameslamb in https://github.com/rapidsai/nvforest/pull/266
* Deprecate the use of `device_id` by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/273
* Update pip devcontainers to UCX 1.21.1 by @jameslamb in https://github.com/rapidsai/nvforest/pull/291

## New Contributors
* @vuule made their first contribution in https://github.com/rapidsai/nvforest/pull/232
* @victor-ab made their first contribution in https://github.com/rapidsai/nvforest/pull/245
* @nateGeorge made their first contribution in https://github.com/rapidsai/nvforest/pull/247
* @btepera made their first contribution in https://github.com/rapidsai/nvforest/pull/211
* @jacobtomlinson made their first contribution in https://github.com/rapidsai/nvforest/pull/239
* @betatim made their first contribution in https://github.com/rapidsai/nvforest/pull/277
* @0z5a made their first contribution in https://github.com/rapidsai/nvforest/pull/278

**Full Changelog**: https://github.com/rapidsai/nvforest/compare/v26.12.00a...release/26.12

# nvforest 26.10.00 (7 Oct 2026)

### 🚨 Breaking Changes
* Remove RMM/RAFT dependencies, Part 1 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/195
* Migrate stream APIs from rmm::cuda_stream_view to cuda::stream_ref by @bdice in https://github.com/rapidsai/nvforest/pull/209
### 🐛 Bug Fixes
* [backport] Remove `rapidsai` from channel resolution to avoid `rapids-xgboost` (#221) by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/225
### 📖 Documentation
* Enable public docs features in CI by @bdice in https://github.com/rapidsai/nvforest/pull/204
* Fix precision parameter documentation typo by @csadorf in https://github.com/rapidsai/nvforest/pull/212
### 🛠️ Improvements
* Merge release/26.06 into main by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/177
* enforce 'yamllint' checks by @jameslamb in https://github.com/rapidsai/nvforest/pull/179
* X-ORG-183:  Publish API docs to docs.nvidia.com by @josephine-wolf-oberholtzer in https://github.com/rapidsai/nvforest/pull/184
* Replace `rapids-xgboost` with `xgboost` in the CI. by @trivialfis in https://github.com/rapidsai/nvforest/pull/185
* X-ORG-183: Enable docs version picker by @josephine-wolf-oberholtzer in https://github.com/rapidsai/nvforest/pull/187
* ensure nightly builds always produce new packages, expand 'changed-files' lists by @jameslamb in https://github.com/rapidsai/nvforest/pull/188
* Update to rapids-logger 0.3 by @bdice in https://github.com/rapidsai/nvforest/pull/186
* Move buffers into `decision_forest`, to avoid triggering copy constructor by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/196
* wheels: enforce 'abi3audit' checks by @jameslamb in https://github.com/rapidsai/nvforest/pull/194
* test: isolate library wheel smoke test by @bdice in https://github.com/rapidsai/nvforest/pull/178
* ci: avoid triggered-by-schedule and triggered-by-merge builds cancelling each other by @jameslamb in https://github.com/rapidsai/nvforest/pull/197
* X-ORG-183: publish-api-docs version-map uses vars by @josephine-wolf-oberholtzer in https://github.com/rapidsai/nvforest/pull/198
* pre-commit: update 'cython-lint' to 0.21.1 by @jameslamb in https://github.com/rapidsai/nvforest/pull/202
* Revert "Remove RMM/RAFT dependencies, Part 1 (#195)" by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/213
* Add devcontainer fallback for C++ test location by @jameslamb in https://github.com/rapidsai/nvforest/pull/210
* Discover CMake packages installed by wheels by @bdice in https://github.com/rapidsai/nvforest/pull/215
* Fix GPU introspection constants for arch 1070 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/228
* Restore `rapidsai` to channel resolution by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/235
* X-ORG-410: Integrate archived docs into version switcher by @josephine-wolf-oberholtzer in https://github.com/rapidsai/nvforest/pull/240

## New Contributors
* @trivialfis made their first contribution in https://github.com/rapidsai/nvforest/pull/185

**Full Changelog**: https://github.com/rapidsai/nvforest/compare/v26.10.00a...release/26.10

# nvforest 26.08.00 (5 Aug 2026)

### 🚨 Breaking Changes
* Merge `raft_proto` into `nvforest` namespace by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/132
### 🐛 Bug Fixes
* fix(clang-format): preserve SPDX comments by @bdice in https://github.com/rapidsai/nvforest/pull/166
* Revert shared memory buffer allocation and synchronization changes by @csadorf in https://github.com/rapidsai/nvforest/pull/181
### 📖 Documentation
* [Doc] Add .optimize() method to API doc by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/140
* Add installation guide and migration guide by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/150
* Update docs to use NVIDIA Sphinx theme by @bdice in https://github.com/rapidsai/nvforest/pull/151
### 🛠️ Improvements
* Improve devcontainer startup times by @trxcllnt in https://github.com/rapidsai/nvforest/pull/123
* Add SECURITY.md by @jameslamb in https://github.com/rapidsai/nvforest/pull/134
* merge release/26.06 into main by @jameslamb in https://github.com/rapidsai/nvforest/pull/137
* refactor: switch to `rapids-artifact-name` for consistent artifact naming by @gforsyth in https://github.com/rapidsai/nvforest/pull/142
* Build and test with CUDA 13.3.0 by @bdice in https://github.com/rapidsai/nvforest/pull/141
* Build nvforest with C++20 by @csadorf in https://github.com/rapidsai/nvforest/pull/128
* Use main shared-workflows branch by @bdice in https://github.com/rapidsai/nvforest/pull/147
* Update CuPy and NumPy dependency specs by @bdice in https://github.com/rapidsai/nvforest/pull/148
* Update Treelite to 4.7.0 by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/149
* switch from 'cuda-python' to specific components (e.g. 'cuda-bindings') by @jameslamb in https://github.com/rapidsai/nvforest/pull/153
* Add regression test for Treelite GPU model import by @csadorf in https://github.com/rapidsai/nvforest/pull/159
* Fix shared memory buffer allocation and synchronization by @fallintoplace in https://github.com/rapidsai/nvforest/pull/164
* Update RAPIDS.cmake to log source of rapids-cmake by @arhag23 in https://github.com/rapidsai/nvforest/pull/155
* Fix CPU-only build by skipping CUDA, rmm, raft deps by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/146
* Empty commit to trigger a build by @bdice in https://github.com/rapidsai/nvforest/pull/171
* empty commit to trigger a build by @jameslamb in https://github.com/rapidsai/nvforest/pull/173
* Exclude XGBoost on 3.11 test runs by @chyunsu3 in https://github.com/rapidsai/nvforest/pull/175

## New Contributors
* @fallintoplace made their first contribution in https://github.com/rapidsai/nvforest/pull/164
* @arhag23 made their first contribution in https://github.com/rapidsai/nvforest/pull/155

**Full Changelog**: https://github.com/rapidsai/nvforest/compare/v26.08.00a...release/26.08

# nvforest 26.06.00 (3 Jun 2026)

### 🛠️ Improvements
* Forward-merge release/26.04 into main by @jameslamb in https://github.com/rapidsai/nvforest/pull/89
* chore: bump `codespell` version for Python 3.14+ compatibility by @gforsyth in https://github.com/rapidsai/nvforest/pull/91
* remove unused intersphinx configs by @jameslamb in https://github.com/rapidsai/nvforest/pull/94
* update pip devcontainers' base image tags by @trxcllnt in https://github.com/rapidsai/nvforest/pull/96
* Update to clang 20.1.8 by @bdice in https://github.com/rapidsai/nvforest/pull/100
* Use `token.rapids.nvidia.com` when issuing S3 bucket creds in devcontainers by @trxcllnt in https://github.com/rapidsai/nvforest/pull/105
* fix(ci): resolve all zizmor findings and add zizmor pre-commit checks by @gforsyth in https://github.com/rapidsai/nvforest/pull/106
* Build and test with CUDA 13.2.0 by @bdice in https://github.com/rapidsai/nvforest/pull/110
* Use static cudart by @KyleFromNVIDIA in https://github.com/rapidsai/nvforest/pull/112
* fix(ci): add explicit `actions: write` permission for `telemetry-summarize`
 by @gforsyth in https://github.com/rapidsai/nvforest/pull/113
* Require CMake 4.0 by @KyleFromNVIDIA in https://github.com/rapidsai/nvforest/pull/114
* Add missing #include for cuda_check by @hcho3 in https://github.com/rapidsai/nvforest/pull/107
* ci: add CPU-only C++ build coverage by @csadorf in https://github.com/rapidsai/nvforest/pull/119
* Validate Treelite model inputs during import by @hcho3 in https://github.com/rapidsai/nvforest/pull/104
* Validate Treelite model shape on import by @csadorf in https://github.com/rapidsai/nvforest/pull/125
* Add comprehensive benchmark suite comparing nvforest against sklearn, XGBoost, and LightGBM native inference by @hcho3 in https://github.com/rapidsai/nvforest/pull/101
* skip CuPy 14.1.0 by @jameslamb in https://github.com/rapidsai/nvforest/pull/135

## New Contributors
* @bdice made their first contribution in https://github.com/rapidsai/nvforest/pull/100
* @KyleFromNVIDIA made their first contribution in https://github.com/rapidsai/nvforest/pull/112

**Full Changelog**: https://github.com/rapidsai/nvforest/compare/v26.06.00a...release/26.06

# nvforest 26.04.00 (8 Apr 2026)

### 🚨 Breaking Changes
* Make `optimize` return a new instance instead of mutating in-place by @dantegd in https://github.com/rapidsai/nvforest/pull/31
### 📖 Documentation
* Set up docs build by @hcho3 in https://github.com/rapidsai/nvforest/pull/35
* [Doc] Add BUILD.md by @hcho3 in https://github.com/rapidsai/nvforest/pull/41
* Remove remaining references to cuML by @hcho3 in https://github.com/rapidsai/nvforest/pull/47
* [Doc] Add tutorial by @hcho3 in https://github.com/rapidsai/nvforest/pull/48
* Address comments in rapidsai/nvforest#35 by @hcho3 in https://github.com/rapidsai/nvforest/pull/46
* Fix typos and syntax error in tutorial by @hcho3 in https://github.com/rapidsai/nvforest/pull/60
* add CHANGELOG.md by @jameslamb in https://github.com/rapidsai/nvforest/pull/79
### 🚀 New Features
* Add `optimize()` method for automatic layout and chunk_size tuning by @dantegd in https://github.com/rapidsai/nvforest/pull/30
### 🛠️ Improvements
* [CI] Enable more CI jobs by @csadorf in https://github.com/rapidsai/nvforest/pull/20
* [CI] Enable conda-python-tests and bump scikit-learn to 1.5 by @csadorf in https://github.com/rapidsai/nvforest/pull/21
* [CI ] Enable wheel-tests-cuforest and fix treelite linking by @csadorf in https://github.com/rapidsai/nvforest/pull/23
* Empty commit to trigger a build by @jameslamb in https://github.com/rapidsai/nvforest/pull/27
* Use main shared-workflows branch by @jameslamb in https://github.com/rapidsai/nvforest/pull/29
* remove unused dependencies by @jameslamb in https://github.com/rapidsai/nvforest/pull/25
* enforce tighter wheel-size limits in CI by @jameslamb in https://github.com/rapidsai/nvforest/pull/26
* wheel builds: react to changes in pip's handling of build constraints by @mmccarty in https://github.com/rapidsai/nvforest/pull/33
* Add instructions for CodeRabbit by @csadorf in https://github.com/rapidsai/nvforest/pull/36
* CI: Add agents instructions to change-files exclusion list. by @csadorf in https://github.com/rapidsai/nvforest/pull/37
* Update to 26.04 by @hcho3 in https://github.com/rapidsai/nvforest/pull/34
* Drop Python 3.10 support by @gforsyth in https://github.com/rapidsai/nvforest/pull/38
* expand CI-skipping logic, other small build changes by @jameslamb in https://github.com/rapidsai/nvforest/pull/39
* remove pip.conf migration code in CI scripts by @jameslamb in https://github.com/rapidsai/nvforest/pull/40
* Use GHA id-token for `sccache-dist` auth token by @trxcllnt in https://github.com/rapidsai/nvforest/pull/44
* refactor update-version.sh to handle new branching strategy by @jameslamb in https://github.com/rapidsai/nvforest/pull/42
* refactor: build wheels and conda packages using Python limited API by @gforsyth in https://github.com/rapidsai/nvforest/pull/43
* refactor(limited api): add explicit `wheel.py-api` to `pyproject.toml`
 by @gforsyth in https://github.com/rapidsai/nvforest/pull/50
* Update codebase to rename cuforest -> nvforest by @hcho3 in https://github.com/rapidsai/nvforest/pull/51
* Rename cuforest to nvforest in coderabbit config. by @csadorf in https://github.com/rapidsai/nvforest/pull/53
* Add README by @csadorf in https://github.com/rapidsai/nvforest/pull/55
* enable branch builds on merge by @jameslamb in https://github.com/rapidsai/nvforest/pull/56
* enable nightly tests by @jameslamb in https://github.com/rapidsai/nvforest/pull/58
* Add support for Python 3.14 by @gforsyth in https://github.com/rapidsai/nvforest/pull/49
* Prevent integer overflow by @hcho3 in https://github.com/rapidsai/nvforest/pull/63
* avoid packaging lib_treelite.{a,so} by @jameslamb in https://github.com/rapidsai/nvforest/pull/77
* update-version.sh: update usage docs, other small changes by @jameslamb in https://github.com/rapidsai/nvforest/pull/81
* trim docs environment by @jameslamb in https://github.com/rapidsai/nvforest/pull/80
* [CI] Enable devcontainer jobs by @hcho3 in https://github.com/rapidsai/nvforest/pull/82
* build wheels with CUDA 13.0.x, test wheels against mix of CTK versions, drop CUDA math libraries dependencies by @jameslamb in https://github.com/rapidsai/nvforest/pull/87
* mark 'packaging' as test-only dependency by @jameslamb in https://github.com/rapidsai/nvforest/pull/88
* Check input dimensions by @hcho3 in https://github.com/rapidsai/nvforest/pull/76
* Add release.yml for PR categorization by @AyodeAwe in https://github.com/rapidsai/nvforest/pull/97

## New Contributors
* @mmccarty made their first contribution in https://github.com/rapidsai/nvforest/pull/33

**Full Changelog**: https://github.com/rapidsai/nvforest/compare/v26.04.00a...release/26.04

# nvForest initial public development (March 2026)

Public development on nvForest began in March 2026.
