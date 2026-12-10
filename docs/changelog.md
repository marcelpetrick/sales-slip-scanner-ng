# Changelog

## 0.1.5

- Clarified the two report formats and where the HTML comparison is written when the Markdown report path is customized.
- Revalidated the pinned dependencies, distribution builds, test coverage, and live Ollama smoke test.

## 0.1.4

First public GitHub release of the local Ollama receipt scanner. It processes supported images in a hot folder and maintains a cumulative Markdown report and HTML comparison. The release includes a Python wheel and source distribution.

- Updated the Python pin to 3.14.11 and refreshed the runtime, build, and development dependencies.
- Pinned the resolved dependency set used by local checks and CI.
- Added benchmark and scanner regression tests and independent 99% line and branch coverage gates.
- Added GitHub Actions checks for every push to `master` and for release tags. The workflow builds the distributions, verifies the wheel, and audits dependencies.
