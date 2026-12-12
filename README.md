# Sales Slip Scanner NG

[![Quality](https://github.com/marcelpetrick/sales-slip-scanner-ng/actions/workflows/quality.yml/badge.svg?branch=master)](https://github.com/marcelpetrick/sales-slip-scanner-ng/actions/workflows/quality.yml)
[![Line coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmarcelpetrick%2Fsales-slip-scanner-ng%2Fcoverage-badges%2Fline.json)](https://github.com/marcelpetrick/sales-slip-scanner-ng/actions/workflows/quality.yml?query=branch%3Amaster)
[![Branch coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmarcelpetrick%2Fsales-slip-scanner-ng%2Fcoverage-badges%2Fbranch.json)](https://github.com/marcelpetrick/sales-slip-scanner-ng/actions/workflows/quality.yml?query=branch%3Amaster)
[![Latest release](https://img.shields.io/github/v/release/marcelpetrick/sales-slip-scanner-ng)](https://github.com/marcelpetrick/sales-slip-scanner-ng/releases/latest)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB)](.python-version)
[![GPLv3 or later](https://img.shields.io/badge/license-GPLv3%2B-blue)](LICENSE)

> Drop receipts into a hot folder to get a cumulative Markdown report and an HTML comparison with receipt thumbnails.

The application runs entirely against a local Ollama server. It sends no receipt data to a cloud service, requires no API key, and uses `qwen3.5:4b`, the winner of the repository's Ollama 0.31.2 benchmark.

**Author: Marcel Petrick <mail@marcelpetrick.it>**

**License: GPLv3 or later. See [LICENSE](LICENSE).**

**Note: project is generated with AI.**

## Screenshots
### Workflow
![Hot-folder pipeline schematic](docs/media/project-impression-blueprint-schematic.gif)
### One processing run
![Example scanner output](docs/media/execution.png)
### HTML for comparison
![HTML comparison with receipt thumbnails and amounts](docs/media/compareHtml.png)

## Project history

- **2024:** the first proof of concept sent receipt images to a remote vision API and renamed files with the detected amount. See [old project](https://github.com/marcelpetrick/codingWithGPT/tree/master/SalesSlipScanner).
- **Early 2026:** the application moved fully to local Ollama vision models, gained strict price parsing, safe state, and an offline quality pipeline.
- **July 2026:** a fresh Ollama 0.31.2 sweep benchmarked 15 compact models over 135 trials. Qwen 3.5 4B was the only 9/9 model.
- **Current:** the rename workflow is gone. The application is a non-destructive hot-folder processor that produces a cumulative Markdown expense report.

## Features

- Fully local receipt processing through Ollama; no cloud runtime or API key.
- Qwen 3.5 4B selected from measured Ollama 0.31.2 results.
- Sequential processing with one model warm-up and configurable keep-alive.
- Original images are never renamed, moved, modified, or deleted.
- Content-based SHA-256 deduplication, independent of filenames.
- Failed receipts remain retryable on the next run.
- Atomic updates to state, the Markdown report, and the HTML comparison after each receipt.
- Per-receipt amounts and a cumulative grand total.
- Exact dependency pins, offline tests, linting, and coverage enforcement.

## Workflow

1. Copy JPEG, PNG, GIF, or WebP receipts into `hot_folder/`.
2. Run `./scanHotFolder.sh`.
3. Read `hot_folder/receipt-report.md` or open `hot_folder/compare.html` to see receipts alongside their detected amounts.

The scanner processes new receipt content sequentially and leaves every source image unchanged. It records successful SHA-256 fingerprints in `hot_folder/.sales-slip-scanner.json`, so unchanged files are never counted twice even when copied under another name.

Failed images remain eligible for the next run. The state, Markdown report, and HTML comparison are each replaced atomically after every attempted receipt, and the Ollama model is warmed once and retained for ten minutes by default.

## Build and verify

Use Python 3.14.11 and a running local [Ollama](https://ollama.com) server. If `python3` is a different version, the pipeline uses a matching interpreter that [uv](https://docs.astral.sh/uv/) has installed (for example via `uv python install 3.14.11`). Set `SYSTEM_PYTHON` to an interpreter path to choose one explicitly.

```bash
git clone https://github.com/marcelpetrick/sales-slip-scanner-ng.git
cd sales-slip-scanner-ng
ollama pull qwen3.5:4b
./localPipeline.sh
```

`pyproject.toml` defines direct dependencies and the build. `constraints.txt` pins the resolved runtime and development packages. The pipeline creates or reuses `.venv` and installs those pins before running Ruff lint and formatting checks, pytest, and coverage. As its final local step, it processes the existing `test_images/slip2_1093.jpg` fixture through the real Ollama server and verifies the expected `10,93 €` result.

GitHub Actions runs the offline pipeline on every push to `master` and on release tags. It checks the shell scripts, builds and smoke-tests the wheel, audits the resolved dependencies, and publishes a JSON coverage report. The live Ollama extraction runs locally. A passing local run reports:

```text
========== Local Pipeline Summary ==========
Python           : PASS 3.14.11
Virtualenv       : PASS .venv is available
Dependencies     : PASS pyproject.toml installed
Ruff             : PASS 0 violations
Tests+Coverage   : PASS line and branch coverage each at least 99%
Ollama smoke     : PASS slip2_1093.jpg -> 10,93 €
============================================
```

## Run the hot folder

```bash
mkdir -p hot_folder
cp ~/receipts/*.jpg hot_folder/
./scanHotFolder.sh
```

Example output:

```text
Hot folder : /repo/sales-slip-scanner-ng/hot_folder
Report     : /repo/sales-slip-scanner-ng/hot_folder/receipt-report.md
Model      : qwen3.5:4b
Found 3 new receipt(s) [model: qwen3.5:4b]
Warming model and keeping it loaded for 10m …
  fuel.jpg … OK (79,49 €)
  groceries-a.jpg … OK (28,41 €)
  groceries-b.jpg … OK (10,93 €)

========== Receipt Summary ==========
Processed this run : 3
Failed this run    : 0
All receipts      : 3
Grand total       : 118,83 €
Report            : .../hot_folder/receipt-report.md
Compare page      : .../hot_folder/compare.html
=====================================
```

The generated report resembles:

```markdown
# Receipt Report

| Receipt | Amount | Processed | SHA-256 |
|---|---:|---|---|
| fuel.jpg | 79,49 € | ... | `abc123...` |
| groceries-a.jpg | 28,41 € | ... | `def456...` |
| groceries-b.jpg | 10,93 € | ... | `789abc...` |

## Grand total: 118,83 €
```

## Configuration

The shell wrapper validates Python, Ollama connectivity, and exact model availability before starting. Paths and warm duration can be configured either with arguments or environment variables:

```bash
./scanHotFolder.sh --hot-folder /data/receipts --report /data/receipt-total.md
./scanHotFolder.sh --keep-alive 30m

RECEIPT_HOT_FOLDER=/data/receipts \
RECEIPT_REPORT=/data/receipt-total.md \
RECEIPT_KEEP_ALIVE=30m \
./scanHotFolder.sh
```

The report path controls the Markdown output. The HTML comparison stays in the hot folder as `compare.html`, alongside the receipt images it displays.

`RECEIPT_MODEL` or `--model` can select another locally installed vision model. The default remains `qwen3.5:4b`; missing models are never downloaded implicitly.

The Python entry point exposes the same options:

```bash
.venv/bin/python salesSlipScanner.py --help
```

## Ollama 0.31.2 benchmark

Only the fresh Ollama 0.31.2 sweep is used for current model selection. Fifteen models were tested on three annotated receipts with three runs per image, producing 135 trials.

| # | Model | Exact | Stable receipts | Warm median |
|---:|---|---:|---:|---:|
| 1 | **Qwen 3.5 4B** ← default | **9/9** | **3/3** | 0.46 s |
| 2 | Ministral 3 3B | 6/9 | 2/3 | 0.32 s |
| 3 | Qwen 3.5 2B | 6/9 | 2/3 | 0.40 s |
| 4 | Gemma 3 4B | 6/9 | 2/3 | 0.53 s |
| 5 | MiniCPM-V 2.6 8B | 6/9 | 2/3 | 0.68 s |
| 6 | MiniCPM-V 4.5 8B | 6/9 | 2/3 | 0.70 s |

The run used Flash Attention disabled, f16 KV cache, and an NVIDIA RTX A2000 8 GB Laptop GPU. Three source images are a compatibility smoke test, not a production accuracy estimate; full data remains in [`results.md`](localVisionModelTest/results.md), [`results.json`](localVisionModelTest/results.json), and the [one-page PDF](localVisionModelTest/results.pdf).

## Project layout

```text
hot_folder/                   runtime receipts, state, Markdown report, and HTML comparison
scanHotFolder.sh              robust operator entry point
salesSlipScanner.py           hot-folder orchestration and reporting
receipt_ocr.py                local image preparation, prompt, and parsing
test_images/                  annotated smoke-test receipts
localVisionModelTest/         benchmark harness and Ollama 0.31.2 results
tests/                        offline scanner and benchmark tests
localPipeline.sh              local quality checks and Ollama smoke test
constraints.txt               pinned runtime and development environment
docs/                         project documentation and screenshots
```

## Development

```bash
./localPipeline.sh
```

The coverage gate measures executable lines and branches across `salesSlipScanner.py`, `receipt_ocr.py`, and the benchmark harness in `localVisionModelTest/benchmark.py`. Each metric must reach 99%. Set `COVERAGE_REPORT` to a file path to keep the machine-readable report.

When refreshing dependencies, regenerate the constraints with `uv pip compile --universal --extra dev pyproject.toml -o constraints.txt` and rerun the pipeline. See the [changelog](docs/changelog.md) for release changes.
