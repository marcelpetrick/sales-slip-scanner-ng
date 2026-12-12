#!/usr/bin/env bash
# Run the repository's local quality gates and always print a final summary.

set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON="${VENV_DIR}/bin/python"
REQUIRED_PYTHON="$(cat "${ROOT_DIR}/.python-version")"
SYSTEM_PYTHON="${SYSTEM_PYTHON:-}"
PIPELINE_LOG_DIR=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

declare -a SUMMARY_LINES=()

VENV_OK=0
PYTHON_OK=0
INSTALL_OK=0
LINT_OK=0
TESTS_OK=0
OLLAMA_SMOKE_OK=0

log() {
    printf '[INFO] %s\n' "$*"
}

error() {
    printf '[ERROR] %s\n' "$*" >&2
}

mark_result() {
    local label="$1"
    local status="$2"
    local details="$3"
    SUMMARY_LINES+=("$(printf '%-16s : %-4s %s' "${label}" "${status}" "${details}")")
}

run_with_log() {
    local log_path="$1"
    shift
    "$@" 2>&1 | tee "${log_path}"
    return "${PIPESTATUS[0]}"
}

extract_ruff_details() {
    local log_path="$1"
    local found_line

    if grep -q "All checks passed" "${log_path}"; then
        printf '%s\n' "0 violations"
        return
    fi
    found_line="$(grep -E "Found [0-9]+ error" "${log_path}" | tail -n 1 || true)"
    printf '%s\n' "${found_line:-see Ruff output}"
}

check_coverage() {
    "${PYTHON}" - "${COVERAGE_FILE}.json" <<'PYTHON'
import json
import sys
from pathlib import Path

totals = json.loads(Path(sys.argv[1]).read_text())["totals"]
metrics = (
    ("line", totals["covered_lines"], totals["num_statements"]),
    ("branch", totals["covered_branches"], totals["num_branches"]),
)
passed = True
for label, covered, total in metrics:
    percentage = covered / total if total else 0
    print(f"{label.capitalize()} coverage: {covered}/{total} ({percentage:.2%})")
    passed &= total > 0 and covered * 100 >= total * 99
if not passed:
    sys.exit("Line and branch coverage must each reach 99%.")
PYTHON
}

run_ollama_smoke_test() {
    local smoke_dir="${PIPELINE_LOG_DIR}/ollama-smoke"
    local source_image="${ROOT_DIR}/test_images/slip2_1093.jpg"
    local expected_row='| slip2_1093.jpg | 10,93 € |'
    local report="${smoke_dir}/receipt-report.md"
    local model="${RECEIPT_MODEL:-qwen3.5:4b}"

    [[ -f "${source_image}" ]] || {
        error "Smoke-test fixture is missing: ${source_image}"
        return 1
    }

    mkdir -p "${smoke_dir}"
    cp "${source_image}" "${smoke_dir}/"

    if ! run_with_log "${PIPELINE_LOG_DIR}/ollama-smoke.log" \
        env RECEIPT_MODEL="${model}" \
        "${ROOT_DIR}/scanHotFolder.sh" \
        --hot-folder "${smoke_dir}" \
        --report "${report}"; then
        return 1
    fi

    if ! grep -Fq "${expected_row}" "${report}"; then
        error "Ollama smoke test did not extract the expected 10,93 € amount."
        return 1
    fi
}

python_version() {
    "$1" -c 'import platform; print(platform.python_version())' 2>/dev/null
}

# Use SYSTEM_PYTHON when given; otherwise prefer python3 and fall back to an
# installed interpreter that uv can locate for the pinned version.
resolve_system_python() {
    local candidate
    [[ -n "${SYSTEM_PYTHON}" ]] && return 0
    SYSTEM_PYTHON="python3"
    [[ "$(python_version python3)" == "${REQUIRED_PYTHON}" ]] && return 0
    command -v uv >/dev/null 2>&1 || return 0
    candidate="$(uv python find --system --no-python-downloads "${REQUIRED_PYTHON}" 2>/dev/null)" || return 0
    if [[ "$(python_version "${candidate}")" == "${REQUIRED_PYTHON}" ]]; then
        log "Using uv-managed Python ${REQUIRED_PYTHON}: ${candidate}"
        SYSTEM_PYTHON="${candidate}"
    fi
}

print_summary() {
    printf '\n========== Local Pipeline Summary ==========\n'
    local line
    for line in "${SUMMARY_LINES[@]}"; do
        printf '%s\n' "${line}"
    done
    printf '============================================\n'
}

# shellcheck disable=SC2329  # Invoked by the EXIT trap in main.
cleanup() {
    rm -rf -- "${PIPELINE_LOG_DIR}"
}

prepare_virtual_environment() {
    if [[ -x "${PYTHON}" ]]; then
        if [[ "$("${PYTHON}" -c 'import platform; print(platform.python_version())')" != \
              "${REQUIRED_PYTHON}" ]]; then
            error "Existing .venv does not use Python ${REQUIRED_PYTHON}. Remove it and rerun."
            return 1
        fi
        log "Using existing virtual environment: ${VENV_DIR}"
        return 0
    fi
    log "Creating virtual environment: ${VENV_DIR}"
    "${SYSTEM_PYTHON}" -m venv "${VENV_DIR}"
}

main() {
    local ruff_details=""
    local exit_code=1

    PIPELINE_LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sales-slip-scanner-pipeline.XXXXXXXX")" || return 1
    trap cleanup EXIT
    export COVERAGE_FILE="${PIPELINE_LOG_DIR}/.coverage"

    resolve_system_python
    if [[ "$(python_version "${SYSTEM_PYTHON}")" == "${REQUIRED_PYTHON}" ]]; then
        PYTHON_OK=1
        mark_result "Python" "PASS" "${REQUIRED_PYTHON}"
    else
        mark_result "Python" "FAIL" "Python ${REQUIRED_PYTHON} is required"
    fi

    if [[ "${PYTHON_OK}" -eq 1 ]] && prepare_virtual_environment; then
        VENV_OK=1
        mark_result "Virtualenv" "PASS" ".venv is available"
    else
        mark_result "Virtualenv" "FAIL" "Could not create or reuse a Python ${REQUIRED_PYTHON} .venv"
    fi

    if [[ "${VENV_OK}" -eq 1 ]]; then
        log "Installing project and development dependencies from pyproject.toml."
        # Build from a staging directory so generated copies stay outside the lint scope.
        local package_source="${PIPELINE_LOG_DIR}/package"
        if mkdir "${package_source}" && \
            cp "${ROOT_DIR}"/{pyproject.toml,LICENSE,README.md,receipt_ocr.py,salesSlipScanner.py} "${package_source}/" && \
            run_with_log "${PIPELINE_LOG_DIR}/dependencies.log" \
                "${PYTHON}" -m pip install --quiet --constraint "${ROOT_DIR}/constraints.txt" "${package_source}[dev]"; then
            INSTALL_OK=1
            mark_result "Dependencies" "PASS" "pyproject.toml installed"
        else
            mark_result "Dependencies" "FAIL" "Dependency installation failed"
        fi
    else
        mark_result "Dependencies" "SKIP" "Virtualenv is unavailable"
    fi

    if [[ "${INSTALL_OK}" -eq 1 ]]; then
        log "Running Ruff across all repository Python code."
        if run_with_log "${PIPELINE_LOG_DIR}/ruff.log" \
            "${PYTHON}" -m ruff check --no-cache "${ROOT_DIR}" && \
            "${PYTHON}" -m ruff format --check --no-cache "${ROOT_DIR}"; then
            LINT_OK=1
            ruff_details="$(extract_ruff_details "${PIPELINE_LOG_DIR}/ruff.log")"
            mark_result "Ruff" "PASS" "${ruff_details}"
        else
            ruff_details="$(extract_ruff_details "${PIPELINE_LOG_DIR}/ruff.log")"
            mark_result "Ruff" "FAIL" "${ruff_details}"
        fi

        log "Running pytest with coverage."
        if run_with_log "${PIPELINE_LOG_DIR}/pytest.log" \
            "${PYTHON}" -m pytest "${ROOT_DIR}/tests" \
            -p no:cacheprovider \
            --basetemp "${PIPELINE_LOG_DIR}/pytest" \
            --tb=short \
            -q \
            --cov-branch \
            --cov=salesSlipScanner \
            --cov=receipt_ocr \
            --cov=localVisionModelTest.benchmark \
            --cov-report=term-missing \
            --cov-report="json:${COVERAGE_FILE}.json" \
            --cov-fail-under=80 && \
            { [[ -z "${COVERAGE_REPORT:-}" ]] || cp "${COVERAGE_FILE}.json" "${COVERAGE_REPORT}"; } && \
            check_coverage; then
            TESTS_OK=1
            mark_result "Tests+Coverage" "PASS" "line and branch coverage each at least 99%"
        else
            mark_result "Tests+Coverage" "FAIL" "see pytest and coverage output"
        fi
    else
        mark_result "Ruff" "SKIP" "Dependencies are unavailable"
        mark_result "Tests+Coverage" "SKIP" "Dependencies are unavailable"
    fi

    if [[ "${GITHUB_ACTIONS:-false}" == "true" ]]; then
        OLLAMA_SMOKE_OK=1
        mark_result "Ollama smoke" "SKIP" "local-only stage"
    elif [[ "${PYTHON_OK}" -eq 1 && "${VENV_OK}" -eq 1 && "${INSTALL_OK}" -eq 1 && \
            "${LINT_OK}" -eq 1 && "${TESTS_OK}" -eq 1 ]]; then
        log "Running the final local Ollama smoke test with test_images/slip2_1093.jpg."
        if run_ollama_smoke_test; then
            OLLAMA_SMOKE_OK=1
            mark_result "Ollama smoke" "PASS" "slip2_1093.jpg -> 10,93 €"
        else
            mark_result "Ollama smoke" "FAIL" "see Ollama smoke-test output"
        fi
    else
        mark_result "Ollama smoke" "SKIP" "earlier mandatory stage failed"
    fi

    if [[ "${PYTHON_OK}" -eq 1 && "${VENV_OK}" -eq 1 && "${INSTALL_OK}" -eq 1 && \
          "${LINT_OK}" -eq 1 && "${TESTS_OK}" -eq 1 && "${OLLAMA_SMOKE_OK}" -eq 1 ]]; then
        exit_code=0
        log "localPipeline.sh completed successfully"
    else
        error "localPipeline.sh completed with failing mandatory stage(s)"
    fi

    print_summary
    exit "${exit_code}"
}

main "$@"
