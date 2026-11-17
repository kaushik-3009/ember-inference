#!/usr/bin/env bash
# Local pre-push gate. Runs each check separately and reports its real exit status.
# Hosted CI (no GPU) runs only the static and CPU tiers; this script also runs the GPU and
# real-weight tiers (DESIGN.md §8).
#
# Usage: scripts/gate.sh [--cpu-only]
# pytest exit code 5 ("no tests collected") is reported as NO TESTS, never as PASS.
set -uo pipefail
cd "$(dirname "$0")/.."

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/ember}"
RUN=(uv run --frozen)

cpu_only=0
[[ "${1:-}" == "--cpu-only" ]] && cpu_only=1

declare -a names results
fail=0

check() {
  local name="$1"; shift
  echo
  echo "=== $name: $*"
  "$@"
  local rc=$?
  local status
  case "$rc" in
    0) status="PASS" ;;
    5) status="NO TESTS" ;;
    *) status="FAIL (exit $rc)"; fail=1 ;;
  esac
  names+=("$name"); results+=("$status")
}

check "ruff lint"     "${RUN[@]}" ruff check .
check "ruff format"   "${RUN[@]}" ruff format --check .
check "mypy"          "${RUN[@]}" mypy
check "unit (cpu)"    "${RUN[@]}" pytest tests/unit -q
check "integration"   "${RUN[@]}" pytest tests/integration -q
if [[ $cpu_only -eq 0 ]]; then
  check "kernels (gpu)" "${RUN[@]}" pytest tests/kernels -q -m gpu
  check "golden (gpu)"  "${RUN[@]}" pytest tests/golden -q
fi

echo
echo "=== summary"
for i in "${!names[@]}"; do printf '%-16s %s\n' "${names[$i]}" "${results[$i]}"; done
exit $fail
