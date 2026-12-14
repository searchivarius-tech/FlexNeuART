#!/usr/bin/env bash
set -e
if [[ -z "${COLLECT_ROOT:-}" && "$1" != "--help" && "$1" != "-h" ]]; then
  echo "Set COLLECT_ROOT to the collections directory." >&2
  exit 1
fi
if [[ -n "${COLLECT_ROOT:-}" ]]; then
  COLLECT_ROOT=$(cd -- "$COLLECT_ROOT" && pwd -P)
  export COLLECT_ROOT
fi
cd "$(dirname "$0")/.."
if [[ -n "${COLLECT_ROOT:-}" ]]; then
  source ./config.sh
  export EXPER_SUBDIR DERIVED_DATA_SUBDIR TRECRUNS_SUBDIR
fi
exec python ./exper/cache_runs.py "$@"
