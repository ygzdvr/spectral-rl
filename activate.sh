#!/usr/bin/env bash
# Source this in any shell before running uv commands or scripts/.
#   source activate.sh
#
# Keeps the uv cache on /scratch (home quota is small), and activates the
# project venv built by ``uv sync``.

_STJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export UV_CACHE_DIR="${_STJ_ROOT}/.uv-cache"
mkdir -p "${UV_CACHE_DIR}"

# Activate the project venv if it exists.
if [ -f "${_STJ_ROOT}/.venv/bin/activate" ]; then
    # shellcheck source=/dev/null
    source "${_STJ_ROOT}/.venv/bin/activate"
    echo "activated: ${VIRTUAL_ENV}"
    echo "uv cache:  ${UV_CACHE_DIR}"
else
    echo "no .venv — run:  uv sync --extra rl --extra dev"
    echo "uv cache:  ${UV_CACHE_DIR}"
fi

unset _STJ_ROOT
