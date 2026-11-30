#!/usr/bin/env bash
# Clone upstream ggml-org/llama.cpp, apply patches/llama-cpp-clamp-steer.patch,
# and build llama-cli, llama-server, and llama-bench with automatic CUDA/Metal/CPU detection.

set -euo pipefail

UPSTREAM_URL="https://github.com/ggml-org/llama.cpp.git"
PINNED_COMMIT="9a278b02b83d476d7c9758c8c91e32392f896e66"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_FILE="${REPO_ROOT}/patches/llama-cpp-clamp-steer.patch"

SRC_DIR="${REPO_ROOT}/third_party/llama.cpp"
USE_LATEST=0
BACKEND="auto"
CLEAN_BUILD=0
JOBS=""

usage() {
    cat <<'EOF'
Usage: ./scripts/build-llama-cpp.sh [OPTIONS]

Options:
  --latest          Checkout upstream master HEAD instead of the pinned commit
  --dir PATH        Checkout directory (default: ./third_party/llama.cpp)
  --cuda            Force CUDA backend (-DGGML_CUDA=ON)
  --metal           Force Apple Metal backend (-DGGML_METAL=ON)
  --cpu             Force CPU-only build
  -j, --jobs N      Parallel build jobs (default: auto-detected CPU count)
  --clean           Remove existing build directory before configuring
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --latest)
            USE_LATEST=1
            shift
            ;;
        --dir)
            if [[ $# -lt 2 ]]; then
                echo "error: --dir requires a path argument" >&2
                exit 2
            fi
            SRC_DIR="$2"
            shift 2
            ;;
        --cuda)
            BACKEND="cuda"
            shift
            ;;
        --metal)
            BACKEND="metal"
            shift
            ;;
        --cpu)
            BACKEND="cpu"
            shift
            ;;
        -j|--jobs)
            if [[ $# -lt 2 ]]; then
                echo "error: $1 requires an integer argument" >&2
                exit 2
            fi
            JOBS="$2"
            shift 2
            ;;
        --clean)
            CLEAN_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "error: patch file not found at ${PATCH_FILE}" >&2
    exit 1
fi

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    elif command -v sysctl >/dev/null 2>&1; then
        JOBS="$(sysctl -n hw.ncpu)"
    else
        JOBS=4
    fi
fi

if [[ "${BACKEND}" == "auto" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        BACKEND="metal"
    elif command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
        BACKEND="cuda"
    else
        BACKEND="cpu"
    fi
fi

echo "==> Upstream repo: ${UPSTREAM_URL}"
if [[ "${USE_LATEST}" -eq 1 ]]; then
    echo "==> Target ref:    master (latest)"
else
    echo "==> Target ref:    ${PINNED_COMMIT} (pinned)"
fi
echo "==> Source dir:    ${SRC_DIR}"
echo "==> Backend:       ${BACKEND} (jobs=${JOBS})"

if [[ ! -d "${SRC_DIR}/.git" ]]; then
    mkdir -p "${SRC_DIR}"
    if [[ "${USE_LATEST}" -eq 1 ]]; then
        git clone --depth 1 "${UPSTREAM_URL}" "${SRC_DIR}"
    else
        git -C "${SRC_DIR}" init -q
        git -C "${SRC_DIR}" remote add origin "${UPSTREAM_URL}"
        git -C "${SRC_DIR}" fetch --depth 1 origin "${PINNED_COMMIT}"
        git -C "${SRC_DIR}" checkout -q FETCH_HEAD
    fi
else
    if [[ "${USE_LATEST}" -eq 1 ]]; then
        echo "==> Updating existing checkout to upstream master..."
        git -C "${SRC_DIR}" reset --hard -q
        git -C "${SRC_DIR}" clean -fd -q -e build/
        git -C "${SRC_DIR}" fetch --depth 1 origin master
        git -C "${SRC_DIR}" checkout -q FETCH_HEAD
    fi
fi

# Idempotent patch application
if git -C "${SRC_DIR}" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "==> Patch already applied; skipping git apply."
else
    echo "==> Applying ${PATCH_FILE}..."
    if ! git -C "${SRC_DIR}" apply --check "${PATCH_FILE}" >/dev/null 2>&1; then
        if [[ "${USE_LATEST}" -eq 1 ]]; then
            echo "error: patch did not apply cleanly to latest upstream HEAD." >&2
            echo "Re-run without --latest to build against pinned commit ${PINNED_COMMIT}." >&2
            exit 1
        fi
        # Reset pinned working tree cleanly if left partially modified
        git -C "${SRC_DIR}" reset --hard -q "${PINNED_COMMIT}" 2>/dev/null || {
            git -C "${SRC_DIR}" fetch --depth 1 origin "${PINNED_COMMIT}"
            git -C "${SRC_DIR}" checkout -f -q FETCH_HEAD
        }
    fi
    git -C "${SRC_DIR}" apply "${PATCH_FILE}"
fi

BUILD_DIR="${SRC_DIR}/build"
if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
    rm -rf "${BUILD_DIR}"
fi

CMAKE_ARGS=(
    -S "${SRC_DIR}"
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DLLAMA_BUILD_TESTS=OFF
)

case "${BACKEND}" in
    cuda)
        CMAKE_ARGS+=(-DGGML_CUDA=ON)
        if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
            CMAKE_ARGS+=(-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc)
        fi
        ;;
    metal)
        CMAKE_ARGS+=(-DGGML_METAL=ON)
        ;;
    cpu)
        CMAKE_ARGS+=(-DGGML_CUDA=OFF -DGGML_METAL=OFF)
        ;;
    *)
        echo "error: unsupported backend ${BACKEND}" >&2
        exit 2
        ;;
esac

echo "==> Configuring CMake..."
cmake "${CMAKE_ARGS[@]}"

echo "==> Building llama-cli, llama-server, llama-bench..."
cmake --build "${BUILD_DIR}" --target llama-cli llama-server llama-bench -j "${JOBS}"

BIN_DIR="${BUILD_DIR}/bin"
echo ""
echo "Build complete:"
echo "  llama-cli:    ${BIN_DIR}/llama-cli"
echo "  llama-server: ${BIN_DIR}/llama-server"
echo "  llama-bench:  ${BIN_DIR}/llama-bench"
