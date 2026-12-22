#!/usr/bin/env bash
# Builds the reference library from the full implementation (default: src/, include/) for shipping with the
# tests: optimized, without debug information and stripped (see tests/reference/CMakeLists.txt). Checks
# that it contains no debug information and no names of the reference implementation.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

output="$(dirname "$PREBUILT_REFERENCE")"
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output) output="$2"; shift ;;
        *) args+=("$1") ;;
    esac
    shift
done
BUILD_DIR="$REPO_ROOT/build-reference"
SRC_DIR="$REFERENCE_SRC_DIR"
INCLUDE_DIR="$REFERENCE_INCLUDE_DIR"
parse_common_args "Usage: $0 [--output DIR] [--src DIR] [--include DIR] [--build-dir DIR] [-j N]

Builds libdnn_ref.a from the full implementation (default: src/ and include/, see --src and
--include) and copies it to DIR
(default: tests/reference/prebuilt/). Build it with the same compiler the tests will be run with
(on the cluster: module load gcc/13 cmake/4.2)." "${args[@]+"${args[@]}"}"

configure -DDNN_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release -DDNN_REF_PREBUILT="" -DDNN_REF_SRC_DIR="$SRC_DIR" \
          -DDNN_REF_INCLUDE_DIR="$INCLUDE_DIR"
cmake --build "$BUILD_DIR" --target dnn_ref -j "$JOBS"

library="$BUILD_DIR/tests/reference/libdnn_ref.a"
fail() {
    echo "error: $1" >&2
    exit 1
}
if objdump -h "$library" | grep -q '\.debug'; then
    fail "the reference library contains debug information"
fi
# only the bridge functions (namespace dnnref) may be defined as named, non-weak symbols
exported="$(nm -C -g --defined-only "$library" | grep -E ' [A-Za-z] ' | grep -vE ' [WVu] | dnnref::' || true)"
if [[ -n "$exported" ]]; then
    echo "$exported" | head -n 10 >&2
    fail "the reference library defines symbols other than the bridge functions in namespace dnnref"
fi
if nm "$library" | grep -q 'dnn_ref'; then
    fail "the reference library contains symbol names of the reference implementation (namespace dnn_ref)"
fi

mkdir -p "$output"
cp "$library" "$output/"
echo
echo "Reference library: $output/libdnn_ref.a"
echo "Compiler:          $(grep '^CMAKE_CXX_COMPILER:' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2) ($("$(grep '^CMAKE_CXX_COMPILER:' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2)" -dumpfullversion))"
