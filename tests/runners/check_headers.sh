#!/usr/bin/env bash
# Compile every public header on its own. A header must include its own
# dependencies, in C11 and in C++17. Both compilers are required: a missing
# C++ compiler is a failure, not a skipped check.
#
# Run from anywhere. Uses $CC (default gcc) and $CXX (default: first of g++,
# clang++, c++ on PATH). Exits 0 with "HEADERS OK" only when all checks pass.
set -u
set -o pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
inc="$repo/include"
tmp="${TMPDIR:-/tmp}/zpse-headers"
mkdir -p "$tmp"

CC="${CC:-gcc}"
CXX="${CXX:-}"
if [ -z "$CXX" ]; then
    for c in g++ clang++ c++; do
        if command -v "$c" >/dev/null 2>&1; then
            CXX="$c"
            break
        fi
    done
fi

if [ -z "$CXX" ]; then
    echo "HEADER CHECK FAILED: C++ compiler not found (set CXX)"
    exit 1
fi

fail=0
for h in "$inc"/zpse/*.h; do
    base="$(basename "$h")"
    csrc="$tmp/hdr_${base}.c"
    printf '#include "zpse/%s"\nint main(void) { return 0; }\n' "$base" > "$csrc"
    if ! "$CC" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -I "$inc" \
        -fsyntax-only "$csrc"; then
        echo "FAIL: $base (C11)"
        fail=1
    fi
    cppsrc="$tmp/hdr_${base}.cpp"
    printf '#include "zpse/%s"\nint main() { return 0; }\n' "$base" > "$cppsrc"
    if ! "$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I "$inc" \
        -fsyntax-only "$cppsrc"; then
        echo "FAIL: $base (C++17)"
        fail=1
    fi
done

if [ "$fail" -eq 0 ]; then
    echo "HEADERS OK (C11 + C++17)"
else
    echo "HEADER CHECK FAILED"
fi
exit "$fail"
