#!/usr/bin/env bash
# Symbol-level allocation check for the library.
#
# Compiles src/zpse_unity.c twice (default and -DZPSE_MT) and inspects the
# undefined symbols with nm. Any heap allocator, memory-mapping primitive or
# runtime TLS helper is a failure. The check is independent of the host
# allocator's runtime behaviour: even an allocation path that is never taken
# during a test still shows up as an undefined symbol.
set -u

repo="$(cd "$(dirname "$0")/../.." && pwd)"
inc="$repo/include"
unity="$repo/src/zpse_unity.c"
tmp="${TMPDIR:-/tmp}/zpse-noalloc"
mkdir -p "$tmp"

CC="${CC:-gcc}"
NM="${NM:-}"
if [ -z "$NM" ]; then
    if command -v nm >/dev/null 2>&1; then
        NM=nm
    elif command -v llvm-nm >/dev/null 2>&1; then
        NM=llvm-nm
    else
        echo "NO-ALLOC CHECK FAILED: neither nm nor llvm-nm is on PATH"
        exit 1
    fi
fi

# Forbidden basenames after normalising symbol prefixes/suffixes.
forbidden="
malloc calloc realloc reallocarray free
aligned_alloc aligned_free posix_memalign memalign valloc pvalloc
alloca
strdup strndup wcsdup
mmap mmap64 munmap mremap sbrk brk
VirtualAlloc VirtualAllocEx VirtualFree VirtualReAlloc
HeapAlloc HeapReAlloc HeapFree HeapCreate
LocalAlloc LocalFree GlobalAlloc GlobalFree
emutls_get_address tls_get_addr
"

normalise() {
    local s="$1"
    s="${s#@}"          # PE stdcall suffix when nm prints it separately
    s="${s%%@*}"        # versioned symbol suffix
    while [ "${s#_}" != "$s" ]; do
        s="${s#_}"      # leading underscore / __imp_ decoration
    done
    s="${s#imp_}"
    while [ "${s#_}" != "$s" ]; do
        s="${s#_}"
    done
    printf '%s' "$s"
}

is_forbidden() {
    local name="$1" f
    for f in $forbidden; do
        if [ "$name" = "$f" ]; then
            return 0
        fi
    done
    return 1
}

fail=0

scan_object() {
    local obj="$1" mode="$2" syms bad line sym norm

    syms="$tmp/$mode.syms"
    if ! "$NM" -u "$obj" > "$syms"; then
        echo "NO-ALLOC CHECK FAILED: nm ($mode)"
        fail=1
        return
    fi
    bad=""
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        sym="${line##* }"
        norm="$(normalise "$sym")"
        if is_forbidden "$norm"; then
            bad="$bad $sym"
        fi
    done < "$syms"
    if [ -n "$bad" ]; then
        echo "NO-ALLOC CHECK FAILED ($mode): allocator/TLS symbols:$bad"
        fail=1
    else
        echo "ok ($mode): no allocator or runtime-TLS symbols"
    fi
}

for mode in default mt; do
    obj="$tmp/zpse_unity.$mode.o"
    echo "=== build zpse_unity ($mode) ==="
    if [ "$mode" = mt ]; then
        if ! "$CC" -std=c11 -O2 -DZPSE_MT -I "$inc" -c "$unity" -o "$obj"; then
            echo "NO-ALLOC CHECK FAILED: build ($mode)"
            fail=1
            continue
        fi
    elif ! "$CC" -std=c11 -O2 -I "$inc" -c "$unity" -o "$obj"; then
        echo "NO-ALLOC CHECK FAILED: build ($mode)"
        fail=1
        continue
    fi
    scan_object "$obj" "$mode"
done

# The AVX2 path is normally compiled out on Windows gcc, so syntax-check it
# explicitly: a mistake in an AVX2-only body must not hide behind the host's
# default ABI setting.
echo "=== build zpse_unity (avx2 syntax) ==="
if ! "$CC" -std=c11 -O2 -DZPSE_AVX2_ABI_OK=1 -I "$inc" \
    -fsyntax-only "$unity"; then
    echo "NO-ALLOC CHECK FAILED: AVX2 syntax build"
    fail=1
else
    echo "ok (avx2 syntax): AVX2 code compiles"
fi

# The vendored LZ4 unit is independently compilable and must not bring its
# heap-backed streaming API back when built outside the unity file.
echo "=== build vendored lz4 (standalone) ==="
lz4obj="$tmp/lz4.vendor.o"
if ! "$CC" -std=c11 -O2 -I "$repo/src/vendor" \
    -c "$repo/src/vendor/lz4.c" -o "$lz4obj"; then
    echo "NO-ALLOC CHECK FAILED: build (vendor lz4)"
    fail=1
else
    scan_object "$lz4obj" "vendor-lz4"
fi

if [ "$fail" -eq 0 ]; then
    echo "NO-ALLOC CHECK PASS"
else
    echo "NO-ALLOC CHECK FAILED"
fi
exit "$fail"
