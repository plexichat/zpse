#!/usr/bin/env bash
# The frontier: zpse against zstd / lz4 / zlib / brotli on the corpora this
# codec is actually sold against -- the 25-case columnar matrix, Silesia, and
# real prose -- in one report with the gap on every row.
#
# Two tables, because they answer two different questions:
#   * 25-case matrix (block mode): every codec framed identically at 64 KiB
#     blocks. Same bytes in, same block size, so a ratio difference is the
#     codec and nothing else. This is the strong ground.
#   * files (file mode): one whole-file call per codec, which is how these
#     compressors are really used. zstd gets its multi-megabyte window here
#     and a zpse frame still has independent 64 KiB blocks, so this is the
#     honest place to see the text and memory-page weakness.
#
# Usage: bash tests/benchmarks/frontier.sh
#   ITERS=8         timed iterations per block per rep (block mode)
#   REPS=3          reps per measurement
#   SIZE=4194304    bytes per generated case (multiple of 64 KiB)
#   BLK_KB=64       zpse block size in file mode (16/32/64/128/256)
#   SILESIA_DIR=... use an already-extracted corpus instead of downloading
#   SKIP_SILESIA=1  columnar + text only
#   WORK=...        build/corpus directory (default a temp dir)
#   OUT=...         report path (default $WORK/frontier.md)
#   CC=gcc          compiler for corpus_write and the harness
#
# Nothing is written to the repository. A missing rival runtime is skipped
# with a line, never reported as zero. Exit 0 unless a build, a corpus step
# or a codec row failed -- the report is printed either way.
set -uo pipefail

# Native Windows gcc cannot read /c/... paths: every path handed to the
# compiler or to a built binary goes out in C:/ form while bash keeps
# working either way. D1 owns fixing that for the whole harness; this script
# only has to be honest about it.
native=0
case "$(uname -s 2>/dev/null)" in
MINGW* | MSYS* | CYGWIN*) native=1 ;;
esac
exe=""
[ "$native" = 1 ] && exe=".exe"
wpath() {
    if [ "$native" = 1 ] && command -v cygpath >/dev/null 2>&1; then
        cygpath -m "$1"
    else
        printf '%s' "$1"
    fi
}

repo="$(cd "$(dirname "$0")/../.." && pwd)"
[ "$native" = 1 ] && repo="$(wpath "$repo")"
inc="$repo/include"
unity="$repo/src/zpse_unity.c"
CC="${CC:-gcc}"
ITERS="${ITERS:-8}"
REPS="${REPS:-3}"
SIZE="${SIZE:-4194304}"
BLK_KB="${BLK_KB:-64}"
SKIP_SILESIA="${SKIP_SILESIA:-0}"

work="${WORK:-}"
if [ -z "$work" ]; then
    work="$(mktemp -d "${TMPDIR:-/tmp}/zpse-frontier.XXXXXX" 2>/dev/null)" ||
        { echo "frontier: no writable temp directory" >&2; exit 1; }
fi
mkdir -p "$work" || exit 1
out="${OUT:-$work/frontier.md}"
log="$work/build.log"

fail() {
    echo "frontier: $*" >&2
    [ -f "$log" ] && tail -20 "$log" >&2
    exit 1
}

# ---- build ---------------------------------------------------------------
{
    "$CC" -std=c11 -O2 -DNDEBUG -I"$inc" "$repo/tests/corpus/corpus_write.c" \
        -o "$(wpath "$work/corpus_write$exe")"
} >>"$log" 2>&1 || fail "building corpus_write"

ldl=""
[ "$native" = 0 ] && ldl="-ldl"
{
    # -Wall -Wextra -Werror: the harness is held to the library's own bar.
    "$CC" -std=c11 -O2 -DNDEBUG -Wall -Wextra -Werror -I"$inc" $ldl \
        "$repo/tests/benchmarks/bench_columnar.c" "$unity" \
        -o "$(wpath "$work/benchcol$exe")"
} >>"$log" 2>&1 || fail "building bench_columnar"

# lz4 has no runtime library on this device, but the tree already vendors
# LZ4 1.10.0 -- build that same source into the shared library the Linux job
# loads with dlopen, so both platforms measure the same code.
if [ "$native" = 1 ]; then
    if [ ! -f "$work/liblz4.dll" ]; then
        "$CC" -shared -O2 -o "$(wpath "$work/liblz4.dll")" \
            "$repo/src/vendor/lz4.c" >>"$log" 2>&1 || fail "building liblz4"
    fi
    # zlib and brotli live in MSYS2's ucrt64; the compiler's own runtime
    # ships zstd.
    PATH="$work:/ucrt64/bin:/mingw64/bin:$PATH"
else
    PATH="$work:$PATH"
fi
export PATH

# ---- corpora -------------------------------------------------------------
mkdir -p "$work/corpus"
"$(wpath "$work/corpus_write$exe")" "$(wpath "$work/corpus")" "$SIZE" \
    >>"$log" 2>&1 || fail "generating the columnar corpus"

manifest="$work/manifest.txt"
: >"$manifest"
nfile=0

silesia="${SILESIA_DIR:-}"
# A requested corpus that is not there is a failed run, not a smaller report:
# publishing a "Silesia and prose" table with no Silesia rows would be a lie.
if [ -n "$silesia" ] && [ ! -d "$silesia" ]; then
    fail "SILESIA_DIR=$silesia is not a directory"
fi
if [ "$SKIP_SILESIA" = 0 ] && [ -z "$silesia" ] && [ -d "$work/silesia" ] &&
    [ -n "$(ls -A "$work/silesia" 2>/dev/null | grep -v 'silesia\.zip')" ]; then
    silesia="$work/silesia"
fi
if [ "$SKIP_SILESIA" = 0 ] && [ -z "$silesia" ]; then
    mkdir -p "$work/silesia"
    zip="$work/silesia/silesia.zip"
    if [ ! -f "$zip" ]; then
        echo "frontier: fetching Silesia (100 MiB) ..."
        curl -sS -o "$zip" https://mattmahoney.net/dc/silesia.zip ||
            fail "downloading silesia.zip"
    fi
    if command -v unzip >/dev/null 2>&1; then
        unzip -qo "$zip" -d "$work/silesia" >>"$log" 2>&1 || fail "unzipping"
    else
        python - "$(wpath "$zip")" "$(wpath "$work/silesia")" <<'PY' >>"$log" 2>&1
import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])
PY
        [ $? -eq 0 ] || fail "unzipping (python zipfile)"
    fi
    silesia="$work/silesia"
fi
if [ "$SKIP_SILESIA" = 0 ]; then
    for f in "$silesia"/*; do
        [ -f "$f" ] || continue
        case "$f" in *.zip) continue ;; esac
        printf 'silesia %s %s\n' "$(basename "$f")" "$(wpath "$f")" >>"$manifest"
        nfile=$((nfile + 1))
    done
    [ "$nfile" -gt 0 ] || fail "no corpus files in $silesia"
    echo "frontier: Silesia at $silesia ($nfile files)"
fi

# Real prose from the tree itself: the README and the design log are the
# longest natural-language documents available offline, and they are the
# codebase's own claims, so nobody can say the text was picked to flatter
# anyone.
for f in "$repo/README.md" "$repo/docs/HISTORY.md" "$repo/docs/page-dictionary.md"; do
    [ -f "$f" ] || continue
    printf 'text %s %s\n' "$(basename "$f")" "$(wpath "$f")" >>"$manifest"
    nfile=$((nfile + 1))
done

# ---- run -----------------------------------------------------------------
{
    echo "# zpse frontier"
    echo
    echo "Generated by \`bash tests/benchmarks/frontier.sh\` on $(date -u '+%Y-%m-%dT%H:%M:%SZ')."
    echo
    echo "Every number below was measured in this run; nothing is copied from"
    echo "README, HISTORY or an earlier table."
    echo
    echo '## The 25-case columnar matrix, 64 KiB blocks both sides'
    echo
    echo 'Identical bytes per codec, every decode memcmp-verified, best-of-'"$REPS"'.'
    echo 'This is the strong ground: the framing is the same for everyone.'
    echo
    echo '```'
} >"$out"
"$(wpath "$work/benchcol$exe")" "$ITERS" "$REPS" all all >>"$out" 2>&1 ||
    fail "benchcol block mode"
{
    echo '```'
    echo
    echo '## Files: Silesia and real prose, one whole-file call per codec'
    echo
    echo 'File mode, '"$BLK_KB"' KiB zpse blocks. zstd, lz4, zlib and brotli see'
    echo 'the whole file; a zpse frame is a run of independent blocks. A'
    echo 'positive gap is a case zpse lost.'
    echo
    echo '```'
} >>"$out"
file_rc=0
if [ "$nfile" -gt 0 ]; then
    "$(wpath "$work/benchcol$exe")" list "$(wpath "$manifest")" "$REPS" 0 \
        "$BLK_KB" >>"$out" 2>&1 || file_rc=1
else
    echo 'no files: corpus generation only' >>"$out"
fi
echo '```' >>"$out"

# The FAILED rows live in the report, so print it before deciding the exit
# status: a run that failed a codec still has to show what it measured.
cat "$out"
echo
echo "frontier: report written to $out"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    cat "$out" >>"$GITHUB_STEP_SUMMARY"
fi
if [ "$file_rc" -ne 0 ]; then
    echo "frontier: a codec row failed (see the FAILED rows above)" >&2
    exit 1
fi
