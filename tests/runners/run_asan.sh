#!/usr/bin/env bash
# Opt-in sanitizer harness. It runs every suite in tests/suites.txt under the
# strongest sanitizer this toolchain can actually build *and run*, and says
# which one that was. It is NOT wired into the normal test runners: invoke it
# explicitly when you want to hunt memory and undefined-behaviour bugs.
#
#     bash tests/runners/run_asan.sh            run the suites
#     bash tests/runners/run_asan.sh --check    say what this machine can do
#
# --check probes the tiers, prints the one that would run, and exits without
# building the amalgamation or running a suite. It costs a handful of tiny
# compiles (one per candidate and tier), never the amalgamation build.
#
# Tiers, tried in this order, each decided by probing -- never assumed
#   1. address+undefined  -fsanitize=address,undefined. Tried with $CC, then
#                         $ASAN_CC when set, then clang when it is on PATH.
#   2. ubsan-runtime      -fsanitize=undefined -fno-sanitize-recover=all, the
#                         same three candidates. Slower than a trap but it
#                         prints file:line for every diagnostic, which is what
#                         makes a finding actionable.
#   3. ubsan-trap         -fsanitize=undefined -fsanitize-undefined-trap-on-error,
#                         same candidates. Needs no runtime library at all: a
#                         diagnostic becomes an illegal instruction (exit 132
#                         under bash, 0xC000001D to Windows).
#   4. nothing            no tier survives its probe -> print every measured
#                         reason and exit 2.
# A tier survives only when one tiny program, built with that tier's flags,
# returns 0 when asked for a benign run, aborts when asked for a signed-shift
# overflow, and -- for tier 1 -- aborts on a heap out-of-bounds read. Built
# without a working sanitizer the same program exits 0 in all three modes, so
# a toolchain that accepts the flags but links an inert sanitizer cannot pass.
#
# Tiers are tried per candidate, not per compiler: tier 2 with clang wins over
# tier 3 with gcc, because it is the same guarantee with a better report.
#
# Exit codes
#   0  the chosen tier ran and every suite passed
#   1  a suite (or its link) failed, or tests/suites.txt disagrees with the tree
#   2  no sanitizer tier works here, or the amalgamation does not build under
#      the one that does; the output says which probe failed and why
#
# Suites
#   tests/suites.txt is the one home of the suite list; this script keeps no
#   copy of its own. Blank lines and '#' comments are ignored, and a list
#   checked out with CRLF is read correctly. A name in the list with no
#   tests/suites/<name>.c is a failure, not a silent skip.
#
# Paths
#   Same rule as run.sh: every input the compiler is given is repo-relative,
#   because native Windows gcc/clang cannot open /c/... or /tmp/... spellings.
#   Only the scratch directory is absolute, handed over in the Windows form
#   (C:/Users/...) that cygpath -m produces.
#
# Environment
#   CC=...          primary compiler (default gcc)
#   ASAN_CC=...     second compiler to probe when $CC has no sanitizer runtime
#   ZPSE_FRESH=1    rebuild the amalgamation object instead of reusing the cache
#   UBSAN_OPTIONS   respected when set; defaults to halt_on_error=1
#
# Scratch
#   The amalgamation is compiled once per run (at -O1, ~30 s here) and every
#   suite is linked against that object, instead of recompiling it per suite.
#   Objects are cached in $TMPDIR/zpse-asan-cache.<key>, keyed by checkout,
#   tier and compiler version, and rebuilt when anything under src/ or include/
#   is newer. Per-run binaries and logs live in $TMPDIR/zpse-tests-asan.PID,
#   removed on success and kept on failure so a failing log survives.
set -u
# A failing program inside a pipeline must fail the pipeline: a filtered build
# or test log must never be able to pass by being filtered.
set -o pipefail

# Two levels up: this script lives in tests/runners/, so the repository root is
# its grandparent. After this, every input path is repo-relative.
cd "$(dirname "$0")/../.." || {
    echo "FAIL: cannot cd to the repository root"
    exit 2
}

CC="${CC:-gcc}"
ASAN_CC="${ASAN_CC:-}"
suites_txt="tests/suites.txt"
unity="src/zpse_unity.c"
inc="-Iinclude -Itests/corpus"

# A bare name is what a POSIX toolchain produces; Git Bash / Cygwin / MSYS want
# the .exe suffix, and their compilers are native Windows programs that want a
# Windows absolute path. Either way the same file runs.
exe=""
win=0
case "$(uname -s 2>/dev/null)" in
MINGW* | MSYS* | CYGWIN*) exe=".exe"; win=1 ;;
esac

# wpath <absolute-unix-path>: the spelling to hand a compiler.
wpath() {
    if [ "$win" -eq 1 ]; then
        if command -v cygpath >/dev/null 2>&1; then
            cygpath -m "$1"
        else
            printf '%s\n' "$1" | sed -E 's|^/([A-Za-z])/|\1:/|'
        fi
    else
        printf '%s\n' "$1"
    fi
}

base="${TMPDIR:-/tmp}"
base="${base%/}"
work="$base/zpse-tests-asan.$$"
mkdir -p "$work" || {
    echo "FAIL: cannot create $work"
    exit 2
}

# The flags that define each tier. -fno-sanitize-recover turns a diagnostic into
# an abort; without it UBSan prints and carries on, which would report a false
# pass. -O1 keeps stack traces usable; -g keeps file:line.
flags_asan="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g"
flags_ubrt="-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g"
flags_ubtr="-fsanitize=undefined -fsanitize-undefined-trap-on-error -fno-omit-frame-pointer -g"

# Respect a caller-supplied UBSAN_OPTIONS; otherwise halt on the first
# diagnostic so it cannot be silently reported as a pass.
: "${UBSAN_OPTIONS:=halt_on_error=1}"
export UBSAN_OPTIONS

# ---- the probe -------------------------------------------------------------
# One program, three modes. The compiler cannot see which mode will be asked
# for, so both defects survive optimisation. Without a working sanitizer all
# three modes exit 0 -- measured, not assumed -- so a nonzero exit from `ub` or
# `oob` is proof the sanitizer fired rather than the program's own logic.
probe_dir="$work/probe"
mkdir -p "$probe_dir"
probe_src="$probe_dir/probe.c"
cat >"$probe_src" <<'EOF'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Signed shift overflow: UBSan's business, invisible to ASan. */
static int ub(void) {
    volatile int one = 1;
    int shifted = one << 31;
    printf("%d\n", shifted);
    return 0;
}

/* One int past a four-int allocation: ASan's business, silent to UBSan. */
static int oob(void) {
    volatile int n = 4;
    int *p = malloc(sizeof(int) * 4);
    int s = 0;
    if (!p) return 0;
    s += p[n];
    printf("%d\n", s);
    free(p);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "ub") == 0) return ub();
    if (argc > 1 && strcmp(argv[1], "oob") == 0) return oob();
    return 0;
}
EOF

tier_reason=""
probe_bin=""

# build_error: the one line of the build log that says why, with the linker's
# own directory prefix removed so the reason is the message rather than a path.
build_error() {
    local line
    line="$(grep -m 1 -E 'cannot find -l|error:|undefined reference|unable to open' \
        "$work/probe.build.log" 2>/dev/null)"
    [ -n "$line" ] || line="$(head -n 1 "$work/probe.build.log" 2>/dev/null)"
    printf '%s' "$line" |
        sed -E 's|^[A-Za-z]:[/\\][^:]*[/\\]||; s|^/[^:]*/||' | cut -c1-200
}

# probe_build <cc> <flags> <tier-name>: build the probe once for a tier.
probe_build() {
    local cc="$1" flags="$2" name="$3"
    probe_bin="$probe_dir/probe.$name$exe"
    rm -f "$probe_bin"
    # shellcheck disable=SC2086
    if ! "$cc" -std=c11 -O1 $flags "$(wpath "$probe_src")" \
        -o "$(wpath "$probe_bin")" >"$work/probe.build.log" 2>&1; then
        tier_reason="build failed: $(build_error)"
        return 1
    fi
    if [ ! -f "$probe_bin" ]; then
        tier_reason="the compiler produced no binary"
        return 1
    fi
    return 0
}

# probe_mode <mode> <zero|nonzero>: run the built probe in one mode.
probe_mode() {
    local mode="$1" want="$2" rc label
    label="${mode:-benign}"
    "$probe_bin" "$mode" >/dev/null 2>&1
    rc=$?
    if [ "$want" = zero ]; then
        [ "$rc" -eq 0 ] || {
            tier_reason="benign probe exited $rc"
            [ "$rc" -eq 127 ] && [ "$win" -eq 1 ] &&
                tier_reason="$tier_reason (127: a runtime DLL is missing from PATH)"
            return 1
        }
    else
        [ "$rc" -ne 0 ] || {
            tier_reason="$label probe exited 0: the sanitizer did not fire"
            return 1
        }
    fi
    return 0
}

# try_tier <cc> <tier-name> <flags...>
try_tier() {
    local cc="$1" name="$2"
    shift 2
    # shellcheck disable=SC2086
    probe_build "$cc" "$*" "$name" || return 1
    probe_mode "" zero || return 1
    probe_mode ub nonzero || return 1
    if [ "$name" = asan ]; then
        probe_mode oob nonzero || return 1
    fi
    return 0
}

# ---- choose the tier -------------------------------------------------------
# Candidates in the order the tiers name them: $CC, then $ASAN_CC when set,
# then clang when it is on PATH. Deduplicated by resolved path so a CC=clang
# does not probe the same binary twice.
# An array, not a string: a compiler path may contain spaces
# ("/c/Program Files/LLVM/bin/clang.exe"), and word-splitting it would probe
# fragments of a path instead of the compiler.
candidates=()
seen=" "
for cc in "$CC" "$ASAN_CC" clang; do
    [ -n "$cc" ] || continue
    if ! resolved="$(command -v "$cc" 2>/dev/null)"; then
        if [ "$cc" = "$CC" ]; then
            echo "--- $cc: not on PATH"
        fi
        continue
    fi
    case "$seen" in
    *" $resolved "*) continue ;;
    esac
    seen="$seen$resolved "
    candidates+=("$cc")
done

tier=""
SAN_CC=""
SAN_FLAGS=""
for spec in "asan|$flags_asan" "ubsan-runtime|$flags_ubrt" "ubsan-trap|$flags_ubtr"; do
    name="${spec%%|*}"
    flags="${spec#*|}"
    for cc in ${candidates[@]+"${candidates[@]}"}; do
        # shellcheck disable=SC2086
        if try_tier "$cc" "$name" $flags; then
            tier="$name"
            SAN_CC="$cc"
            SAN_FLAGS="$flags"
            break 2
        fi
        echo "--- $name with $cc: $tier_reason"
    done
done

echo "=== sanitizer tier ==="
if [ -z "$tier" ]; then
    echo "SANITIZERS UNAVAILABLE: no tier survived its probe on this machine."
    echo "Install a gcc or clang with sanitizer runtimes (libasan/libubsan, or"
    echo "clang's libclang_rt) and retry, or use the sanitizer-free run.sh."
    rm -rf "$work"
    exit 2
fi
echo "tier:     $tier"
echo "compiler: $SAN_CC ($("$SAN_CC" --version 2>/dev/null | head -n 1))"
echo "flags:    $SAN_FLAGS"

# --check: answer "what can this machine do" and stop before the build.
if [ "${1:-}" = "--check" ]; then
    rm -rf "$work"
    exit 0
fi

# ---- the suite list --------------------------------------------------------
if [ ! -f "$suites_txt" ]; then
    echo "FAIL: $suites_txt is missing; it is the one home of the suite list"
    rm -rf "$work"
    exit 1
fi
suites=""
n_suites=0
while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line%%#*}"
    line="$(printf '%s' "$line" | tr -d '[:space:]')"
    [ -n "$line" ] || continue
    if [ ! -f "tests/suites/$line.c" ]; then
        echo "FAIL: $suites_txt names $line, but tests/suites/$line.c is not there"
        rm -rf "$work"
        exit 1
    fi
    suites="$suites $line"
    n_suites=$((n_suites + 1))
done <"$suites_txt"
if [ "$n_suites" -eq 0 ]; then
    echo "FAIL: $suites_txt names no suites"
    rm -rf "$work"
    exit 1
fi
echo "suites:   $n_suites from $suites_txt"

# ---- build the amalgamation once ------------------------------------------
# The cache key holds the checkout, the tier and the compiler version, so two
# worktrees, two tiers, or two compilers can never hand each other an object.
cache="$base/zpse-asan-cache.$(printf '%s\n%s\n%s\n' \
    "$(pwd)" "$tier" "$("$SAN_CC" --version 2>/dev/null | head -n 1)" |
    cksum | cut -d' ' -f1)"
mkdir -p "$cache" || {
    echo "FAIL: cannot create $cache"
    rm -rf "$work"
    exit 2
}

# is_stale <object>: true when the object is missing, or when any unit or
# header is newer than it, so the cache never serves a stale object.
is_stale() {
    [ -f "$1" ] || return 0
    [ -n "$(find src include \( -name '*.c' -o -name '*.h' -o -name '*.inc' \) \
        -newer "$1" -print | head -n 1)" ]
}

obj="$work/unity.$tier.o"
base_obj="$(basename "$obj")"
if [ "${ZPSE_FRESH:-0}" != 1 ] && [ -s "$cache/$base_obj" ] &&
    ! is_stale "$cache/$base_obj"; then
    if cp "$cache/$base_obj" "$obj" 2>/dev/null && [ -s "$obj" ]; then
        echo "=== build ($tier, cached) ==="
    fi
fi
if [ ! -s "$obj" ]; then
    echo "=== build ($tier, $SAN_CC) ==="
    # shellcheck disable=SC2086
    if ! "$SAN_CC" -std=c11 -O1 $SAN_FLAGS -Iinclude -c "$unity" \
        -o "$(wpath "$obj")"; then
        echo "FAIL: the amalgamation does not build under the $tier tier"
        echo "work dir: $work"
        exit 2
    fi
    if cp "$obj" "$cache/$base_obj.$$" 2>/dev/null; then
        mv -f "$cache/$base_obj.$$" "$cache/$base_obj" 2>/dev/null ||
            rm -f "$cache/$base_obj.$$"
    fi
fi

# ---- every suite -----------------------------------------------------------
echo "=== suites ($suites_txt, $tier) ==="
pass=0
fail=0
total=0
start=$SECONDS
for name in $suites; do
    total=$((total + 1))
    bin="$work/$name$exe"
    log="$work/$name.log"
    t0=$SECONDS
    # tests/corpus is on the include path for suites that share the sized
    # corpus header, matching the main loop of run.sh.
    # shellcheck disable=SC2086
    if ! "$SAN_CC" -std=c11 -O1 $SAN_FLAGS -Wall -Wextra $inc \
        "tests/suites/$name.c" "$(wpath "$obj")" -o "$(wpath "$bin")" \
        >"$work/$name.build.log" 2>&1; then
        echo "FAIL $name (build)"
        tail -n 20 "$work/$name.build.log" 2>/dev/null | sed 's/^/     /'
        fail=$((fail + 1))
        continue
    fi
    "$bin" >"$log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "ok   $name $((SECONDS - t0))s"
        pass=$((pass + 1))
    else
        echo "FAIL $name (exit $rc, $((SECONDS - t0))s)"
        if [ "$tier" = ubsan-trap ] && [ "$rc" -eq 132 ]; then
            echo "     exit 132 is the trap: an undefined operation became an"
            echo "     illegal instruction. This tier carries no runtime, so the"
            echo "     report is the exit code; rebuild that suite with the"
            echo "     ubsan-runtime tier (or a debugger) for the file:line."
        fi
        tail -n 40 "$log" 2>/dev/null | sed 's/^/     /'
        fail=$((fail + 1))
    fi
done

# ---- summary ---------------------------------------------------------------
echo "=== summary ==="
printf '%-12s %s\n' "tier" "$tier"
printf '%-12s %s\n' "compiler" "$SAN_CC"
printf '%-12s %s\n' "suites" "$pass/$total passed, $fail failed"
printf '%-12s %s\n' "time" "$((SECONDS - start))s"
if [ "$fail" -eq 0 ]; then
    rm -rf "$work"
    echo "ALL SANITIZER SUITES PASS"
    exit 0
else
    printf '%-12s %s\n' "work dir" "$work"
    echo "SANITIZER FAILURES PRESENT"
    exit 1
fi
