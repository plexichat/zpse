#!/usr/bin/env bash
# The one command. From anywhere in the tree:
#
#     bash tests/runners/run.sh
#
# It proves the tree against itself in a single pass and exits with the truth:
# 0 only when every stage passed, 1 when anything failed.
#
# Stages
#   0. suite list    tests/suites.txt is the one home of the suite list; it
#                    must name every tests/suites/test_*.c and nothing else.
#   1. strict build  gcc -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror
#                    -Iinclude src/zpse_unity.c, twice: default and -DZPSE_MT.
#                    The run stops here if the default one fails -- nothing
#                    below can be trusted without it -- and it doubles as the
#                    object every plain suite links against.
#   2. every suite   every plain suite named in tests/suites.txt, linked
#                    against that object, each must exit 0.
#   3. parity digest test_parity and test_fuzz in three builds each -- default,
#                    -DZPSE_FORCE_SCALAR and -DZPSE_FORCE_TRIAL_SWAP -- with
#                    identical DIGEST / FUZZ lines and identical body text, and
#                    the parity digest equal to tests/parity.digest.
#   4. twin builds   test_parallel with -DZPSE_MT and test_pageforms with
#                    -DZPSE_AVX2_ABI_OK=0: each must exit 0 and print exactly
#                    what its default build printed.
#   5. CLI smoke     the public tool round-trips deterministic ASCII prose
#                    through c, dir and d.
#
# Paths
#   Everything the compiler is given is repo-relative, because this runs on
#   three layouts: Linux, MSYS2 in CI, and native Windows gcc under an MSYS
#   bash where `pwd` is /c/Users/... and gcc cannot open it (`cc1.exe: fatal
#   error: /c/...: No such file or directory`). Only the scratch directory is
#   absolute, and it is handed over in the one spelling every toolchain
#   accepts: the Windows form (C:/Users/...), from cygpath where it exists.
#
# Environment
#   CC=...         compiler to build with (default gcc)
#   ZPSE_FRESH=1   rebuild the unity objects instead of reusing the cache
#
# Scratch
#   Unity objects are cached in $TMPDIR/zpse-tests-cache.<key>: one of them costs
#   ~40 s at -O2, and the modes below would otherwise cost five of those per
#   run. Each is rebuilt when anything under src/ or include/ is newer than it;
#   the cache trusts mtimes, so ZPSE_FRESH=1 is the way to force the issue. A
#   run's logs and binaries live in $TMPDIR/zpse-tests.PID, which is removed on
#   success and kept on failure, so two runs at once cannot collide.
set -u
# A failing program inside a pipeline must fail the pipeline: a filtered
# build or test log must never be able to pass by being filtered.
set -o pipefail

# Two levels up: this script lives in tests/runners/, so the repository root is
# its grandparent. After this, every input path is repo-relative.
cd "$(dirname "$0")/../.." || {
    echo "FAIL: cannot cd to the repository root"
    exit 1
}

CC="${CC:-gcc}"
if ! command -v "$CC" >/dev/null 2>&1; then
    echo "FAIL: compiler '$CC' is not on PATH (set CC=...)"
    exit 1
fi

suites_txt="tests/suites.txt"
unity="src/zpse_unity.c"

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
work="$base/zpse-tests.$$"
# The cache is keyed by the checkout's absolute path and the compiler's version
# line, so two worktrees of the same remote -- a branch under test and the one
# it forked from -- cannot hand each other an object built from other sources,
# and switching CC= cannot reuse the other compiler's object.
cache_key="$(printf '%s
%s
' "$(pwd)" "$("$CC" --version 2>/dev/null | head -n 1)" |
    cksum | cut -d' ' -f1)"
cache="$base/zpse-tests-cache.$cache_key"
mkdir -p "$work" "$cache" || {
    echo "FAIL: cannot create $work and $cache"
    exit 1
}

std="-std=c11 -O2"
warn="-Wall -Wextra"
strict="$warn -Wpedantic -Werror"
inc="-Iinclude"
inc_corpus="-Iinclude -Itests/corpus"

# POSIX needs -pthread for the threaded encoder; Win32 uses CreateThread, so the
# flag would only be an unused library there.
mt_flags="-DZPSE_MT"
case "$(uname -s 2>/dev/null)" in
MINGW* | MSYS* | CYGWIN*) ;;
*) mt_flags="$mt_flags -pthread" ;;
esac

# The pinned digest of tests/suites/test_parity.c's corpus lives in
# tests/parity.digest, next to the suite list, so that an intended format
# change updates one file in the same commit and an accidental one fails here.
digest_file="tests/parity.digest"
if [ ! -f "$digest_file" ]; then
    echo "FAIL: $digest_file is missing; it holds the pinned parity digest"
    exit 1
fi
DIGEST_PINNED="$(grep -v '^[[:space:]]*#' "$digest_file" | tr -d '[:space:]')"
if [ -z "$DIGEST_PINNED" ]; then
    echo "FAIL: $digest_file holds no digest"
    exit 1
fi

# Suites that need more than one build (see tests/suites.txt). These are the
# only name lists left in this file, and they say how a suite runs, not whether
# it exists.
digest_suites="test_parity test_fuzz"

fail=0
strict_ok=1
mt_ok=1
digest_ok=1
twins_ok=1
cli_ok=1
suites_total=0
suites_pass=0
suites_fail=0
failed_suites=""

verdict() { if [ "$1" -eq 1 ]; then echo PASS; else echo FAIL; fi; }

# gh_summary <line>: append to the GitHub Actions step summary when this runs
# inside one, so a red job says why in the job page instead of making the next
# person open a log. A no-op everywhere else.
gh_summary() {
    [ -n "${GITHUB_STEP_SUMMARY:-}" ] || return 0
    echo "$1" >>"$GITHUB_STEP_SUMMARY"
}

# is_stale <object>: true when the object is missing, or when any unit or
# header is newer than it, so the cache never serves a stale object.
is_stale() {
    [ -f "$1" ] || return 0
    [ -n "$(find src include \( -name '*.c' -o -name '*.h' -o -name '*.inc' \) \
        -newer "$1" -print | head -n 1)" ]
}

# ensure_object <work-object> <label> <flags...>: put the compiled
# amalgamation at <work-object>, from the shared cache when it is fresh and
# from a build otherwise, then refresh the cache.
#
# The link always reads the work copy, never the cache, so two runs at once
# cannot hand each other an object that is being replaced; a cache write goes
# to a name unique to this run and is renamed into place, so a reader never
# sees half an object.
ensure_object() {
    local obj="$1" label="$2" base
    shift 2
    base="$(basename "$obj")"
    if [ "${ZPSE_FRESH:-0}" != 1 ] && [ -s "$cache/$base" ] &&
        ! is_stale "$cache/$base"; then
        if cp "$cache/$base" "$obj" 2>/dev/null && [ -s "$obj" ]; then
            echo "--- $label: cached"
            return 0
        fi
    fi
    echo "--- $label: building"
    # shellcheck disable=SC2086
    if ! "$CC" "$@" -c "$unity" -o "$(wpath "$obj")"; then
        echo "FAIL: $label"
        return 1
    fi
    if cp "$obj" "$cache/$base.$$" 2>/dev/null; then
        mv -f "$cache/$base.$$" "$cache/$base" 2>/dev/null ||
            rm -f "$cache/$base.$$"
    fi
    return 0
}

# link_suite <suite> <object> <binary> <flags...>
link_suite() {
    local name="$1" obj="$2" bin="$3"
    shift 3
    # shellcheck disable=SC2086
    "$CC" $std $warn $inc_corpus "$@" "tests/suites/$name.c" "$(wpath "$obj")" \
        -o "$(wpath "$bin")"
}

# ---- 0. the suite list -----------------------------------------------------
echo "=== 0. suite list ($suites_txt) ==="
if [ ! -f "$suites_txt" ]; then
    echo "FAIL: $suites_txt is missing; it is the one home of the suite list"
    exit 1
fi
listed="$(sed -e 's/#.*//' -e 's/[[:space:]]//g' "$suites_txt" | tr '\n' ' ')"
drift=0
n_listed=0
for name in $listed; do
    n_listed=$((n_listed + 1))
    if [ ! -f "tests/suites/$name.c" ]; then
        echo "FAIL: $suites_txt names $name, but tests/suites/$name.c is not there"
        drift=1
    fi
done
for path in tests/suites/test_*.c; do
    name="$(basename "$path" .c)"
    case " $listed " in
    *" $name "*) ;;
    *)
        echo "FAIL: $path is not named in $suites_txt"
        drift=1
        ;;
    esac
done
if [ "$drift" -ne 0 ]; then
    gh_summary "## zpse sweep: FAIL"
    gh_summary ""
    gh_summary "tests/suites.txt and tests/suites/ disagree; see the job log."
    echo "FAILURES PRESENT"
    exit 1
fi
echo "--- $n_listed suites, list and tree agree"

# ---- 1. strict build -------------------------------------------------------
echo "=== 1. strict build ($CC) ==="
obj_def="$work/unity.def.o"
obj_mt="$work/unity.mt.o"
obj_scalar="$work/unity.scalar.o"
obj_swap="$work/unity.swap.o"
obj_noavx="$work/unity.noavx.o"
if ! ensure_object "$obj_def" "strict build (default)" $std $strict $inc; then
    strict_ok=0
    gh_summary "## zpse sweep: FAIL"
    gh_summary ""
    gh_summary "The amalgamation does not build strictly; nothing below can be trusted."
    echo "FAILURES PRESENT"
    echo "the amalgamation does not build strictly; nothing below can be trusted"
    exit 1
fi
if ! ensure_object "$obj_mt" "strict build (-DZPSE_MT)" $std $strict $inc $mt_flags; then
    mt_ok=0
    fail=1
fi

# ---- 2. every plain suite --------------------------------------------------
echo "=== 2. suites ($suites_txt) ==="
while read -r name _ || [ -n "${name:-}" ]; do
    name="${name%$'\r'}"
    case "$name" in
    '' | '#'*) continue ;;
    esac
    case " $digest_suites " in
    *" $name "*) continue ;;
    esac
    suites_total=$((suites_total + 1))
    t0=$SECONDS
    if ! link_suite "$name" "$obj_def" "$work/$name$exe"; then
        echo "FAIL $name (build)"
        suites_fail=$((suites_fail + 1))
        fail=1
        continue
    fi
    if "$work/$name$exe" >"$work/$name.log" 2>&1; then
        echo "ok   $name $((SECONDS - t0))s"
        suites_pass=$((suites_pass + 1))
    else
        rc=$?
        echo "FAIL $name (exit $rc, $((SECONDS - t0))s)"
        tail -n 40 "$work/$name.log" 2>/dev/null | sed 's/^/     /'
        suites_fail=$((suites_fail + 1))
        failed_suites="$failed_suites $name"
        fail=1
    fi
done <"$suites_txt"

# ---- 3. parity digest ------------------------------------------------------
echo "=== 3. parity digest (3 builds each) ==="
scalar_ok=1
swap_ok=1
if ! ensure_object "$obj_scalar" "scalar build" $std $warn $inc -DZPSE_FORCE_SCALAR; then
    scalar_ok=0
    digest_ok=0
    fail=1
fi
if ! ensure_object "$obj_swap" "swap build" $std $warn $inc -DZPSE_FORCE_TRIAL_SWAP; then
    swap_ok=0
    digest_ok=0
    fail=1
fi
for suite in $digest_suites; do
    for mode in def scalar swap; do
        flags=""
        case "$mode" in
        def) [ "$strict_ok" -eq 1 ] || continue; obj="$obj_def" ;;
        scalar) [ "$scalar_ok" -eq 1 ] || continue
                obj="$obj_scalar"; flags="-DZPSE_FORCE_SCALAR" ;;
        swap) [ "$swap_ok" -eq 1 ] || continue
              obj="$obj_swap"; flags="-DZPSE_FORCE_TRIAL_SWAP" ;;
        esac
        if ! link_suite "$suite" "$obj" "$work/$suite.$mode$exe" ${flags:-}; then
            echo "FAIL $suite ($mode, build)"
            digest_ok=0
            fail=1
            continue
        fi
        "$work/$suite.$mode$exe" >"$work/$suite.$mode.log" 2>&1
        rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "FAIL $suite ($mode, exit $rc)"
            tail -n 40 "$work/$suite.$mode.log" 2>/dev/null | sed 's/^/     /'
            digest_ok=0
            fail=1
        fi
    done

    # `parity` compares whole compressed corpora; `fuzz` does the same over a
    # randomized corpus. Each prints one summary line (DIGEST / FUZZ cases=)
    # that must match across the three builds, and the rest of its output must
    # match too, so a divergence names the case that caused it.
    key='^DIGEST'
    [ "$suite" = test_fuzz ] && key='^FUZZ cases='
    # Compare with bash builtins: a minimal MSYS2 install ships no diffutils,
    # and a missing `cmp` used to be reported as a digest mismatch.
    if ! grep "$key" "$work/$suite.def.log" >"$work/$suite.def.dig" 2>/dev/null ||
        ! grep -v "$key" "$work/$suite.def.log" >"$work/$suite.def.body" 2>/dev/null; then
        echo "FAIL $suite: no '$key' line in the default build's output"
        digest_ok=0
        fail=1
        continue
    fi
    for mode in scalar swap; do
        grep "$key" "$work/$suite.$mode.log" >"$work/$suite.$mode.dig" 2>/dev/null || :
        grep -v "$key" "$work/$suite.$mode.log" >"$work/$suite.$mode.body" 2>/dev/null || :
        if [ "$(<"$work/$suite.def.dig")" != "$(<"$work/$suite.$mode.dig")" ]; then
            echo "FAIL $suite: $(<"$work/$suite.def.dig") vs $mode $(<"$work/$suite.$mode.dig")"
            digest_ok=0
            fail=1
        elif [ "$(<"$work/$suite.def.body")" != "$(<"$work/$suite.$mode.body")" ]; then
            echo "FAIL $suite: per-case output differs in $mode"
            digest_ok=0
            fail=1
        else
            echo "ok   $suite ($mode): $(<"$work/$suite.def.dig")"
        fi
    done
done

got_digest="$(sed -n 's/^DIGEST //p' "$work/test_parity.def.log" 2>/dev/null | tail -n 1)"
if [ "$got_digest" != "$DIGEST_PINNED" ]; then
    echo "FAIL test_parity: the pinned digest is $DIGEST_PINNED, this tree prints:"
    for mode in def scalar swap; do
        d="$(sed -n 's/^DIGEST //p' "$work/test_parity.$mode.log" 2>/dev/null | tail -n 1)"
        mark=""
        [ "$d" = "$DIGEST_PINNED" ] || mark="   <- moved"
        echo "     $mode ${d:-none}$mark"
    done
    echo "     A format change is one line in tests/parity.digest, in the commit"
    echo "     that causes it. One mode marked and the others not is drift"
    echo "     between the builds, not a format change."
    digest_ok=0
    failed_suites="$failed_suites test_parity"
    fail=1
else
    echo "ok   test_parity: digest $got_digest is the pinned value"
fi

# ---- 4. twin builds --------------------------------------------------------
echo "=== 4. twin builds ==="
# twin <suite> <label> <object> <flags...>: build against <object> with <flags>,
# run it, and require its output to match the default build's.
twin() {
    local name="$1" label="$2" obj="$3"
    shift 3
    local bin="$work/$name.$label$exe"
    if [ ! -f "$work/$name.log" ]; then
        echo "FAIL $name ($label): its default run did not happen"
        return 1
    fi
    if ! link_suite "$name" "$obj" "$bin" "$@"; then
        echo "FAIL $name ($label, build)"
        return 1
    fi
    if ! "$bin" >"$work/$name.$label.log" 2>&1; then
        echo "FAIL $name ($label, exit $?)"
        tail -n 40 "$work/$name.$label.log" 2>/dev/null | sed 's/^/     /'
        return 1
    fi
    if [ "$(<"$work/$name.log")" != "$(<"$work/$name.$label.log")" ]; then
        echo "FAIL $name ($label): output differs from the default build"
        return 1
    fi
    echo "ok   $name ($label): identical output"
    return 0
}

if [ "$mt_ok" -eq 1 ] && twin test_parallel "mt" "$obj_mt" $mt_flags; then
    :
else
    twins_ok=0
    fail=1
fi
if ensure_object "$obj_noavx" "noavx build" $std $warn $inc -DZPSE_AVX2_ABI_OK=0 &&
    twin test_pageforms "noavx" "$obj_noavx" -DZPSE_AVX2_ABI_OK=0; then
    :
else
    twins_ok=0
    fail=1
fi

# ---- 5. CLI smoke ----------------------------------------------------------
echo "=== 5. CLI smoke (ASCII prose, -l 6 -b 65536) ==="
# The CLI is not a suite, so it is built directly rather than through
# link_suite: its source is tests/tools/zpse_cli.c.
if ! "$CC" $std $warn $inc "tests/tools/zpse_cli.c" "$(wpath "$obj_def")" \
    -o "$(wpath "$work/zpse_cli$exe")"; then
    echo "FAIL zpse_cli (build)"
    cli_ok=0
    fail=1
else
    ascii_in="$work/cli_ascii.in"
    ascii_frame="$work/cli_ascii.zpse"
    ascii_out="$work/cli_ascii.out"
    # Deterministic English-like prose: fixed sentences with a varying counter
    # on each line so there are no long exact repeats, comfortably past the
    # 4096-byte TEXT gate and inside one 64 KiB block.
    : >"$ascii_in"
    k=0
    while [ "$k" -lt 256 ]; do
        printf '%s %u %s\n' \
            "the quick brown fox jumps over the lazy dog and then runs through the green field near the old village" \
            "$k" \
            "english prose with common words and ordinary punctuation is what the static table expects to see here" \
            >>"$ascii_in"
        k=$((k + 1))
    done
    # The CLI is a native Windows program under MSYS: it cannot open a /tmp/...
    # path any more than the compiler can, so its arguments go in through
    # wpath while the redirections stay in this shell's own notation.
    if ! "$work/zpse_cli$exe" c -l 6 -b 65536 -x "$(wpath "$ascii_in")" \
        "$(wpath "$ascii_frame")"; then
        echo "FAIL zpse_cli: compress (c -l 6 -b 65536 -x)"
        cli_ok=0
        fail=1
    elif ! "$work/zpse_cli$exe" dir "$(wpath "$ascii_frame")" >"$work/cli_ascii.dir"; then
        echo "FAIL zpse_cli: dir on the frame"
        cli_ok=0
        fail=1
    elif ! "$work/zpse_cli$exe" d "$(wpath "$ascii_frame")" "$(wpath "$ascii_out")"; then
        echo "FAIL zpse_cli: decompress (d)"
        cli_ok=0
        fail=1
    elif [ "$(<"$ascii_in")" != "$(<"$ascii_out")" ]; then
        echo "FAIL zpse_cli: round-trip mismatch (ASCII prose)"
        cli_ok=0
        fail=1
    else
        echo "ok   zpse_cli: prose round-trips through c, dir and d"
    fi
fi

# ---- summary ---------------------------------------------------------------
echo "=== summary ==="
printf '%-26s %s\n' "compiler" "$CC ($("$CC" --version 2>/dev/null | head -n 1))"
printf '%-26s %s\n' "strict build (default)" "$(verdict "$strict_ok")"
printf '%-26s %s\n' "strict build (-DZPSE_MT)" "$(verdict "$mt_ok")"
printf '%-26s %s\n' "suites" "$suites_pass/$suites_total passed, $suites_fail failed"
printf '%-26s %s\n' "parity digest" "$(verdict "$digest_ok") ${got_digest:-none} (pinned $DIGEST_PINNED)"
printf '%-26s %s\n' "twin builds" "$(verdict "$twins_ok")"
printf '%-26s %s\n' "CLI smoke" "$(verdict "$cli_ok")"
if [ "$fail" -eq 0 ]; then
    rm -rf "$work"
    echo "ALL SUITES PASS"
else
    printf '%-26s %s\n' "work dir" "$work"
    echo "FAILURES PRESENT"
fi
# The same verdict in the job page, with the failing suites' own output, so a
# red CI run is readable without opening the log.
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    if [ "$fail" -eq 0 ]; then
        gh_summary "## zpse sweep: PASS"
    else
        gh_summary "## zpse sweep: FAIL"
    fi
    gh_summary ""
    gh_summary "| stage | result |"
    gh_summary "| --- | --- |"
    gh_summary "| strict build (default) | $(verdict "$strict_ok") |"
    gh_summary "| strict build (-DZPSE_MT) | $(verdict "$mt_ok") |"
    gh_summary "| suites | $suites_pass/$suites_total passed, $suites_fail failed |"
    gh_summary "| parity digest | $(verdict "$digest_ok") ${got_digest:-none} (pinned $DIGEST_PINNED) |"
    gh_summary "| twin builds | $(verdict "$twins_ok") |"
    gh_summary "| CLI smoke | $(verdict "$cli_ok") |"
    for name in $failed_suites; do
        gh_summary ""
        gh_summary "### $name"
        gh_summary '```'
        tail -n 40 "$work/$name.log" 2>/dev/null >>"$GITHUB_STEP_SUMMARY"
        gh_summary '```'
    done
fi
exit "$fail"
