# The PowerShell twin of tests/runners/run.sh, for a Windows box with no bash.
# run.sh is the canonical sweep -- it also does the strict -Wpedantic -Werror
# build, the -DZPSE_MT twin of test_parallel and the CLI round-trip smoke, and
# CI runs it on Linux and MSYS2. This script runs the same suites from the same
# one list (tests/suites.txt) and keeps the same parity gate, so a Windows user
# without bash is not left with a stale copy of the suite list.
#
# Expects gcc on PATH. Run from anywhere; builds each test against
# src/zpse_unity.c and executes it.
#
# Also builds tests/suites/test_parity.c and tests/suites/test_fuzz.c
# in three modes -- default (runtime SIMD dispatch), -DZPSE_FORCE_SCALAR and
# -DZPSE_FORCE_TRIAL_SWAP -- and requires every mode's digest and per-case
# output to match. The first two modes prove the SIMD paths are bit-exact
# replacements for the scalar reference; the third permutes the encoder's
# candidate-attempt order and proves order cannot change a compressed byte.
# The default parity digest must also equal the pinned value in
# tests/parity.digest.
#
# Two levels up: this script lives in tests/runners/.
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$inc = Join-Path $repo "include"
$unity = Join-Path $repo "src/zpse_unity.c"
$corpus = Join-Path $repo "tests/corpus"
# One directory per run: two runs at once must not share binaries or logs.
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "zpse-tests.$PID"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$fail = 0

# The one home of the suite list. Get-Content handles CRLF and LF alike.
$suitesTxt = Join-Path $repo "tests/suites.txt"
if (-not (Test-Path $suitesTxt)) {
    Write-Output "FAIL: tests/suites.txt is missing; it is the one home of the suite list"
    exit 1
}
$suites = @()
foreach ($line in Get-Content $suitesTxt) {
    $name = $line.Trim()
    if ($name -eq "" -or $name.StartsWith("#")) { continue }
    $suites += $name
}
# These two need three builds each and are run by the parity gate below.
$digestSuites = @("test_parity", "test_fuzz")

foreach ($t in $suites) {
    if ($digestSuites -contains $t) { continue }
    $src = Join-Path $repo "tests/suites/$t.c"
    $exe = Join-Path $tmp "$t.exe"
    Write-Output "=== build $t ==="
    gcc -std=c11 -O2 -Wall -Wextra -I $inc -I $corpus $src $unity -o $exe 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "BUILD FAILED: $t"; $fail = 1; continue }
    & $exe 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "SUITE FAILED: $t"; $fail = 1 }
}

Write-Output "=== scalar/SIMD/order parity ==="
# `parity` compares whole compressed corpora; `fuzz` does the same over a
# randomized corpus. Each prints one summary line (DIGEST / FUZZ cases=)
# that must match across the three builds, and the rest of their output must
# match too, so a divergence names the case that caused it.
$parityDigest = ""
foreach ($suite in @("parity", "fuzz")) {
    $src = Join-Path $repo "tests/suites/test_$suite.c"
    $built = $true
    foreach ($mode in @("def", "scalar", "swap")) {
        $exe = Join-Path $tmp "$suite.$mode.exe"
        Write-Output "=== build $suite ($mode) ==="
        switch ($mode) {
            "def" { gcc -std=c11 -O2 -Wall -Wextra -I $inc -I $corpus $src $unity -o $exe 2>&1 }
            "scalar" { gcc -std=c11 -O2 -Wall -Wextra -DZPSE_FORCE_SCALAR -I $inc -I $corpus $src $unity -o $exe 2>&1 }
            "swap" { gcc -std=c11 -O2 -Wall -Wextra -DZPSE_FORCE_TRIAL_SWAP -I $inc -I $corpus $src $unity -o $exe 2>&1 }
        }
        if ($LASTEXITCODE -ne 0) { Write-Output "BUILD FAILED: $suite ($mode)"; $fail = 1; $built = $false }
    }
    if (-not $built) { continue }

    $logs = @{}
    foreach ($mode in @("def", "scalar", "swap")) {
        $out = & (Join-Path $tmp "$suite.$mode.exe") 2>&1
        $rc = $LASTEXITCODE
        $logs[$mode] = $out
        if ($rc -ne 0) { Write-Output "SUITE FAILED: $suite ($mode)"; $fail = 1 }
    }

    $key = if ($suite -eq "fuzz") { '^FUZZ cases=' } else { '^DIGEST' }
    $digDef = ($logs["def"] | Select-String $key).Line
    if ($suite -eq "parity" -and $digDef) {
        $parityDigest = ($digDef -split '\s+')[1]
    }
    $bodyDef = $logs["def"] | Where-Object { $_ -notmatch $key }
    foreach ($mode in @("scalar", "swap")) {
        $dig = ($logs[$mode] | Select-String $key).Line
        $body = $logs[$mode] | Where-Object { $_ -notmatch $key }
        if ($dig -ne $digDef) {
            Write-Output "$suite FAILED: digest $digDef vs $mode $dig"
            $fail = 1
        } elseif (Compare-Object $bodyDef $body) {
            Write-Output "$suite FAILED: per-case output differs in $mode"
            $fail = 1
        } else {
            Write-Output "$suite ok ($mode): $digDef identical streams"
        }
    }
}

# The pinned digest lives in tests/parity.digest so that an intended format
# change updates one file in the same commit and an accidental one fails here.
$digestFile = Join-Path $repo "tests/parity.digest"
$pinned = ""
if (Test-Path $digestFile) {
    foreach ($line in Get-Content $digestFile) {
        $v = $line.Trim()
        if ($v -ne "" -and -not $v.StartsWith("#")) { $pinned = $v }
    }
}
if ($pinned -eq "") {
    Write-Output "FAIL: tests/parity.digest is missing or holds no digest"
    $fail = 1
} elseif ($parityDigest -ne $pinned) {
    Write-Output "FAIL: parity digest '$parityDigest' is not the pinned $pinned"
    $fail = 1
} else {
    Write-Output "parity digest ok: $parityDigest is the pinned value"
}

Write-Output "=== page kernels without AVX2 (ZPSE_AVX2_ABI_OK=0) ==="
# The page kernels have AVX2 and scalar/SSE2 twins (see hot.h and the page
# kernel sources). Build test_pageforms with the kernels compiled out and
# require every byte of its output to match the default build, so the SIMD
# path cannot drift from the scalar reference on the new page forms.
$pfSrc = Join-Path $repo "tests/suites/test_pageforms.c"
$pfBuilt = $true
$pfLogs = @{}
foreach ($mode in @("def", "noavx")) {
    $exe = Join-Path $tmp "pageforms.$mode.exe"
    Write-Output "=== build pageforms ($mode) ==="
    switch ($mode) {
        "def" { gcc -std=c11 -O2 -Wall -Wextra -I $inc -I $corpus $pfSrc $unity -o $exe 2>&1 }
        "noavx" { gcc -std=c11 -O2 -Wall -Wextra -DZPSE_AVX2_ABI_OK=0 -I $inc -I $corpus $pfSrc $unity -o $exe 2>&1 }
    }
    if ($LASTEXITCODE -ne 0) { Write-Output "BUILD FAILED: pageforms ($mode)"; $fail = 1; $pfBuilt = $false }
}
if ($pfBuilt) {
    foreach ($mode in @("def", "noavx")) {
        $out = & (Join-Path $tmp "pageforms.$mode.exe") 2>&1
        $rc = $LASTEXITCODE
        $pfLogs[$mode] = $out
        if ($rc -ne 0) { Write-Output "SUITE FAILED: pageforms ($mode)"; $fail = 1 }
    }
    if (Compare-Object $pfLogs["def"] $pfLogs["noavx"]) {
        Write-Output "pageforms FAILED: output differs with ZPSE_AVX2_ABI_OK=0"
        $fail = 1
    } else {
        Write-Output "pageforms ok (noavx): $($pfLogs['def']) identical streams"
    }
}

# The threaded half of the parallel encoder: build test_parallel with ZPSE_MT
# and require its frames to match the default build's. Win32 uses CreateThread,
# so no -pthread here.
Write-Output "=== multi-core encode (ZPSE_MT) ==="
$parSrc = Join-Path $repo "tests/suites/test_parallel.c"
$parDef = Join-Path $tmp "par.def.exe"
$parMt = Join-Path $tmp "par.mt.exe"
gcc -std=c11 -O2 -Wall -Wextra -I $inc -I $corpus $parSrc $unity -o $parDef 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output "BUILD FAILED: test_parallel (default)"; $fail = 1 }
gcc -std=c11 -O2 -Wall -Wextra -DZPSE_MT -I $inc -I $corpus $parSrc $unity -o $parMt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output "BUILD FAILED: test_parallel (-DZPSE_MT)"; $fail = 1 }
if ((Test-Path $parDef) -and (Test-Path $parMt)) {
    $parLogs = @{}
    foreach ($mode in @("def", "mt")) {
        $bin = if ($mode -eq "def") { $parDef } else { $parMt }
        $parLogs[$mode] = & $bin 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "SUITE FAILED: test_parallel ($mode)"; $fail = 1 }
    }
    if (Compare-Object $parLogs["def"] $parLogs["mt"]) {
        Write-Output "test_parallel FAILED: output differs with -DZPSE_MT"
        $fail = 1
    } else {
        Write-Output "test_parallel ok (mt): identical streams"
    }
}

Write-Output "work dir: $tmp"
if ($fail -eq 0) {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    Write-Output "ALL SUITES PASS"
} else {
    Write-Output "FAILURES PRESENT"
}
exit $fail
