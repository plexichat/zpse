# Expects gcc on PATH. Run from anywhere; builds each test against
# src/zpse_unity.c and executes it. The suite list comes from
# tests/runners/suites.txt, shared with run.sh and the sanitizer runners.
#
# Also builds tests/test_parity.c and tests/test_fuzz.c
# in three modes -- default (runtime SIMD dispatch), -DZPSE_FORCE_SCALAR and
# -DZPSE_FORCE_TRIAL_SWAP -- and requires every mode's digest and per-case
# output to match. The first two modes prove the SIMD paths are bit-exact
# replacements for the scalar reference; the third permutes the encoder's
# candidate-attempt order and proves order cannot change a compressed byte.
# Two levels up: this script lives in tests/runners/.
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$inc = Join-Path $repo "include"
$unity = Join-Path $repo "src/zpse_unity.c"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "zpse-tests"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$fail = 0
function Same-File([string]$a, [string]$b) {
    $ha = (Get-FileHash -Path $a -Algorithm SHA256).Hash
    $hb = (Get-FileHash -Path $b -Algorithm SHA256).Hash
    return $ha -eq $hb
}
$suites = Get-Content (Join-Path $repo "tests/runners/suites.txt") |
    ForEach-Object { ($_ -replace '#.*$', '').Trim() } |
    Where-Object { $_ }
foreach ($f in (Get-ChildItem (Join-Path $repo "tests/suites/test_*.c"))) {
    $n = $f.BaseName
    if ($n -eq "test_parity" -or $n -eq "test_fuzz") { continue }
    if ($suites -notcontains $n) { Write-Output "SUITE NOT LISTED: $n"; $fail = 1 }
}
foreach ($t in $suites) {
    $src = Join-Path $repo "tests/suites/$t.c"
    $exe = Join-Path $tmp "$t.exe"
    Write-Output "=== build $t ==="
    gcc -std=c11 -O2 -Wall -Wextra -I $inc -I (Join-Path $repo "tests/corpus") $src $unity -o $exe 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "BUILD FAILED: $t"; $fail = 1; continue }
    & $exe 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "SUITE FAILED: $t"; $fail = 1 }
}

Write-Output "=== scalar/SIMD/order parity ==="
# `parity` compares whole compressed corpora; `fuzz` does the same over a
# randomized corpus. Each prints one summary line (DIGEST / FUZZ cases=)
# that must match across the three builds, and the rest of their output must
# match too, so a divergence names the case that caused it.
foreach ($suite in @("parity", "fuzz")) {
    $src = Join-Path $repo "tests/suites/test_$suite.c"
    $built = $true
    foreach ($mode in @("def", "scalar", "swap")) {
        $exe = Join-Path $tmp "$suite.$mode.exe"
        Write-Output "=== build $suite ($mode) ==="
        switch ($mode) {
            "def" { gcc -std=c11 -O2 -Wall -Wextra -I $inc -I (Join-Path $repo "tests/corpus") $src $unity -o $exe 2>&1 }
            "scalar" { gcc -std=c11 -O2 -Wall -Wextra -DZPSE_FORCE_SCALAR -I $inc -I (Join-Path $repo "tests/corpus") $src $unity -o $exe 2>&1 }
            "swap" { gcc -std=c11 -O2 -Wall -Wextra -DZPSE_FORCE_TRIAL_SWAP -I $inc -I (Join-Path $repo "tests/corpus") $src $unity -o $exe 2>&1 }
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

Write-Output "=== no allocation symbols ==="
$forbiddenSyms = @(
    "malloc", "calloc", "realloc", "reallocarray", "free",
    "aligned_alloc", "aligned_free", "posix_memalign", "memalign",
    "valloc", "pvalloc", "alloca", "strdup", "strndup", "wcsdup",
    "mmap", "mmap64", "munmap", "mremap", "sbrk", "brk",
    "VirtualAlloc", "VirtualAllocEx", "VirtualFree", "VirtualReAlloc",
    "HeapAlloc", "HeapReAlloc", "HeapFree", "HeapCreate",
    "LocalAlloc", "LocalFree", "GlobalAlloc", "GlobalFree",
    "emutls_get_address", "tls_get_addr"
)
function Normalise-Symbol([string]$sym) {
    $s = $sym
    if ($s.Contains("@")) { $s = $s.Split("@")[0] }
    while ($s.StartsWith("_")) { $s = $s.Substring(1) }
    if ($s.StartsWith("imp_")) {
        $s = $s.Substring(4)
        while ($s.StartsWith("_")) { $s = $s.Substring(1) }
    }
    return $s
}
$nmTool = $null
foreach ($cand in @("nm", "llvm-nm")) {
    if (Get-Command $cand -ErrorAction SilentlyContinue) { $nmTool = $cand; break }
}
if (-not $nmTool) {
    Write-Output "ALLOCATION CHECK FAILED: neither nm nor llvm-nm is on PATH"
    $fail = 1
} else {
    $scanNoAlloc = {
        param([string]$obj, [string]$mode)
        $syms = & $nmTool -u $obj 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "NO-ALLOC CHECK FAILED: nm ($mode)"; $script:fail = 1; return }
        $bad = @()
        foreach ($line in $syms) {
            if (-not $line) { continue }
            $sym = ($line -split '\s+')[-1]
            if ($forbiddenSyms -contains (Normalise-Symbol $sym)) { $bad += $sym }
        }
        if ($bad.Count -gt 0) {
            Write-Output "NO-ALLOC CHECK FAILED ($mode): allocator/TLS symbols: $($bad -join ' ')"
            $script:fail = 1
        } else {
            Write-Output "ok ($mode): no allocator or runtime-TLS symbols"
        }
    }
    foreach ($mode in @("default", "mt")) {
        $obj = Join-Path $tmp "zpse_unity.$mode.o"
        Write-Output "=== build zpse_unity ($mode) ==="
        if ($mode -eq "mt") {
            & gcc -std=c11 -O2 -DZPSE_MT -I $inc -c $unity -o $obj 2>&1
        } else {
            & gcc -std=c11 -O2 -I $inc -c $unity -o $obj 2>&1
        }
        if ($LASTEXITCODE -ne 0) { Write-Output "NO-ALLOC CHECK FAILED: build ($mode)"; $fail = 1 }
        else { & $scanNoAlloc $obj $mode }
    }
    Write-Output "=== build zpse_unity (avx2 syntax) ==="
    & gcc -std=c11 -O2 -DZPSE_AVX2_ABI_OK=1 -I $inc -fsyntax-only $unity 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "NO-ALLOC CHECK FAILED: AVX2 syntax build"; $fail = 1 }
    else { Write-Output "ok (avx2 syntax): AVX2 code compiles" }
    Write-Output "=== build vendored lz4 (standalone) ==="
    $lz4obj = Join-Path $tmp "lz4.vendor.o"
    & gcc -std=c11 -O2 -I (Join-Path $repo "src/vendor") -c (Join-Path $repo "src/vendor/lz4.c") -o $lz4obj 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "NO-ALLOC CHECK FAILED: build (vendor lz4)"; $fail = 1 }
    else { & $scanNoAlloc $lz4obj "vendor-lz4" }
    if ($fail -eq 0) { Write-Output "NO-ALLOC CHECK PASS" }
}

Write-Output "=== public headers compile alone ==="
$hdrFail = 0
$cxx = $null
foreach ($cand in @("g++", "clang++", "c++")) {
    if (Get-Command $cand -ErrorAction SilentlyContinue) { $cxx = $cand; break }
}
if (-not $cxx) {
    Write-Output "FAIL: C++ compiler not found (set CXX)"
    $hdrFail = 1
}
foreach ($h in (Get-ChildItem (Join-Path $inc "zpse/*.h") | Sort-Object Name)) {
    $base = $h.Name
    $csrc = Join-Path $tmp "hdr_$base.c"
    Set-Content -Path $csrc -Value "#include `"zpse/$base`"`nint main(void) { return 0; }" -Encoding ASCII
    & gcc -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -I $inc -fsyntax-only $csrc 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "FAIL: $base (C11)"; $hdrFail = 1 }
    if ($cxx) {
        $cppsrc = Join-Path $tmp "hdr_$base.cpp"
        Set-Content -Path $cppsrc -Value "#include `"zpse/$base`"`nint main() { return 0; }" -Encoding ASCII
        & $cxx -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I $inc -fsyntax-only $cppsrc 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "FAIL: $base (C++17)"; $hdrFail = 1 }
    }
}
if ($hdrFail -eq 0) { Write-Output "HEADERS OK" } else { Write-Output "HEADER CHECK FAILED"; $fail = 1 }

Write-Output "=== multi-core encode (ZPSE_MT) ==="
$mtFlags = @("-DZPSE_MT")
if (-not ($env:OS -eq "Windows_NT")) { $mtFlags = @("-DZPSE_MT", "-pthread") }
$mtSrc = Join-Path $repo "tests/suites/test_parallel.c"
$mtExe = Join-Path $tmp "test_parallel.mt.exe"
& gcc -std=c11 -O2 -Wall -Wextra @mtFlags -I $inc $mtSrc $unity -o $mtExe 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Output "BUILD FAILED: test_parallel ($($mtFlags -join ' '))"
    $fail = 1
} else {
    & $mtExe 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "SUITE FAILED: test_parallel ($($mtFlags -join ' '))"; $fail = 1 }
}

Write-Output "=== page kernels without AVX2 (ZPSE_AVX2_ABI_OK=0) ==="
# The page kernels have AVX2 and scalar/SSE2 twins (see hot.h and the page
# kernel sources). Build test_pageforms with the kernels compiled out and
# require every byte of its output to match the default build, so the SIMD
# path cannot drift from the scalar reference on the new page forms. This is
# the same kind of guard the parity/fuzz loop applies to the older
# kernels; it is kept separate so those two digest checks stay unchanged.
$pfSrc = Join-Path $repo "tests/suites/test_pageforms.c"
$pfBuilt = $true
$pfLogs = @{}
foreach ($mode in @("def", "noavx")) {
    $exe = Join-Path $tmp "pageforms.$mode.exe"
    Write-Output "=== build pageforms ($mode) ==="
    switch ($mode) {
        "def" { gcc -std=c11 -O2 -Wall -Wextra -I $inc -I (Join-Path $repo "tests/corpus") $pfSrc $unity -o $exe 2>&1 }
        "noavx" { gcc -std=c11 -O2 -Wall -Wextra -DZPSE_AVX2_ABI_OK=0 -I $inc -I (Join-Path $repo "tests/corpus") $pfSrc $unity -o $exe 2>&1 }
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

Write-Output "=== CLI smoke check (ASCII prose, -l 6 -b 65536) ==="
$cli = Join-Path $tmp "zpse_cli.exe"
$asciiIn = $null
$cliSrc = Join-Path $repo "tests/tools/zpse_cli.c"
& gcc -std=c11 -O2 -Wall -Wextra -I $inc $cliSrc $unity -o $cli 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Output "BUILD FAILED: zpse_cli (smoke check)"
    $fail = 1
} else {
    $asciiIn = Join-Path $tmp "cli_ascii.in"
    $asciiFrame = Join-Path $tmp "cli_ascii.zpse"
    $asciiOut = Join-Path $tmp "cli_ascii.out"
    $lines = 0..255 | ForEach-Object { "the quick brown fox jumps over the lazy dog and then runs through the green field near the old village $_ english prose with common words and ordinary punctuation is what the static table expects to see here" }
    Set-Content -Path $asciiIn -Value $lines -Encoding ASCII
    & $cli c -l 6 -b 65536 -x $asciiIn $asciiFrame 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Output "CLI FAILURE: compress (c -l 6 -b 65536 -x)"
        $fail = 1
    } else {
        & $cli dir $asciiFrame 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Output "CLI FAILURE: dir on frame"; $fail = 1 }
        & $cli d $asciiFrame $asciiOut 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Output "CLI FAILURE: decompress (d)"; $fail = 1 }
        elseif (-not (Same-File $asciiIn $asciiOut)) { Write-Output "CLI FAILURE: round-trip mismatch (ascii prose)"; $fail = 1 }
    }
}

Write-Output "=== CLI smoke check (multi-threaded, -t 2) ==="
$cliMt = Join-Path $tmp "zpse_cli.mt.exe"
& gcc -std=c11 -O2 -Wall -Wextra @mtFlags -I $inc $cliSrc $unity -o $cliMt 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Output "BUILD FAILED: zpse_cli (multi-threaded smoke check)"
    $fail = 1
} elseif ($asciiIn -and (Test-Path $asciiIn)) {
    $stFrame = Join-Path $tmp "cli_st.zpse"
    $mtFrame = Join-Path $tmp "cli_mt.zpse"
    $mtOut = Join-Path $tmp "cli_mt.out"
    & $cliMt c -t 1 -l 6 -b 4096 -x $asciiIn $stFrame 2>&1 | Out-Null
    $stRc = $LASTEXITCODE
    & $cliMt c -t 2 -l 6 -b 4096 -x $asciiIn $mtFrame 2>&1 | Out-Null
    $mtRc = $LASTEXITCODE
    if ($stRc -ne 0) {
        Write-Output "CLI FAILURE: single-worker compress (c -t 1 -l 6 -b 4096 -x)"
        $fail = 1
    } elseif ($mtRc -ne 0) {
        Write-Output "CLI FAILURE: multi-threaded compress (c -t 2 -l 6 -b 4096 -x)"
        $fail = 1
    } elseif (-not (Same-File $stFrame $mtFrame)) {
        Write-Output "CLI FAILURE: frame mismatch (1 worker vs 2 workers)"
        $fail = 1
    } else {
        & $cliMt d -t 2 $mtFrame $mtOut 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Output "CLI FAILURE: multi-threaded decompress (d -t 2)"; $fail = 1 }
        elseif (-not (Same-File $asciiIn $mtOut)) { Write-Output "CLI FAILURE: round-trip mismatch (multi-threaded ascii prose)"; $fail = 1 }
    }
}

if ($fail -eq 0) { Write-Output "ALL SUITES PASS" } else { Write-Output "FAILURES PRESENT" }
exit $fail
