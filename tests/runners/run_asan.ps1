# Opt-in sanitizer harness, the PowerShell twin of run_asan.sh. It runs every
# suite in tests/suites.txt under the strongest sanitizer this toolchain can
# actually build *and run*, and says which one that was. It is NOT wired into
# the normal test runners.
#
#     powershell -ExecutionPolicy Bypass -File tests/runners/run_asan.ps1
#     powershell -ExecutionPolicy Bypass -File tests/runners/run_asan.ps1 --check
#
# --check probes the tiers, prints the one that would run, and exits without
# building the amalgamation or running a suite.
#
# Tiers, tried in this order, decided by probing -- never assumed
#   1. address+undefined  -fsanitize=address,undefined, tried with $env:CC
#                         (default gcc), then $env:ASAN_CC, then clang.
#   2. ubsan-runtime      -fsanitize=undefined -fno-sanitize-recover=all,
#                         same candidates. Prints file:line for a diagnostic.
#   3. ubsan-trap         -fsanitize=undefined -fsanitize-undefined-trap-on-error,
#                         same candidates. Needs no runtime library: a
#                         diagnostic becomes an illegal instruction.
#   4. nothing            no tier survives its probe -> print every measured
#                         reason and exit 2.
# A tier survives only when one tiny program, built with that tier's flags,
# returns 0 for a benign run, aborts on a signed-shift overflow, and -- for
# tier 1 -- aborts on a heap out-of-bounds read. Without a working sanitizer
# the same program exits 0 in all three modes.
#
# Exit codes
#   0  the chosen tier ran and every suite passed
#   1  a suite (or its link) failed, or tests/suites.txt disagrees with the tree
#   2  no sanitizer tier works here, or the amalgamation does not build under
#      the one that does
#
# Suites
#   tests/suites.txt is the one home of the suite list; this script keeps no
#   copy of its own. Blank lines and '#' comments are ignored. A name in the
#   list with no tests/suites/<name>.c is a failure, not a silent skip.
#
# Unlike run_asan.sh there is no object cache: each run compiles the
# amalgamation once (~30-40 s here) and links every suite against that object.

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$suitesTxt = Join-Path $repo "tests/suites.txt"
$unity = Join-Path $repo "src/zpse_unity.c"
$work = Join-Path ([System.IO.Path]::GetTempPath()) "zpse-tests-asan.$PID"
New-Item -ItemType Directory -Force -Path $work | Out-Null
$probeDir = Join-Path $work "probe"
New-Item -ItemType Directory -Force -Path $probeDir | Out-Null

$cc = if ($env:CC) { $env:CC } else { "gcc" }
$asanCc = if ($env:ASAN_CC) { $env:ASAN_CC } else { "" }

# -fno-sanitize-recover turns a diagnostic into an abort; without it UBSan
# prints and carries on, which would report a false pass. -O1 keeps stack
# traces usable; -g keeps file:line.
$flagsAsan = @("-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-g")
$flagsUbrt = @("-fsanitize=undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-g")
$flagsUbtr = @("-fsanitize=undefined", "-fsanitize-undefined-trap-on-error", "-fno-omit-frame-pointer", "-g")

if (-not $env:UBSAN_OPTIONS) { $env:UBSAN_OPTIONS = "halt_on_error=1" }

# One program, three modes: benign, signed shift overflow (UBSan), heap read
# past the end (ASan). Without a working sanitizer every mode exits 0.
$probeSrc = Join-Path $probeDir "probe.c"
$probeText = @'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ub(void) {
    volatile int one = 1;
    int shifted = one << 31;
    printf("%d\n", shifted);
    return 0;
}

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
'@
Set-Content -Path $probeSrc -Value $probeText -Encoding ASCII

$script:tierReason = ""
$script:probeExe = ""

# The one line of the build log that says why.
function Get-BuildError {
    $log = Join-Path $work "probe.build.log"
    $lines = Get-Content $log -ErrorAction SilentlyContinue
    # Prefer the line that names the missing library; collect2's own summary
    # line is true but says nothing about what to install.
    $line = $lines | Where-Object { $_ -match "cannot find -l|undefined reference|unable to open" } |
        Select-Object -First 1
    if (-not $line) { $line = $lines | Where-Object { $_ -match "error:" } | Select-Object -First 1 }
    if (-not $line) { $line = $lines | Select-Object -First 1 }
    if (-not $line) { $line = "(no build output)" }
    if ($line.Length -gt 200) { $line = $line.Substring(0, 200) }
    return $line
}

function Invoke-ProbeBuild {
    param([string]$Compiler, [string[]]$Flags, [string]$Name)
    $script:probeExe = Join-Path $probeDir "probe.$Name.exe"
    Remove-Item -Force -ErrorAction SilentlyContinue $script:probeExe
    $log = Join-Path $work "probe.build.log"
    & $Compiler @Flags "-std=c11" "-O1" $probeSrc "-o" $script:probeExe *> $log
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $script:probeExe)) {
        $script:tierReason = "build failed: $(Get-BuildError)"
        return $false
    }
    return $true
}

function Invoke-ProbeMode {
    param([string]$Mode, [string]$Want)
    if ($Mode) {
        & $script:probeExe $Mode *> $null
    } else {
        & $script:probeExe *> $null
    }
    $rc = $LASTEXITCODE
    $label = if ($Mode) { $Mode } else { "benign" }
    if ($Want -eq "zero") {
        if ($rc -ne 0) {
            $script:tierReason = "$label probe exited $rc"
            # 0xC0000135 is STATUS_DLL_NOT_FOUND; bash reports the same thing
            # as 127, PowerShell as the signed exception code.
            if ($rc -eq 127 -or $rc -eq -1073741515 -or $rc -eq 3221225781) {
                $script:tierReason = "$label probe exited $rc (0xC0000135: a runtime DLL is missing from PATH)"
            }
            return $false
        }
    } else {
        if ($rc -eq 0) {
            $script:tierReason = "$label probe exited 0: the sanitizer did not fire"
            return $false
        }
    }
    return $true
}

function Try-Tier {
    param([string]$Compiler, [string]$Name, [string[]]$Flags)
    if (-not (Invoke-ProbeBuild -Compiler $Compiler -Flags $Flags -Name $Name)) { return $false }
    if (-not (Invoke-ProbeMode -Mode "" -Want "zero")) { return $false }
    if (-not (Invoke-ProbeMode -Mode "ub" -Want "nonzero")) { return $false }
    if ($Name -eq "asan" -and -not (Invoke-ProbeMode -Mode "oob" -Want "nonzero")) { return $false }
    return $true
}

# Candidates in tier order: $env:CC, then $env:ASAN_CC, then clang, deduplicated
# by resolved path so CC=clang does not probe the same binary twice.
$candidates = @()
$seen = @{}
foreach ($candidate in @($cc, $asanCc, "clang")) {
    if (-not $candidate) { continue }
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if (-not $cmd) {
        if ($candidate -eq $cc) { Write-Output "--- $candidate : not on PATH" }
        continue
    }
    $key = $cmd.Source
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = $true
    $candidates += $candidate
}

$tier = ""
$sanCc = ""
$sanFlags = @()
$tiers = @(
    @{ Name = "asan"; Flags = $flagsAsan },
    @{ Name = "ubsan-runtime"; Flags = $flagsUbrt },
    @{ Name = "ubsan-trap"; Flags = $flagsUbtr }
)
foreach ($t in $tiers) {
    foreach ($candidate in $candidates) {
        if (Try-Tier -Compiler $candidate -Name $t.Name -Flags $t.Flags) {
            $tier = $t.Name
            $sanCc = $candidate
            $sanFlags = $t.Flags
            break
        }
        Write-Output "--- $($t.Name) with ${candidate}: $script:tierReason"
    }
    if ($tier) { break }
}

Write-Output "=== sanitizer tier ==="
if (-not $tier) {
    Write-Output "SANITIZERS UNAVAILABLE: no tier survived its probe on this machine."
    Write-Output "Install a gcc or clang with sanitizer runtimes (libasan/libubsan, or"
    Write-Output "clang's libclang_rt) and retry, or use the sanitizer-free run.ps1."
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $work
    exit 2
}
$versionLine = (& $sanCc --version 2>&1 | Select-Object -First 1)
Write-Output "tier:     $tier"
Write-Output "compiler: $sanCc ($versionLine)"
Write-Output "flags:    $($sanFlags -join ' ')"

if ($args -contains "--check" -or $args -contains "-Check") {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $work
    exit 0
}

# ---- the suite list --------------------------------------------------------
if (-not (Test-Path $suitesTxt)) {
    Write-Output "FAIL: tests/suites.txt is missing; it is the one home of the suite list"
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $work
    exit 1
}
$suites = @()
foreach ($line in Get-Content $suitesTxt) {
    $name = ($line -replace "#.*", "").Trim()
    if (-not $name) { continue }
    if (-not (Test-Path (Join-Path $repo "tests/suites/$name.c"))) {
        Write-Output "FAIL: tests/suites.txt names $name, but tests/suites/$name.c is not there"
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $work
        exit 1
    }
    $suites += $name
}
if ($suites.Count -eq 0) {
    Write-Output "FAIL: tests/suites.txt names no suites"
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $work
    exit 1
}
Write-Output "suites:   $($suites.Count) from tests/suites.txt"

# ---- build the amalgamation once ------------------------------------------
$obj = Join-Path $work "unity.$tier.o"
Write-Output "=== build ($tier, $sanCc) ==="
& $sanCc @sanFlags "-std=c11" "-O1" "-I" (Join-Path $repo "include") "-c" $unity "-o" $obj
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $obj)) {
    Write-Output "FAIL: the amalgamation does not build under the $tier tier"
    Write-Output "work dir: $work"
    exit 2
}

# ---- every suite -----------------------------------------------------------
Write-Output "=== suites (tests/suites.txt, $tier) ==="
$pass = 0
$fail = 0
$total = 0
$start = Get-Date
foreach ($name in $suites) {
    $total++
    $bin = Join-Path $work "$name.exe"
    $log = Join-Path $work "$name.log"
    $t0 = Get-Date
    & $sanCc @sanFlags "-std=c11" "-O1" "-Wall" "-Wextra" `
        "-I" (Join-Path $repo "include") "-I" (Join-Path $repo "tests/corpus") `
        (Join-Path $repo "tests/suites/$name.c") $obj "-o" $bin *> (Join-Path $work "$name.build.log")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $bin)) {
        Write-Output "FAIL $name (build)"
        Get-Content (Join-Path $work "$name.build.log") -ErrorAction SilentlyContinue |
            Select-Object -Last 20 | ForEach-Object { Write-Output "     $_" }
        $fail++
        continue
    }
    & $bin *> $log
    $rc = $LASTEXITCODE
    $secs = [int]((Get-Date) - $t0).TotalSeconds
    if ($rc -eq 0) {
        Write-Output "ok   $name ${secs}s"
        $pass++
    } else {
        Write-Output "FAIL $name (exit $rc, ${secs}s)"
        if ($tier -eq "ubsan-trap" -and ($rc -eq 132 -or $rc -eq -1073741795 -or $rc -eq 3221225501)) {
            Write-Output "     that exit code is the trap (illegal instruction); this tier"
            Write-Output "     carries no runtime, so there is no file:line report."
        }
        Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 40 |
            ForEach-Object { Write-Output "     $_" }
        $fail++
    }
}

# ---- summary ---------------------------------------------------------------
$elapsed = [int]((Get-Date) - $start).TotalSeconds
Write-Output "=== summary ==="
Write-Output "tier:        $tier"
Write-Output "compiler:    $sanCc"
Write-Output "suites:      $pass/$total passed, $fail failed"
Write-Output "time:        ${elapsed}s"
if ($fail -eq 0) {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $work
    Write-Output "ALL SANITIZER SUITES PASS"
    exit 0
} else {
    Write-Output "work dir:    $work"
    Write-Output "SANITIZER FAILURES PRESENT"
    exit 1
}
