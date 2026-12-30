# zpse

A deterministic block-format compressor in C11. It uses 64 KiB blocks by
default (up to 256 KiB), supports 4 KiB page blocks, and takes caller-owned
arenas for all working memory. The library performs no heap allocation and no
I/O. A compressed block is a pure function of its own bytes, so output is
byte-identical across compilers, SIMD levels, worker counts and repeated calls.

zpse is built for predictable behavior: bounded memory, fast decode, no
allocator calls, and status codes for malformed input. It is not a
general-purpose replacement for zstd or LZ4; use the benchmarks in this tree to
compare it on your data.

## Quick start

```c
#include "zpse/zpse.h"

static _Alignas(64) uint8_t enc_arena[ZPSE_ENC_ARENA_SIZE];
static _Alignas(64) uint8_t dec_arena[ZPSE_DEC_ARENA_SIZE];
static uint8_t in[65536], comp[65536 + 32], out[65536];
uint32_t clen = 0, olen = 0;

int rc = zpse_compress_block(in, (uint32_t)sizeof in, comp,
                             (uint32_t)sizeof comp, &clen,
                             0u, 1, enc_arena);
if (rc == ZPSE_OK) {
    rc = zpse_decompress_block(comp, clen, out, (uint32_t)sizeof out,
                               &olen, dec_arena);
}
```

`ZPSE_MAX_BLOCK_SIZE` is 256 KiB; size the buffers to the largest block you
will encode or decode. `ZPSE_ENC_ARENA_SIZE` is 1344 KiB and
`ZPSE_DEC_ARENA_SIZE` is 1024 KiB. Both arenas must be 64-byte aligned. The
library initializes each arena region before reading it, so callers do not need
to zero the arenas.

## Guarantees

* **No heap allocation in the library.** All working memory comes from the
  caller's encode/decode arenas or from bounded stack storage. The non-temporal
  output guard lives in the decoder context (or call-local state for standalone
  flat decoders), and dense-tile scratch is stack-local; there is no
  thread-local storage state.
* **No allocator symbols.** `tests/runners/check_no_alloc.sh` builds the unity
  object with and without `ZPSE_MT`, syntax-checks the AVX2 path, and checks
  the standalone vendored LZ4 unit. It fails if `nm` reports any allocator,
  memory-mapping or runtime-TLS helper symbol. `test_alloc` exercises MRD,
  RLE1, F64FAST and frame decode through caller arenas.
* **Deterministic output.** Scalar and SIMD paths produce identical bytes, and
  parallel frames match single-worker frames byte for byte.
* **Bounded, checked decoding.** Every length, count, mode and index entry is
  validated. Malformed streams return a negative `ZPSE_*` status from
  `include/zpse/status.h`.
* **Optional threading.** With `-DZPSE_MT`, parallel APIs create OS threads
  (`CreateThread` on Win32, `pthread_create` on POSIX). Thread creation lets
  the OS allocate worker stacks; the library itself does not call a heap
  allocator. Without `ZPSE_MT`, the parallel APIs are serial functions with the
  same output.

## API overview

Include `zpse/zpse.h` for the core API, status codes, constants, block/frame
functions and parallel declarations. The specialized whole-frame codecs have
their own headers: `zpse/repack.h`, `zpse/rlefast.h`, `zpse/f64fast.h`,
`zpse/dpcm1.h`, `zpse/mrd.h` and `zpse/flat7.h`.

* **Block calls:** `zpse_compress_block`, `zpse_compress_block_ex`,
  `zpse_decompress_block`, `zpse_decompress_block_ex`.
* **Frame calls:** `zpse_compress_frame`, `zpse_compress_frame_ex`,
  `zpse_decompress_frame`, `zpse_decompress_frame_ex`.
* **Random access:** `zpse_compress_frame_indexed` appends a checksummed
  `FrameIndex`; `zpse_seek_frame` and `zpse_seek_frame_ex` decode one block
  without decoding earlier blocks.
* **Parallel and streaming calls:** `include/zpse/parallel.h` provides
  multi-worker frame encode/decode, streamed frame encode, batch decode and
  persistent worker pools. Callers supply one arena per worker and any scratch
  buffers required by the streamed/pool APIs.
* **Whole-frame helpers:** `zpse_flat7_encode`/`_decode`,
  `zpse_repack_encode`/`_decode`, `zpse_rlefast_encode`/`_decode`,
  `zpse_f64fast_encode`/`_decode`, `zpse_dpcm1_encode`/`_decode` and
  `zpse_mrd_encode`/`_decode`.

The serial frame decompression entry points transparently recognize the
whole-frame magics listed below. Parallel frame decode handles ZRPK, RLE1,
F64F, DCM1 and MRD1 serially on the calling thread, and refuses FLAT7
(`F7P1`) with `ZPSE_UNSUPPORTED_FEATURE` because it has no block index.
Seeking any whole-frame stream also returns `ZPSE_UNSUPPORTED_FEATURE`.

### Encoder flags and effort levels

`enc_flags` combines options from `include/zpse/constants.h`:

* `ZPSE_ENC_CHECKSUM` adds and verifies a per-block CRC32-C payload checksum.
  It is off by default.
* `ZPSE_ENC_LZ_FAST` writes an LZ4 block or RAW with no probe, trial or
  candidate list; it does not name a separate wire form.
* `ZPSE_ENC_HUF` offers Huffman coding over a winning LZ4 payload at levels
  5-9 (levels 1-4 write no LZ form).
* Level bits use `level << ZPSE_ENC_SPEED_SHIFT`. Levels are 1 `FASTEST`
  through 9 `MAX`; the default is 6. Levels 1-4 use trial counts and write no
  LZ form (the match finder is not run). Levels 5-9 add the LZ4 form and full
  pricing; level 8 turns the tied-field cut off, and level 9 also offers
  Huffman over the LZ payload. No level changes the wire format: every
  level's output is read by the same decoder, and a block is written in the
  smallest form found.
* Whole-frame opt-in bits are 14 (`REPACK`), 15 (`RLEFAST`) and 16
  (`F64FAST`). Bits 17 (`DPCM1`) and 18 (`MRD`) are accepted but are no-ops:
  those codecs are enabled by default on matching content. All whole-frame
  flags are skipped when `ZPSE_ENC_CHECKSUM` is requested.

## Wire format

### Frames and blocks

A normal **frame** starts with a 32-byte `PSE1` header (version, content size,
block count, optional index offset) followed by independent blocks. An
optional `FrameIndex` at the end holds one `{offset, size}` entry per block and
has its own header checksum.

A **block** carries at most 256 KiB of input (64 KiB by default). Ordinary
blocks use a 32-byte header; 4 KiB page blocks can use a 16-byte header. A
block contains a transform record, a segment directory and one payload per
segment, or one of the page/LZ forms:

* **Tiles and transforms:** segments are 1, 2, 4, 8 or 16 planes split by a
  coordinate transform. Transforms include identity, delta/xor with 8-byte
  lanes, byte transposes of width 2/4/8/16, delta-plus-transpose and a stride
  variant. Each 256-byte tile chooses a predictor, mask mode and residual mode
  from a priced search. A constant plane uses a compact dense form.
* **Page forms:** page-sized blocks may use a one-value token, a `FLAT` payload
  (raw, nibble-4, bit-2 or sub-lane packing) or a `TEXT` token stream for
  ASCII text. The `FLAT` and `TEXT` forms use a 16-byte sync-selected header.
* **Intra-block LZ:** `ZPSE_B_LZ` is a raw LZ4 1.10.0 block written by
  the tuned parser in `src/lz4block.c` and decoded by `LZ4_decompress_safe`.
  `ZPSE_B_LZ_TILE` is an LZ4-compressed tile body that expands into the tile
  decoder. The two are mutually exclusive.
* **Huffman:** `ZPSE_B_HUF` wraps a winning raw-LZ4 payload in four fixed
  ten-bit tables from `src/huf_tables.inc`. It is offered at level 9 or with
  `ZPSE_ENC_HUF` and kept only when it saves at least 1/64 of the payload.

The payload CRC32-C is optional and off by default. When enabled, the encoder
writes it and the decoder verifies it. Header checksums are always present and
verified.

### Whole-frame forms

Six self-delimiting whole-frame magics exist outside the ordinary `PSE1` block
ladder:

| magic | wire form | selection | gate / notes |
| --- | --- | --- | --- |
| `F7P1` | FLAT7: 40-byte header + 7-bit-packed ASCII region | explicit `zpse_flat7_encode`; the CLI `c` path also tries it when eligible | ASCII with a redundancy gate that leaves repetitive text on the block path |
| `ZRPK` | REPACK: fixed-width w-bit ASCII codes (w = 1..7) with inverse symbol map | opt-in bit 14 or CLI `-R`; explicit `zpse_repack_encode` | declines non-ASCII; size codec, not a speed path |
| `RLE1` | 12-byte CRC'd header + (value, run-1) pairs, 255-byte continuation escape | opt-in bit 15; explicit `zpse_rlefast_encode` | commits when at least 90% of the sample is in narrow runs of four or more |
| `F64F` | 24-byte CRC'd envelope around a rendered PSE1 frame with pinned transform 9 | opt-in bit 16; explicit `zpse_f64fast_encode` | float64-shaped input: byte length multiple of 8, high lane bytes from a small dominant alphabet |
| `DCM1` | 16-byte header + verbatim prefix + int8 sample deltas + escape table | default, no flag (bit 17 accepted as a no-op) | smooth 16-bit sample streams such as x-ray images |
| `MRD1` | 24-byte header + verbatim prefix + int8 deltas, zero-run RLE and escape table | default, no flag (bit 18 accepted as a no-op) | 16-bit sample streams with mostly int8 deltas and zeros, such as Silesia `mr` |

`F7P1` and `ZRPK` are produced by explicit encoder calls or CLI options; the
CLI **bench** command can also compare FLAT7 (`-F7`/`-7`) and REPACK (`-R`)
against the block encoder in memory. The whole-frame ladder in
`zpse_compress_frame_ex` tries opt-in codecs 14-16 in order, then default
codecs DPCM1 and MRD when no checksum is requested. A commit writes one
indivisible frame; a decline leaves the output untouched for the next codec or
the block encoder.

## Building and testing

There is no build system. Compile `src/zpse_unity.c` with your program to get
the complete library in one translation unit:

```sh
gcc -std=c11 -O2 -Iinclude src/zpse_unity.c your_program.c -o your_program
```

For the multi-threaded build, add `-DZPSE_MT` and `-pthread` on POSIX
(Win32 uses `CreateThread` directly):

```sh
gcc -std=c11 -O2 -DZPSE_MT -pthread -Iinclude src/zpse_unity.c your_program.c -o your_program
```

Run the full test suite from any directory:

```sh
bash tests/runners/run.sh
```

The runner builds and runs every suite in `tests/suites/`, runs the
default/forced-scalar/trial-order parity and fuzz checks, builds and runs the
`ZPSE_MT` parallel suite, runs the no-allocator symbol check, compiles every
public header alone in C11 and C++17, tests page kernels with
`ZPSE_AVX2_ABI_OK=0`, and performs single-threaded and multi-threaded CLI
round-trip smoke checks. `tests/runners/run.ps1` is the PowerShell twin;
`tests/runners/run_msvc.cmd` runs all suites and parity under MSVC. The
shared suite list is `tests/runners/suites.txt`.

Run the allocation check on its own with:

```sh
bash tests/runners/check_no_alloc.sh
```

It compiles `src/zpse_unity.c` for the default and `-DZPSE_MT` configurations,
syntax-checks the AVX2 path, compiles the standalone vendored LZ4 unit, and
fails on any undefined allocator, memory-mapping or runtime-TLS helper symbol.
The sanitizer harness is `tests/runners/run_asan.sh`; it runs in the Linux
`asan+ubsan` CI job and can be run locally. Run the header check on its own
with `bash tests/runners/check_headers.sh`.

AVX2 kernels are selected at runtime by `zpse_cpu_caps()`, and scalar
fallbacks are kept bit-identical. GCC on Windows cannot pass 32-byte stack
slots as by-value `__m256i`, so `hot.h` sets `ZPSE_AVX2_ABI_OK` to 0 there and
uses SSE2/scalar paths. Pass `-DZPSE_AVX2_ABI_OK=0` to force the same
configuration on other hosts.

## Benchmarks

No benchmark numbers are hard-coded in this README: rates depend on compiler,
CPU, memory and host load. Every corpus and table can be regenerated from the
scripts under `tests/benchmarks/`; they stage inputs in memory and write only
to a temporary directory.

* `tests/benchmarks/refresh_tables.sh` regenerates the benchmark tables from
  the harnesses in one pass and fetches missing corpora/tools into a temporary
  directory. Use `--fast` for fewer iterations.
* `bench.c` measures the 64 KiB byte patterns and machine ceilings.
* `bench_levels.c` measures effort levels over the columnar matrix;
  `bench_columnar.c` compares per-case transforms.
* `silesia.sh` measures the Silesia corpus; `bench_pareto.sh` compares ratio and
  speed against lz4 and zstd.
* `page_table.sh` and `page_table_static.sh` measure the generated 4 KiB page
  corpus; `bench_pagedict.c` measures the caller-side page dictionary.
* `bench_parallel.c` and `bench_batch_decode.c` measure worker scaling and
  batch decode; `bench_lz.c` measures the raw-LZ4 block candidate.
* `binary_size.sh` reports compiled object size; `huf_train.c` refits the
  Huffman tables.

The benchmark scripts use `CC` (default `cc`) and accept `--fast` or smaller
repetition counts where noted. Compare numbers only when generated with the
same compiler and host settings.

## CLI

`tests/tools/zpse_cli.c` is the reference front end:

```sh
zpse_cli c [opts] IN OUT       compress a file to a frame
zpse_cli d [opts] IN OUT       decompress a frame
zpse_cli x FILE BLOCK OUT      decode one block through the index
zpse_cli dir FILE              print the frame's random-access directory
zpse_cli bench [opts] FILE...  measure compress/decompress in memory
zpse_cli col IN.csv OUT        type CSV columns and compress the columnar blob
zpse_cli uncol IN OUT.csv      rebuild the CSV byte for byte
zpse_cli colcheck IN.csv       verify both columnar and text ratios
```

Common options: `-l N` selects a level (default 6), `-b BYTES` sets block size (default
65536, maximum 262144; use 4096 for page tests), `-t N` selects workers,
`-x` appends the FrameIndex, `-c` emits and verifies payload CRC32-C, `-F`
selects the one-pass LZ4/RAW mode, and `-R` tries a REPACK frame on compress.
`bench` accepts `-F7`/`-7` for a FLAT7 A/B arm, `-R` for a REPACK A/B arm,
`-r N` for repetitions, `-n N` to limit input bytes and `-q` for summary-only
output.

## Known limitations

* **No cross-block window.** LZ blocks are raw LZ4 blocks with a 64 KiB
  distance window, and each block is independent. The Huffman wrapper is an
  optional layer over an LZ4 payload, not a general entropy coder for tile
  forms.
* **Encode cost is in the decision.** The encoder screens transforms, tile
  predictors and candidate forms per block, then prices survivors. The LZ4
  candidate itself is one pass of the tuned LZ4 parser, so the remaining cost
  is the decision search.
* **Whole-frame codecs are shape-specific.** FLAT7, REPACK, RLE1, F64FAST,
  DPCM1 and MRD1 decline input outside their gates; the frame ladder or CLI
  then falls back to the block encoder. They are not general-purpose codecs.
* **Random access requires an index.** Without `zpse_compress_frame_indexed`,
  finding block k requires walking blocks 0..k-1.
* **Decoder hardening is tested, not formally verified.** Bounds checks and the
  hostile/fuzz suites cover the malformed inputs in the test set; there is no
  formal proof.
* **The wire format is defined by this tree.** `include/zpse/constants.h`,
  `types.h` and the encoder/decoder pair are the format reference. The parity
  suite pins byte identity across builds.

## Documentation

* [`CHANGELOG.md`](CHANGELOG.md) — release notes and breaking changes.
* [`docs/HISTORY.md`](docs/HISTORY.md) — design history, rejected experiments
  and measurements that changed the implementation.
* [`docs/page-dictionary.md`](docs/page-dictionary.md) — caller-side page
  dictionary API for repeated pages.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
