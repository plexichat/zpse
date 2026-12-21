/* No-allocation guard: interposes the allocator and proves the core paths
 * never call it.
 *
 * The suite links the library's unity translation unit unmodified and defines
 * malloc / calloc / realloc / free here. Every allocator call in the unity
 * object is an undefined external, so the linker binds it to these
 * definitions; the MinGW-w64 PE linker does that for the unity object exactly
 * as ELF does. Each wrapper still returns real memory, because the baseline
 * this suite exists to remove does allocate on one path. It forwards to
 * HeapAlloc/HeapFree on Windows and mmap/munmap elsewhere. MSVCRT's malloc
 * cannot be reached through __imp_malloc here: referencing that import also
 * pulls libmsvcrt's stub object, which defines malloc/calloc/realloc/free and
 * collides with these definitions ("multiple definition of `malloc'").
 *
 * Counters are per-window, not process-wide: arm() zeroes them, disarm()
 * freezes them, and each check brackets one public call, so every path is
 * judged on its own. They are atomic because the -DZPSE_MT build runs encode
 * workers on other threads.
 *
 * Asserted zero here: zpse_compress_block[_ex] and zpse_decompress_block[_ex]
 * at levels 1-9 over 4/64/256 KiB blocks; zpse_compress_frame[_ex] and
 * zpse_decompress_frame[_ex] over whole-frame commits and PSE1 block frames
 * (one case forces PSE1 with CHECKSUM); the 4 KiB page forms and a 4 KiB
 * page-sized frame; zpse_compress_frame_parallel (serial fallback and
 * ZPSE_MT workers). The whole-frame ladder runs on every frame encode; the
 * 16-bit mr corpus reaches MRD, which is why this suite fails on a baseline
 * whose src/mrd.c still mallocs its control streams. Once that allocation is
 * gone (D3 unit 1), this file needs no change to go green.
 *
 * Reported, not asserted: the whole-frame BSM1 encode (1 MiB mr frame;
 * src/txf/bsm1.c takes one frame-sized buffer for the call and frees it
 * before returning, because a single LZ4 block needs a contiguous n-byte
 * destination and the public API has no channel to ask the caller for one)
 * and the opt-in f64fast encode/decode (src/f64fast.c caches malloc'd
 * per-thread arenas). Both belong to other units; their allocations must not
 * turn this suite red once the core is clean. BSM1 is skipped on this
 * gcc/MinGW host because its pre-existing bitshuffle AVX2 ABI fault would
 * crash before the count could be taken; it runs under clang and the Linux
 * gcc build.
 *
 * Out of scope by design: rlefast.c's thread-local staging array is static
 * storage, not the heap; caller-owned ZpseEncoder/ZpseDecoder contexts and
 * arenas are the caller's bytes; vendored LZ4 does not allocate.
 */
#if !defined(_WIN32) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1
#endif

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include "zpse/zpse.h"
#include "zpse/api.h"
#include "zpse/arena.h"
#include "zpse/constants.h"
#include "zpse/f64fast.h"

/* api.c owns these opt-in bits (they are not public yet); repeat the one
 * value this suite needs rather than reaching into a src header. */
#define NA_ENC_F64FAST (UINT32_C(1) << 16)
/* This gcc/MinGW build lowers the bitshuffle AVX2 by-value __m256i arguments
 * to an under-aligned stack slot, so whole-frame BSM1 faults here on main
 * c96478f too (pre-existing, not an allocation result). clang and the Linux
 * gcc build are fine, so only this host skips the informational BSM1 case. */
#if defined(__GNUC__) && !defined(__clang__) && \
    (defined(_WIN32) || defined(__CYGWIN__))
#define NA_BS16_SAFE 0
#else
#define NA_BS16_SAFE 1
#endif

/* ---- allocator interposition ----------------------------------------- */

static _Atomic int na_armed;
static _Atomic unsigned long na_calls;
static _Atomic unsigned long na_bytes;
static _Atomic unsigned long na_frees;

#if defined(_WIN32)
static void *na_raw_alloc(size_t n)
{
    if (n == 0u) n = 1u;
    return HeapAlloc(GetProcessHeap(), 0u, n);
}

static void *na_raw_calloc(size_t a, size_t b)
{
    if (a != 0u && b > (SIZE_MAX / a)) return 0;
    if (a == 0u || b == 0u) return na_raw_alloc(1u);
    return HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, a * b);
}

static void *na_raw_realloc(void *p, size_t n)
{
    if (p == 0) return na_raw_alloc(n);
    if (n == 0u) {
        HeapFree(GetProcessHeap(), 0u, p);
        return 0;
    }
    return HeapReAlloc(GetProcessHeap(), 0u, p, n);
}

static void na_raw_free(void *p)
{
    if (p != 0) HeapFree(GetProcessHeap(), 0u, p);
}
#else
#define NA_HDR 16u
/* The size lives in the last size_t of the header, i.e. immediately before
 * the pointer handed out, so both readers find it as p[-1]. */
static void *na_raw_alloc(size_t n)
{
    size_t body = (n == 0u) ? 1u : ((n + NA_HDR - 1u) & ~(NA_HDR - 1u));
    void *m = mmap(0, body + NA_HDR, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 0;
    ((size_t *)((uint8_t *)m + NA_HDR))[-1] = body;
    return (uint8_t *)m + NA_HDR;
}

static void na_raw_free(void *p)
{
    if (p != 0) munmap((uint8_t *)p - NA_HDR, ((size_t *)p)[-1] + NA_HDR);
}

static void *na_raw_calloc(size_t a, size_t b)
{
    if (a != 0u && b > (SIZE_MAX / a)) return 0;
    return na_raw_alloc(a * b);
}

static void *na_raw_realloc(void *p, size_t n)
{
    size_t old, keep;
    void *q;

    if (p == 0) return na_raw_alloc(n);
    if (n == 0u) {
        na_raw_free(p);
        return 0;
    }
    q = na_raw_alloc(n);
    if (q == 0) return 0;
    old = ((size_t *)p)[-1];
    keep = old < n ? old : n;
    memcpy(q, p, keep);
    na_raw_free(p);
    return q;
}
#endif

static void na_note_alloc(size_t n)
{
    if (atomic_load_explicit(&na_armed, memory_order_relaxed)) {
        (void)atomic_fetch_add_explicit(&na_calls, 1ul, memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&na_bytes, (unsigned long)n,
                                        memory_order_relaxed);
    }
}

void *malloc(size_t n)
{
    na_note_alloc(n);
    return na_raw_alloc(n);
}

void *calloc(size_t a, size_t b)
{
    na_note_alloc(a * b);
    return na_raw_calloc(a, b);
}

void *realloc(void *p, size_t n)
{
    na_note_alloc(n);
    return na_raw_realloc(p, n);
}

void free(void *p)
{
    if (atomic_load_explicit(&na_armed, memory_order_relaxed)) {
        (void)atomic_fetch_add_explicit(&na_frees, 1ul, memory_order_relaxed);
    }
    na_raw_free(p);
}

/* ---- counting window and result accounting --------------------------- */

static int g_fails;
static int g_checks;
static unsigned long g_bytes;
/* First pass: call every asserted path once with counting disabled. On
 * MinGW, gcc lowers _Thread_local to __emutls_get_address, which mallocs a
 * per-thread control block on the first touch of each TLS variable; that is
 * the compiler runtime setting up, not the codec allocating. The warm-up
 * builds those blocks (and nothing else) before any measured call. */
static int g_warmup;

typedef struct {
    const char *name;
    const char *detail;
    int checks;
    int fails;
    unsigned long calls;
    unsigned long bytes;
} NaGroup;

static void na_arm(void)
{
    atomic_store_explicit(&na_calls, 0ul, memory_order_relaxed);
    atomic_store_explicit(&na_bytes, 0ul, memory_order_relaxed);
    atomic_store_explicit(&na_frees, 0ul, memory_order_relaxed);
    if (g_warmup) return;
    atomic_store_explicit(&na_armed, 1, memory_order_release);
}

static void na_disarm(unsigned long *calls, unsigned long *bytes)
{
    if (g_warmup) {
        *calls = 0ul;
        *bytes = 0ul;
        return;
    }
    atomic_store_explicit(&na_armed, 0, memory_order_release);
    *calls = atomic_load_explicit(&na_calls, memory_order_relaxed);
    *bytes = atomic_load_explicit(&na_bytes, memory_order_relaxed);
}

static void na_record(NaGroup *g, const char *what, int ok,
                      unsigned long calls, unsigned long bytes)
{
    if (g_warmup) return;
    g->checks++;
    g_checks++;
    g->calls += calls;
    g->bytes += bytes;
    if (!ok) {
        printf("FAIL %-14s %-30s call did not round-trip\n", g->name, what);
        g->fails++;
        g_fails++;
        return;
    }
    if (calls != 0ul || bytes != 0ul) {
        printf("FAIL %-14s %-30s %lu allocation(s), %lu bytes allocated\n",
               g->name, what, calls, bytes);
        g->fails++;
        g_fails++;
        g_bytes += bytes;
    }
}

static void na_group_line(const NaGroup *g)
{
    if (g_warmup) return;
    printf("%s %-14s %-34s checks=%d allocs=%lu bytes=%lu\n",
           g->fails != 0 ? "FAIL" : "ok  ", g->name, g->detail,
           g->checks, g->calls, g->bytes);
}

/* ---- deterministic, allocation-free corpora --------------------------- */

#define MAXN (1048576u)
#define BLKMAX (262144u)
#define COMP_CAP (MAXN + MAXN / 8u + 65536u)

_Alignas(ZPSE_ARENA_ALIGN) static unsigned char enc_arena[ZPSE_ENC_ARENA_SIZE];
_Alignas(ZPSE_ARENA_ALIGN) static unsigned char dec_arena[ZPSE_DEC_ARENA_SIZE];
_Alignas(ZPSE_ARENA_ALIGN) static unsigned char mt_enc[4][ZPSE_ENC_ARENA_SIZE];
static void *const mt_arenas[4] = { mt_enc[0], mt_enc[1], mt_enc[2], mt_enc[3] };

static uint8_t input[MAXN];
static uint8_t comp[COMP_CAP];
static uint8_t out[MAXN];

typedef void (*NaFill)(uint8_t *p, size_t n);

static uint32_t na_rng;

static uint32_t na_rand(void)
{
    na_rng = na_rng * 1664525u + 1013904223u;
    return na_rng;
}

static void fill_random(uint8_t *p, size_t n)
{
    size_t i;

    na_rng = 0x12345678u;
    for (i = 0; i < n; ++i) p[i] = (uint8_t)(na_rand() >> 24);
}

static void fill_zeros(uint8_t *p, size_t n)
{
    memset(p, 0, n);
}

static void fill_incr(uint8_t *p, size_t n)
{
    size_t i;

    for (i = 0; i < n; ++i) p[i] = (uint8_t)i;
}

static void fill_text(uint8_t *p, size_t n)
{
    static const char words[] =
        "the quick brown fox jumps over the lazy dog and the river flows "
        "past the mill while a small compiler reads its own source tree ";
    size_t i;

    for (i = 0; i < n; ++i) p[i] = (uint8_t)words[i % (sizeof words - 1u)];
}

static void fill_records(uint8_t *p, size_t n)
{
    size_t i;

    for (i = 0; i + 4u <= n; i += 4u) {
        uint32_t v = 1000u + (uint32_t)(i / 4u) * 7u;

        p[i] = (uint8_t)v;
        p[i + 1u] = (uint8_t)(v >> 8);
        p[i + 2u] = (uint8_t)(v >> 16);
        p[i + 3u] = (uint8_t)(v >> 24);
    }
    while (i < n) p[i++] = 0;
}

/* 16-bit little-endian samples whose deltas are +11 except every 17th, which
 * is zero: mean |delta| ~10.35, 100% int8-fit and ~5.9% zeros, inside MRD's
 * gate (4..14 mean, >=5% zeros) and below DPCM1's (>=18 mean). Period 17 is
 * coprime with every sample stride the whole-frame probe and MRD gate use at
 * these sizes, so the sampled zero share cannot alias away. */
static void fill_mr16(uint8_t *p, size_t n)
{
    uint16_t v = 4000u;
    size_t i;

    for (i = 0; i + 1u < n; i += 2u) {
        if (i != 0u) {
            uint16_t d = ((i / 2u) % 17u == 0u) ? 0u : 11u;

            v = (uint16_t)(v + d);
        }
        p[i] = (uint8_t)v;
        p[i + 1u] = (uint8_t)(v >> 8);
    }
    if ((n & 1u) != 0u) p[n - 1u] = 0;
}

/* The f64fast lane shape: byte 7 is one value (0x3F) in every 8-byte lane,
 * and the low byte walks. looks_like_f64 sees one distinct high byte. */
static void fill_f64(uint8_t *p, size_t n)
{
    size_t i;

    for (i = 0; i + 8u <= n; i += 8u) {
        p[i] = (uint8_t)((i / 8u) * 3u);
        p[i + 1u] = 0u;
        p[i + 2u] = 0u;
        p[i + 3u] = 0u;
        p[i + 4u] = 0u;
        p[i + 5u] = 0u;
        p[i + 6u] = 0u;
        p[i + 7u] = 0x3Fu;
    }
}

static uint32_t level_flag(int level)
{
    return (uint32_t)((uint32_t)level << ZPSE_ENC_SPEED_SHIFT);
}

/* ---- block paths ------------------------------------------------------ */

static void run_block_paths(void)
{
    static const uint32_t sizes[3] = { 4096u, 65536u, BLKMAX };
    /* The 256 KiB case must not be mr-shaped: at levels 5-9 the block
     * selector would hand it to BITSHUFFLE_16, and this gcc/MinGW build's
     * bitshuffle AVX2 kernel has a pre-existing stack-alignment fault
     * (src/txf/bitshuffle16.c, outside this suite's subject). Records never
     * pass the mr probe, so the block group stays on the core path. */
    static const NaFill fills[3] = { fill_records, fill_text, fill_records };
    NaGroup enc = { "block-encode", "levels 1-9 x 3 block sizes", 0, 0, 0, 0 };
    NaGroup dec = { "block-decode", "same 27 encoded blocks", 0, 0, 0, 0 };
    char what[40];
    int s, l;

    for (s = 0; s < 3; ++s) {
        uint32_t n = sizes[s];

        fills[s](input, n);
        for (l = 1; l <= 9; ++l) {
            unsigned long c, b;
            uint32_t clen = 0, olen = 0;
            int rc;

            sprintf(what, "level=%d n=%lu", l, (unsigned long)n);
            na_arm();
            rc = zpse_compress_block_ex(input, n, comp, sizeof comp, &clen,
                                        0u, 1, level_flag(l), enc_arena);
            na_disarm(&c, &b);
            na_record(&enc, what,
                      rc == ZPSE_OK && clen > 0u && clen <= sizeof comp, c, b);
            if (rc != ZPSE_OK) continue;

            memset(out, 0, n);
            na_arm();
            rc = zpse_decompress_block(comp, clen, out, n, &olen, dec_arena);
            na_disarm(&c, &b);
            na_record(&dec, what,
                      rc == ZPSE_OK && olen == n && memcmp(input, out, n) == 0,
                      c, b);
        }
    }
    na_group_line(&enc);
    na_group_line(&dec);
}

/* ---- frame paths ------------------------------------------------------ */

typedef struct {
    const char *name;
    uint32_t n;
    uint32_t block;
    int level;
    uint32_t extra;
    NaFill fill;
} NaFrameCase;

static void run_frame_paths(void)
{
    static const NaFrameCase cases[] = {
        { "incr/64k/plain", 65536u, 4096u, 0, 0u, fill_incr },
        { "incr/64k/4k", 65536u, 4096u, 6, 0u, fill_incr },
        { "text/96k", 98304u, 65536u, 6, 0u, fill_text },
        { "text+crc/96k", 98304u, 65536u, 6, ZPSE_ENC_CHECKSUM, fill_text },
        { "zeros/128k", 131072u, 65536u, 6, 0u, fill_zeros },
        { "records/200k", 200000u, 65536u, 6, 0u, fill_records },
        { "random/128k", 131072u, 65536u, 1, 0u, fill_random },
        { "mr/64k", 65536u, 65536u, 1, 0u, fill_mr16 },
        { "mr/256k", 262144u, 65536u, 1, 0u, fill_mr16 }
    };
    NaGroup enc = { "frame-encode", "9 corpora incl. mr whole-frame", 0, 0, 0, 0 };
    NaGroup dec = { "frame-decode", "same 9 encoded frames", 0, 0, 0, 0 };
    size_t k;

    for (k = 0; k < sizeof cases / sizeof cases[0]; ++k) {
        const NaFrameCase *c = &cases[k];
        unsigned long ac, ab, dc, db;
        size_t flen = 0, olen = 0;
        int rc;

        c->fill(input, c->n);
        na_arm();
        if (c->level == 0) {
            rc = zpse_compress_frame(input, c->n, comp, sizeof comp, &flen,
                                     c->block, enc_arena);
        } else {
            rc = zpse_compress_frame_ex(input, c->n, comp, sizeof comp, &flen,
                                        c->block, level_flag(c->level) |
                                        c->extra, enc_arena);
        }
        na_disarm(&ac, &ab);
        na_record(&enc, c->name, rc == ZPSE_OK && flen > 0u &&
                  flen <= sizeof comp, ac, ab);
        if (rc != ZPSE_OK) continue;

        memset(out, 0, c->n);
        na_arm();
        rc = zpse_decompress_frame(comp, flen, out, c->n, &olen, dec_arena);
        na_disarm(&dc, &db);
        na_record(&dec, c->name,
                  rc == ZPSE_OK && olen == c->n &&
                  memcmp(input, out, c->n) == 0, dc, db);
    }
    na_group_line(&enc);
    na_group_line(&dec);
}

/* ---- page mode (4 KiB) ------------------------------------------------ */

static void fill_page_shape(uint8_t *p, size_t n, int shape)
{
    size_t i;

    switch (shape) {
    case 0:
        memset(p, 0, n);
        return;
    case 1:
        memset(p, 0x5A, n);
        return;
    case 2:
        for (i = 0; i < n; ++i) p[i] = (uint8_t)i;
        return;
    default:
        na_rng = 0x9E3779B9u;
        for (i = 0; i < n; ++i) p[i] = (uint8_t)(na_rand() >> 24);
        return;
    }
}

static void run_page_paths(void)
{
    static const char *const names[4] = {
        "zero", "const5A", "increment", "noise"
    };
    NaGroup block = { "page-block", "4 KiB page forms", 0, 0, 0, 0 };
    NaGroup frame = { "page-frame", "32 KiB / 4096 block + CHECKSUM", 0, 0, 0, 0 };
    int s;

    for (s = 0; s < 4; ++s) {
        unsigned long ac, ab, dc, db;
        uint32_t clen = 0, olen = 0;
        int rc;

        fill_page_shape(input, 4096u, s);
        na_arm();
        rc = zpse_compress_block(input, 4096u, comp, sizeof comp, &clen,
                                 0u, 1, enc_arena);
        na_disarm(&ac, &ab);
        na_record(&block, names[s], rc == ZPSE_OK && clen > 0u &&
                  clen <= sizeof comp, ac, ab);
        if (rc != ZPSE_OK) continue;

        memset(out, 0, 4096u);
        na_arm();
        rc = zpse_decompress_block(comp, clen, out, 4096u, &olen, dec_arena);
        na_disarm(&dc, &db);
        na_record(&block, names[s], rc == ZPSE_OK && olen == 4096u &&
                  memcmp(input, out, 4096u) == 0, dc, db);
    }

    /* CHECKSUM forces the whole-frame ladder to decline, so this really is
     * the page-sized PSE1 frame loop and not a DCM1/MRD frame. */
    fill_text(input, 32768u);
    {
        unsigned long ac, ab, dc, db;
        size_t flen = 0, olen = 0;
        int rc;

        na_arm();
        rc = zpse_compress_frame_ex(input, 32768u, comp, sizeof comp, &flen,
                                    4096u,
                                    level_flag(6) | ZPSE_ENC_CHECKSUM,
                                    enc_arena);
        na_disarm(&ac, &ab);
        na_record(&frame, "text/32k", rc == ZPSE_OK && flen > 0u &&
                  flen <= sizeof comp, ac, ab);
        if (rc == ZPSE_OK) {
            memset(out, 0, 32768u);
            na_arm();
            rc = zpse_decompress_frame(comp, flen, out, 32768u, &olen,
                                       dec_arena);
            na_disarm(&dc, &db);
            na_record(&frame, "text/32k", rc == ZPSE_OK && olen == 32768u &&
                      memcmp(input, out, 32768u) == 0, dc, db);
        }
    }
    na_group_line(&block);
    na_group_line(&frame);
}

/* ---- parallel frame encode ------------------------------------------- */

static void run_parallel_path(void)
{
    NaGroup g = { "parallel-frame", "262144 / 65536, 4 workers", 0, 0, 0, 0 };
    unsigned long ac, ab, dc, db;
    size_t flen = 0, olen = 0;
    int rc;

    fill_random(input, 262144u);
    na_arm();
    rc = zpse_compress_frame_parallel(input, 262144u, comp, sizeof comp,
                                      &flen, 65536u,
                                      level_flag(6) | ZPSE_ENC_CHECKSUM, 0,
                                      4u, mt_arenas, 4u);
    na_disarm(&ac, &ab);
    na_record(&g, "encode", rc == ZPSE_OK && flen > 0u &&
              flen <= sizeof comp, ac, ab);
    if (rc == ZPSE_OK) {
        memset(out, 0, 262144u);
        na_arm();
        rc = zpse_decompress_frame(comp, flen, out, 262144u, &olen, dec_arena);
        na_disarm(&dc, &db);
        na_record(&g, "decode", rc == ZPSE_OK && olen == 262144u &&
                  memcmp(input, out, 262144u) == 0, dc, db);
    }
    na_group_line(&g);
}

/* ---- reported, not asserted ------------------------------------------ */

static void run_info_paths(void)
{
#if NA_BS16_SAFE
    {
        unsigned long ac = 0, ab = 0;
        size_t flen = 0;
        int enc_ok;
        const char *form = "pse1";

        fill_mr16(input, MAXN);
        na_arm();
        enc_ok = zpse_compress_frame_ex(input, MAXN, comp, sizeof comp,
                                        &flen, 65536u, level_flag(6),
                                        enc_arena) == ZPSE_OK;
        na_disarm(&ac, &ab);
        if (enc_ok) {
            if (comp[0] == 'B' && comp[1] == 'S' && comp[2] == 'M' &&
                comp[3] == '1') {
                form = "BSM1";
            } else if (comp[0] == 'M' && comp[1] == 'R' && comp[2] == 'D' &&
                       comp[3] == '1') {
                form = "MRD1";
            } else if (comp[0] == 'D' && comp[1] == 'C' && comp[2] == 'M' &&
                       comp[3] == '1') {
                form = "DCM1";
            }
        }
        /* Only the encode is reported: src/txf/bsm1.c's decode is another
         * unit's, and gcc's AVX2 stack realignment on Windows faults in the
         * bitshuffle inverse kernel. */
        printf("info %-14s %-34s %s (%s), encode: %lu calls/%lu bytes\n",
               "bsm1-frame", "1 MiB mr shape, reported not asserted",
               enc_ok ? "committed" : "declined", form, ac, ab);
    }
#else
    /* Pre-existing host fault (see NA_BS16_SAFE): calling this path would
     * crash inside src/txf/bitshuffle16.c before it could report anything. */
    printf("info %-14s %-34s skipped: gcc/MinGW bitshuffle AVX2 ABI fault\n",
           "bsm1-frame", "1 MiB mr shape, reported not asserted");
#endif
    {
        unsigned long ac = 0, ab = 0, dc = 0, db = 0;
        size_t flen = 0, olen = 0;
        int enc_ok = 0, dec_ok = 0;

        fill_f64(input, 65536u);
        na_arm();
        enc_ok = zpse_compress_frame_ex(input, 65536u, comp, sizeof comp,
                                        &flen, 65536u,
                                        level_flag(6) | NA_ENC_F64FAST,
                                        enc_arena) == ZPSE_OK;
        na_disarm(&ac, &ab);
        if (enc_ok) {
            memset(out, 0, 65536u);
            na_arm();
            dec_ok = zpse_decompress_frame(comp, flen, out, 65536u, &olen,
                                           dec_arena) == ZPSE_OK &&
                     olen == 65536u && memcmp(input, out, 65536u) == 0;
            na_disarm(&dc, &db);
        }
        /* Release the cached arenas while disarmed: those frees are reported
         * nowhere because they are not part of an encode/decode call. */
        zpse_f64fast_release();
        printf("info %-14s %-34s %s, roundtrip=%s, encode+decode: %lu calls/"
               "%lu bytes\n",
               "f64fast", "opt-in, reported not asserted",
               enc_ok ? "committed" : "declined", dec_ok ? "ok" : "n/a",
               ac + dc, ab + db);
    }
}

int main(void)
{
    /* A failure line is the product of this suite; do not let a later fault
     * or an exit path lose it in a full stdout buffer. */
    setvbuf(stdout, 0, _IONBF, 0);
    g_warmup = 1;
    run_block_paths();
    run_frame_paths();
    run_page_paths();
    run_parallel_path();
    g_warmup = 0;

    run_block_paths();
    run_frame_paths();
    run_page_paths();
    run_parallel_path();
    run_info_paths();

    if (g_fails != 0) {
        printf("NOALLOC: FAILURES (%d checks, %lu bytes allocated)\n",
               g_checks, g_bytes);
        fflush(stdout);
        return 1;
    }
    printf("NOALLOC: ALL OK (%d checks, 0 bytes allocated)\n", g_checks);
    fflush(stdout);
    return 0;
}
