/* Intra-block LZ: the single raw-LZ4 block form, with one tuned parser for
 * every block size and one vendored LZ4 decoder. This file replaces src/lz.c,
 * src/lz2.c, src/lzh.c and src/lzfast.c.
 *
 * Every LZ payload has one shape:
 *
 *   u32 uncompressed_bytes   (kept for the block layer's accounting)
 *   u32 command_count        (exact LZ4 sequence count)
 *   raw LZ4 block            output of the tuned parser
 *
 * LZ4's raw-block window is 64 KiB by definition, which is exactly the
 * default block size here, so a block is self-contained: no history, no
 * frame and no cross-block reference is possible. Larger blocks use the
 * same parser with the table positions interpreted modulo 64 KiB.
 */

#include "block_internal.h"

#include "zpse/bits.h"
#include "zpse/lz.h"
#include "zpse/status.h"

#include "vendor/lz4.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define ZPSE_LZ4_HDR 8u
#define ZPSE_LZ4_BASE_TABLE_BYTES (2u << 15)
#define ZPSE_LZ4_TABLE_BYTES (4u << 16)
#define ZPSE_LZ4_STAGE_BYTES 65536u
#define ZPSE_LZ4_SAMPLE_BITS 11u
#define ZPSE_LZ4_SAMPLE_TABLE_BYTES (2u << ZPSE_LZ4_SAMPLE_BITS)

/* Count the sequences in a raw LZ4 block. The block layer uses this as the
 * command count in its "bytes per command" decode-cost gate; it is derived
 * from the stream we just wrote, so it is exact for our own output. The
 * walk stops at the last five bytes, which LZ4 reserves for trailing
 * literals. A malformed stream cannot reach this function (only encoded
 * output is counted), but the bounds checks keep it safe anyway.
 *
 * `payload` is the raw block itself, without the [u32 n][u32 cmds] header.
 * Encoders write the exact count into the header, so this walk is only a
 * defensive fallback for callers that carry an unknown count. */
uint32_t zpse_lz_cmd_count(const uint8_t *payload, uint32_t len)
{
    const uint8_t *p;
    const uint8_t *end;
    const uint8_t *last;
    uint32_t cmds = 0u;

    if (len <= 5u) {
        return 1u;
    }
    p = payload;
    end = p + len;
    last = end - 5u;
    while (p < last) {
        uint32_t ll;
        uint8_t tok = *p++;

        ll = (uint32_t)tok >> 4;
        /* Neither length extends. At most 14 literals and two offset
         * bytes precede the next token. Leave the tail to the exact walk. */
        if ((size_t)(end - p) >= 22u &&
            ((ll != 15u) & ((tok & 15u) != 15u))) {
            p += ll + 2u;
            cmds++;
            continue;
        }
        if (ll == 15u) {
            uint8_t b;
            do {
                if (p >= end) {
                    return cmds ? cmds : 1u;
                }
                b = *p++;
                ll += (uint32_t)b;
            } while (b == 255u);
        }
        if (ll > (uint32_t)(end - p)) {
            return cmds ? cmds : 1u;
        }
        p += ll;
        if (p >= last) {
            break;
        }
        if ((size_t)(end - p) < 2u) {
            break;
        }
        p += 2u; /* little-endian match distance */
        if ((tok & 15u) == 15u) {
            uint8_t b;
            do {
                if (p >= end) {
                    return cmds ? cmds : 1u;
                }
                b = *p++;
            } while (b == 255u);
        }
        cmds++;
    }
    return cmds ? cmds : 1u;
}

/* ---- The raw-LZ4 parser --------------------------------------------- */

static inline uint8_t *tl_ext(uint8_t *p, uint32_t x)
{
    while (x >= 255u) {
        *p++ = 255u;
        x -= 255u;
    }
    *p++ = (uint8_t)x;
    return p;
}

static inline uint32_t tl_end(const uint8_t *s, uint32_t n, uint32_t i,
                              uint32_t d)
{
    uint32_t end = i + 4u;

    while (end + 8u <= n - 5u) {
        uint64_t x = zpse_load_u64le(s + end) ^ zpse_load_u64le(s + end - d);
        if (x) {
#if defined(__GNUC__) || defined(__clang__)
            end += (uint32_t)__builtin_ctzll(x) / 8u;
#endif
            break;
        }
        end += 8u;
    }
    while (end < n - 5u && s[end] == s[end - d]) {
        ++end;
    }
    return end;
}

/* One greedy LZ4 parse, with width=4 or width=5 hash, stride=1 and table
 * geometry fixed at compile time. Six instantiations cover every caller:
 *   base       bits=15, width=5, no match-side map (levels 1-7, public)
 *   strong2    bits=16, width=5, one backup slot   (level 8)
 *   strong3    bits=16, width=5, backup + skip     (level 9)
 *   sample     bits=11, width=5, no match-side map (screening samples)
 *   base_big   base with positions modulo 64 KiB  (blocks > 64 KiB)
 *   tile       bits=16, width=4, backup + skip     (LZ+tile tile bodies)
 * The constants and the level branches fold away so the hot loop has no
 * per-position table-size or backfill tests. The normal three emit exactly
 * the same bytes as before; the big form uses the same 64 KiB LZ window and
 * checks the candidate distance before reading.
 *
 * With FILL==3 the newest and previous position for each hash share one
 * 32-bit slot (low 16 = newest, high 16 = previous) in the same 4<<BITS byte
 * table, so the match and its backup come from one load and one store. */
#define TL_HASH4(X, BITS)                                                      \
    (2u * (uint32_t)((((uint32_t)(X)) * 2654435761u) >> (32u - (unsigned)(BITS))))
#define TL_HASH5(X, mul, shift)                                                \
    (2u * (uint32_t)((((X) << 24) * (mul)) >> (shift)))
#define TL_HASH(HASHW, X, BITS, mul, shift)                                    \
    ((HASHW) == 4 ? TL_HASH4(X, BITS) : TL_HASH5(X, mul, shift))

#define TL_PARSE_DEFINE(NAME, BITS, FILL, BIG, HASHW)                          \
static uint32_t NAME(const uint8_t *restrict s, uint32_t n,                    \
                     uint8_t *restrict dst, uint32_t cap,                      \
                     uint8_t *restrict table)                                  \
{                                                                              \
    const uint64_t mul = UINT64_C(0x9e3779b185ebca87);                         \
    const unsigned shift = 64u - (unsigned)(BITS);                             \
    uint32_t a = 0u, i = 1u, count = 0u;                                       \
    uint8_t *p = dst + 8u;                                                     \
    memset(table, 0, (size_t)(2u + ((FILL) == 3 ? 2u : 0u)) << (BITS));        \
    while (i + 12u <= n) {                                                     \
        uint64_t x = zpse_load_u64le(s + i);                                   \
        uint32_t cur = (uint32_t)x;                                            \
        uint32_t h = TL_HASH(HASHW, x, BITS, mul, shift);                      \
        uint32_t slot = (FILL) == 3 ? (h << 1) : h;                            \
        uint32_t ent = (FILL) == 3 ? zpse_load_u32le(table + slot)             \
                                   : zpse_load_u16le(table + slot);            \
        uint32_t r = ent & 0xFFFFu;                                            \
        uint32_t prev = (FILL) == 3 ? (ent >> 16) : 0u;                        \
        if ((FILL) == 3)                                                       \
            zpse_store_u32le(table + slot, (uint32_t)i | (r << 16));           \
        else                                                                   \
            zpse_store_u16le(table + slot, (uint16_t)i);                       \
        uint32_t d = (BIG) ? ((i - r) & 0xFFFFu) : (i - r);                    \
        if (((BIG) && (d == 0u || d > i)) ||                                   \
            zpse_load_u32le(s + i - d) != cur) {                               \
            i += 1u;                                                           \
            continue;                                                          \
        }                                                                      \
        uint32_t end = tl_end(s, n, i, d);                                     \
        if ((FILL) == 3) {                                                     \
            uint32_t alt = prev;                                               \
            uint32_t da = (BIG) ? ((i - alt) & 0xFFFFu) : (i - alt);           \
            if (((BIG) == 0 || (da != 0u && da <= i)) &&                       \
                zpse_load_u32le(s + i - da) == cur) {                          \
                uint32_t other = tl_end(s, n, i, da);                          \
                if (other > end) { d = da; end = other; }                      \
            }                                                                  \
            if (i + 13u <= n && end - i < 32u) {                               \
                uint64_t x1 = zpse_load_u64le(s + i + 1u);                     \
                uint32_t cur1 = (uint32_t)x1;                                  \
                uint32_t qh = TL_HASH(HASHW, x1, BITS, mul, shift);            \
                uint32_t q = (FILL) == 3                                       \
                    ? (zpse_load_u32le(table + (qh << 1)) & 0xFFFFu)           \
                    : zpse_load_u16le(table + qh);                             \
                uint32_t dq = (BIG) ? ((i + 1u - q) & 0xFFFFu) : (i + 1u - q); \
                if (((BIG) == 0 || (dq != 0u && dq <= i + 1u)) &&              \
                    zpse_load_u32le(s + i + 1u - dq) == cur1 &&                \
                    tl_end(s, n, i + 1u, dq) > end + 1u) {                     \
                    ++i;                                                       \
                    continue;                                                  \
                }                                                              \
            }                                                                  \
        }                                                                      \
        while (i > a && i > d && s[i - 1u] == s[i - d - 1u]) {                 \
            --i;                                                               \
        }                                                                      \
        uint32_t ll = i - a, ml = end - i - 4u;                                \
        if (cap - (uint32_t)(p - dst) < ll + 5u + ll / 255u + ml / 255u) {     \
            return 0u;                                                         \
        }                                                                      \
        *p++ = (uint8_t)(((ll < 15u ? ll : 15u) << 4) |                        \
                         (ml < 15u ? ml : 15u));                               \
        if (ll >= 15u) p = tl_ext(p, ll - 15u);                                \
        if (ll <= 8u && cap - (uint32_t)(p - dst) >= 8u)                       \
            memcpy(p, s + a, 8u);                                              \
        else                                                                   \
            memcpy(p, s + a, ll);                                              \
        p += ll;                                                               \
        zpse_store_u16le(p, (uint16_t)d);                                      \
        p += 2u;                                                               \
        if (ml >= 15u) p = tl_ext(p, ml - 15u);                                \
        ++count;                                                               \
        if ((FILL) != 0 && end + 8u <= n) {                                    \
            uint32_t j = ((FILL) >= 2 && end - i < 40u) ? i + 1u : end - 2u;   \
            for (; j + 2u <= end; j += 2u) {                                   \
                uint32_t h0 = TL_HASH(HASHW, zpse_load_u64le(s + j),           \
                                      BITS, mul, shift);                       \
                uint32_t h1 = TL_HASH(HASHW, zpse_load_u64le(s + j + 1u),      \
                                      BITS, mul, shift);                       \
                zpse_store_u16le(table + ((FILL) == 3 ? (h0 << 1) : h0),       \
                                 (uint16_t)j);                                 \
                zpse_store_u16le(table + ((FILL) == 3 ? (h1 << 1) : h1),       \
                                 (uint16_t)(j + 1u));                          \
            }                                                                  \
            for (; j < end; ++j) {                                             \
                uint32_t hj = TL_HASH(HASHW, zpse_load_u64le(s + j), BITS,     \
                                      mul, shift);                             \
                zpse_store_u16le(table + ((FILL) == 3 ? (hj << 1) : hj),       \
                                 (uint16_t)j);                                 \
            }                                                                  \
        }                                                                      \
        a = i = end;                                                           \
    }                                                                          \
    uint32_t tail = n - a;                                                     \
    if (!count || cap - (uint32_t)(p - dst) < tail + 2u + tail / 255u) {       \
        return 0u;                                                             \
    }                                                                          \
    *p++ = (uint8_t)((tail < 15u ? tail : 15u) << 4);                          \
    if (tail >= 15u) p = tl_ext(p, tail - 15u);                                \
    memcpy(p, s + a, tail);                                                    \
    zpse_store_u32le(dst, n);                                                  \
    zpse_store_u32le(dst + 4u, count);                                         \
    return (uint32_t)(p - dst) + tail;                                         \
}

TL_PARSE_DEFINE(tl_parse_base, 15, 0, 0, 5)
TL_PARSE_DEFINE(tl_parse_strong2, 16, 2, 0, 5)
TL_PARSE_DEFINE(tl_parse_strong3, 16, 3, 0, 5)
TL_PARSE_DEFINE(tl_parse_sample, ZPSE_LZ4_SAMPLE_BITS, 0, 0, 5)
TL_PARSE_DEFINE(tl_parse_base_big, 15, 0, 1, 5)
TL_PARSE_DEFINE(tl_parse_tile, 16, 3, 0, 4)
#undef TL_PARSE_DEFINE

/* One literal-only LZ4 block, used when the parser finds no match or when a
 * small input cannot reach the parser loop. The count is one command, the
 * trailing-literal sequence. */
static uint32_t tl_literals(const uint8_t *s, uint32_t n, uint8_t *dst,
                            uint32_t cap)
{
    uint32_t ext = n >= 15u ? 1u + (n - 15u) / 255u : 0u;
    uint64_t need = (uint64_t)ZPSE_LZ4_HDR + 1u + ext + n;
    uint8_t *p = dst + ZPSE_LZ4_HDR;

    if (need > (uint64_t)cap) {
        return 0u;
    }
    *p++ = (uint8_t)((n < 15u ? n : 15u) << 4);
    if (n >= 15u) {
        p = tl_ext(p, n - 15u);
    }
    memcpy(p, s, n);
    zpse_store_u32le(dst, n);
    zpse_store_u32le(dst + 4u, 1u);
    return (uint32_t)need;
}

/* Finish a parser result: fall back to a literal-only block, then record the
 * exact command count the parser stored in the payload header. */
static uint32_t lz4_finish(const uint8_t *in, uint32_t n, uint8_t *dst,
                           uint32_t cap, uint32_t r, uint32_t *cmds_out)
{
    if (r == 0u) {
        r = tl_literals(in, n, dst, cap);
    }
    if (r == 0u) {
        return 0u;
    }
    if (cmds_out != 0) {
        *cmds_out = zpse_load_u32le(dst + 4u);
    }
    return r;
}

/* One parser entry for levels 1-7 (base) and levels 8-9 (base plus the
 * stronger parse, whichever stream is smaller). Blocks above 64 KiB use the
 * big-base parser at every level: the strong parser's staging buffer is
 * 64 KiB, which cannot hold their stronger stream. */
static uint32_t text_lz_encode_level(const uint8_t *s, uint32_t n,
                                     uint8_t *dst, uint32_t cap, uint8_t *t,
                                     unsigned level)
{
    uint32_t base, strong, scap;

    if (cap < 9u) {
        return 0u;
    }
    base = (n <= 65536u) ? tl_parse_base(s, n, dst, cap, t)
                         : tl_parse_base_big(s, n, dst, cap, t);
    if (level < 8u || n > 65536u) {
        return base;
    }
    scap = cap < ZPSE_LZ4_STAGE_BYTES ? cap : ZPSE_LZ4_STAGE_BYTES;
    strong = (level >= 9u ? tl_parse_strong3 : tl_parse_strong2)(
        s, n, t + ZPSE_LZ4_TABLE_BYTES, scap, t);
    if (strong != 0u && (base == 0u || strong < base)) {
        memcpy(dst, t + ZPSE_LZ4_TABLE_BYTES, strong);
        return strong;
    }
    return base;
}

static int lz4_args_ok(const uint8_t *in, uint32_t n, uint8_t *dst,
                       uint32_t cap)
{
    return in != 0 && dst != 0 && n != 0u && cap > ZPSE_LZ4_HDR &&
           n <= (uint32_t)INT32_MAX &&
           cap - ZPSE_LZ4_HDR <= (uint32_t)INT32_MAX;
}

/* The one payload writer: parser first, literal-only block if no match or
 * the parser cannot fit its stream, and zero only when neither fits. */
static uint32_t lz4_encode_payload(const uint8_t *in, uint32_t n,
                                   uint8_t *dst, uint32_t cap,
                                   uint8_t *table, uint32_t *cmds_out)
{
    uint32_t r;

    if (cmds_out != 0) {
        *cmds_out = 0u;
    }
    if (!lz4_args_ok(in, n, dst, cap) || table == 0) {
        return 0u;
    }
    r = (n <= 65536u) ? tl_parse_base(in, n, dst, cap, table)
                      : tl_parse_base_big(in, n, dst, cap, table);
    return lz4_finish(in, n, dst, cap, r, cmds_out);
}

/* The tile-body encoder keeps the vendor default's width-4 hash and the
 * strong parser's backup/lazy pass, which is smaller than the old vendor
 * compressor on the tile bodies the sweep wraps. */
uint32_t zpse_lz4_encode_tile(const uint8_t *in, uint32_t n, uint8_t *dst,
                              uint32_t cap, uint8_t *scratch,
                              uint32_t *cmds_out)
{
    uint32_t r;

    if (cmds_out != 0) {
        *cmds_out = 0u;
    }
    if (!lz4_args_ok(in, n, dst, cap) || scratch == 0) {
        return 0u;
    }
    r = (n <= 65536u) ? tl_parse_tile(in, n, dst, cap, scratch)
                      : tl_parse_base_big(in, n, dst, cap, scratch);
    return lz4_finish(in, n, dst, cap, r, cmds_out);
}

uint32_t zpse_lz4_encode_level(const uint8_t *in, uint32_t n, uint8_t *dst,
                               uint32_t cap, uint8_t *scratch,
                               unsigned level, uint32_t *cmds_out)
{
    uint32_t r;

    if (cmds_out != 0) {
        *cmds_out = 0u;
    }
    if (!lz4_args_ok(in, n, dst, cap) || scratch == 0) {
        return 0u;
    }
    r = text_lz_encode_level(in, n, dst, cap, scratch, level);
    return lz4_finish(in, n, dst, cap, r, cmds_out);
}

uint32_t zpse_lz4_encode(const uint8_t *in, uint32_t n, uint8_t *dst,
                         uint32_t cap)
{
    _Alignas(16) uint8_t table[ZPSE_LZ4_BASE_TABLE_BYTES];

    return lz4_encode_payload(in, n, dst, cap, table, 0);
}

uint32_t zpse_lz4_encode_sample(const uint8_t *in, uint32_t n, uint8_t *dst,
                                uint32_t cap)
{
    _Alignas(16) uint8_t table[ZPSE_LZ4_SAMPLE_TABLE_BYTES];
    uint32_t r;

    if (n > 65536u) {
        return zpse_lz4_encode(in, n, dst, cap);
    }
    if (!lz4_args_ok(in, n, dst, cap)) {
        return 0u;
    }
    r = tl_parse_sample(in, n, dst, cap, table);
    return lz4_finish(in, n, dst, cap, r, 0);
}

static int lz4_decode(const uint8_t *in, uint32_t in_len, uint8_t *out,
                      uint32_t n)
{
    int got;

    if (in == 0 || out == 0 || n == 0u || in_len <= ZPSE_LZ4_HDR ||
        in_len - ZPSE_LZ4_HDR > (uint32_t)INT32_MAX ||
        n > (uint32_t)INT32_MAX) {
        return ZPSE_BAD_LZ;
    }
    if (zpse_load_u32le(in + 4u) == 0u) {
        return ZPSE_BAD_LZ;
    }
    got = LZ4_decompress_safe((const char *)(in + ZPSE_LZ4_HDR),
                              (char *)out, (int)(in_len - ZPSE_LZ4_HDR),
                              (int)n);
    if (got < 0 || (uint32_t)got != n) {
        return ZPSE_BAD_LZ;
    }
    return ZPSE_OK;
}

int zpse_lz4_decode(const uint8_t *in, uint32_t in_len, uint8_t *out,
                    uint32_t n)
{
    return lz4_decode(in, in_len, out, n);
}
