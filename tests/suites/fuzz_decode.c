/* libFuzzer decoder target: feeds arbitrary bytes to zpse_decompress_block
 * and zpse_decompress_frame. Unlike the round-trip fuzzer (which only ever
 * sees valid encoder output), this attacks the decoder's error-handling,
 * boundary, and corrupt-stream paths directly. ASan/UBSan catch any memory
 * safety bug; a clean non-zero return (never a crash) is the contract.
 *
 * Built by OSS-Fuzz and locally with:
 *   clang -fsanitize=fuzzer,address,undefined -Iinclude \
 *     tests/suites/fuzz_decode.c src/zpse_unity.c -o fuzz_decode
 *
 * Always returns 0: any input must be cleanly accepted or rejected,
 * never crash. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "zpse/zpse.h"
#include "zpse/f64fast.h"
#include "zpse/rlefast.h"

#define IN_CAP  ZPSE_MAX_BLOCK_SIZE
#define OUT_CAP (ZPSE_MAX_BLOCK_SIZE + ZPSE_BLOCK_HEADER_SIZE + 256)

_Alignas(64) static unsigned char dec_arena[ZPSE_DEC_ARENA_SIZE];
static uint8_t out[OUT_CAP];

/* Try to decode `data` as a block. The decoder must either succeed and
 * produce exactly the bytes it claims, or reject cleanly. Either way,
 * no crash, no memory corruption. */
static void fuzz_decode_block(const uint8_t *data, size_t size)
{
    uint32_t olen = 0u;
    int rc;

    /* Only the first ZPSE_BLOCK_HEADER_SIZE bytes matter as a header; the
     * rest is payload. Feed the whole buffer as compressed data. */
    if (size > IN_CAP) {
        size = IN_CAP;
    }
    rc = zpse_decompress_block(data, (uint32_t)size, out, (uint32_t)sizeof(out),
                               &olen, dec_arena);
    (void)rc;
    (void)olen;
    /* If rc == 0 the block decoded; if rc < 0 it was rejected. Both are
     * acceptable outcomes. The important thing is no crash/UB. */
}

/* Try to decode `data` as a frame. Same contract. */
static void fuzz_decode_frame(const uint8_t *data, size_t size)
{
    size_t olen = 0u;
    int rc;
    static uint8_t fout[OUT_CAP];

    if (size > sizeof(fout)) {
        size = sizeof(fout);
    }
    rc = zpse_decompress_frame(data, size, fout, sizeof(fout), &olen,
                               dec_arena);
    (void)rc;
    (void)olen;
    /* Same contract: accept or reject cleanly, never crash. */
}

/* Deterministic FLAT seeds (sync 0x50B9). Arbitrary fuzz bytes rarely form a
 * valid FLAT header, so these hand-built blocks keep all four codecs and a
 * few corrupt envelopes in every invocation's corpus. */
static void flat_seed(uint8_t *b, uint32_t n, uint8_t codec, uint8_t param,
                      const uint8_t *payload, uint32_t plen)
{
    uint32_t i;

    memset(b, 0, 16u);
    zpse_store_u16le(b + 0, (uint16_t)ZPSE_BLOCK_SYNC_FLAT);
    b[2] = (uint8_t)(ZPSE_B_RESET | ZPSE_B_LAST);
    b[3] = codec;
    b[4] = param;
    b[5] = 0u;
    zpse_store_u16le(b + 6, (uint16_t)n);
    zpse_store_u16le(b + 8, (uint16_t)(16u + plen));
    zpse_store_u32le(b + 10, 0x50u);
    for (i = 0u; i < plen; i++) {
        b[16u + i] = payload[i];
    }
    zpse_store_u16le(b + 14, (uint16_t)(zpse_crc32c(b, 14u) & 0xFFFFu));
}

static void fuzz_flat_seeds(void)
{
    static uint8_t raw[16u + 32u];
    static uint8_t nib[16u + 32u];
    static uint8_t bit[16u + 16u];
    static uint8_t sub[16u + 22u];
    static const uint8_t pal[16] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
        8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u
    };
    uint8_t payload[32];
    uint32_t i;

    for (i = 0u; i < 32u; i++) {
        payload[i] = (uint8_t)(0x40u + i);
    }
    flat_seed(raw, 32u, ZPSE_FLAT_RAW, 0u, payload, 32u);
    /* NIBBLE4 needs only ceil(32/2) = 16 index bytes for n = 32; the palette
     * is 16 bytes. Passing 32 would read 16 bytes past `pal`. */
    flat_seed(nib, 32u, ZPSE_FLAT_NIBBLE4, 15u, pal, 16u);
    flat_seed(bit, 32u, ZPSE_FLAT_BIT2, 3u, pal, 16u);

    memset(payload, 0, sizeof payload);
    payload[0] = 4u;  /* period */
    payload[1] = 1u;  /* keepmask: position 0 of each group is kept */
    for (i = 2u; i < 10u; i++) {
        payload[i] = 0x5Au; /* template */
    }
    for (i = 10u; i < 18u; i++) {
        payload[i] = (uint8_t)(i - 10u); /* one sub byte per group */
    }
    /* [18..22) stays zero: the four pad bytes. */
    flat_seed(sub, 32u, ZPSE_FLAT_SUBLELANE, 0u, payload, 22u);

    fuzz_decode_block(raw, sizeof raw);
    fuzz_decode_block(nib, sizeof nib);
    fuzz_decode_block(bit, sizeof bit);
    fuzz_decode_block(sub, sizeof sub);

    /* Corrupt envelopes: each must be rejected cleanly, never crash. */
    raw[14] ^= 0x01u;                       /* bad CRC16 */
    fuzz_decode_block(raw, sizeof raw);
    nib[3] = 4u;                            /* codec > 3 */
    fuzz_decode_block(nib, sizeof nib);
    bit[2] = 0u;                            /* missing RESET */
    fuzz_decode_block(bit, sizeof bit);
    sub[5] = 1u;                            /* reserved byte */
    fuzz_decode_block(sub, sizeof sub);
    fuzz_decode_block(raw, 15u);            /* truncated header */
    fuzz_decode_block(sub, sizeof sub - 1u); /* truncated payload */
}

/* Deterministic TEXT seeds (sync 0x50BA). Arbitrary fuzz bytes almost never
 * form a valid TEXT header, so these hand-built blocks keep the decoder's
 * 7-bit-packed TEXT path in every invocation's corpus. Each is a legal packed
 * stream: the 16-byte header names n, and the payload is n - n/8 bytes, so
 * the block decodes exactly. */
static void text_seed(uint8_t *b, uint32_t n, uint8_t flags, uint32_t seq,
                      const uint8_t *payload, uint32_t plen)
{
    uint32_t i;

    memset(b, 0, 16u + plen);
    zpse_store_u16le(b + 0, (uint16_t)ZPSE_BLOCK_SYNC_TEXT);
    b[2] = flags;
    b[3] = 0u; b[4] = 0u; b[5] = 0u; /* reserved */
    zpse_store_u16le(b + 6, (uint16_t)n);
    zpse_store_u16le(b + 8, (uint16_t)(16u + plen));
    zpse_store_u32le(b + 10, seq);
    for (i = 0u; i < plen; i++) {
        b[16u + i] = payload[i];
    }
    zpse_store_u16le(b + 14, (uint16_t)(zpse_crc32c(b, 14u) & 0xFFFFu));
}

static void fuzz_text_seeds(void)
{
    static uint8_t t0[16u + 7u];   /* n=8:  8  - 8/8  = 7 packed bytes */
    static uint8_t t1[16u + 14u];  /* n=16: 16 - 16/8 = 14 */
    static uint8_t t2[16u + 28u];  /* n=32: 32 - 32/8 = 28 */
    uint8_t payload[32];
    uint32_t i;

    /* Three valid 7-bit packed streams of increasing size. Every bit pattern
     * is legal payload, so these vary while keeping the exact packed length
     * the decoder requires (n - n/8). */
    for (i = 0u; i < 8u; i++) {
        payload[i] = (uint8_t)(0x41u + i);
    }
    text_seed(t0, 8u, (uint8_t)(ZPSE_B_RESET | ZPSE_B_LAST), 11u, payload, 7u);

    for (i = 0u; i < 16u; i++) {
        payload[i] = (uint8_t)(0x61u + (i & 7u));
    }
    text_seed(t1, 16u, (uint8_t)(ZPSE_B_RESET | ZPSE_B_LAST), 12u, payload, 14u);

    for (i = 0u; i < 32u; i++) {
        payload[i] = (uint8_t)(0x20u + (i % 5u));
    }
    text_seed(t2, 32u, (uint8_t)(ZPSE_B_RESET | ZPSE_B_LAST), 13u, payload, 28u);

    fuzz_decode_block(t0, sizeof t0);
    fuzz_decode_block(t1, sizeof t1);
    fuzz_decode_block(t2, sizeof t2);

    /* Corrupt TEXT streams: every payload bit pattern is legal under the
     * 7-bit pack, so malformed means a bad header CRC, a truncated header,
     * or a payload shorter than the header's compressed-size claim. Each
     * must be rejected cleanly, never crash. */
    fuzz_decode_block(t0, sizeof t0 - 1u); /* payload short of c_text */
    t1[14] ^= 0x01u;                       /* CRC16 low byte */
    fuzz_decode_block(t1, sizeof t1);
    t2[15] ^= 0xFFu;                       /* CRC16 high byte */
    fuzz_decode_block(t2, sizeof t2);
    fuzz_decode_block(t2, 15u);            /* truncated TEXT header */
}

/* Deterministic DPCM1 whole-frame seeds ("DCM1"). Arbitrary fuzz bytes almost
 * never carry this magic, so these hand-built frames keep the valid decode
 * path and the hostile-field checks in every invocation's corpus. Layout:
 * 16-byte header, verbatim prefix, ns-1 signed delta bytes, then 6 bytes per
 * escape (u32 delta index, i16 true delta); n = 2*ns + prefix_len. */
static uint32_t dpcm1_seed(uint8_t *b, uint32_t ns, uint16_t first,
                           const uint8_t *deltas,
                           const uint8_t *prefix, uint32_t plen,
                           const uint8_t *esctab, uint32_t ne)
{
    uint32_t nd = ns - 1u;
    uint32_t n = 2u * ns + plen;
    uint32_t i;

    memset(b, 0, 16u + plen + nd + 6u * ne);
    b[0] = 'D'; b[1] = 'C'; b[2] = 'M'; b[3] = '1';
    zpse_store_u32le(b + 4u, n);
    zpse_store_u16le(b + 8u, first);
    zpse_store_u16le(b + 10u, (uint16_t)plen);
    zpse_store_u32le(b + 12u, ne);
    for (i = 0u; i < plen; i++) b[16u + i] = prefix[i];
    for (i = 0u; i < nd; i++) b[16u + plen + i] = deltas[i];
    for (i = 0u; i < 6u * ne; i++) b[16u + plen + nd + i] = esctab[i];
    return 16u + plen + nd + 6u * ne;
}

static void fuzz_dpcm1_seeds(void)
{
    static uint8_t d0[32u];                       /* n=8, no prefix/escape */
    static uint8_t d1[48u];                       /* prefix + one escape */
    static uint8_t d2[48u];                       /* two escapes */
    static uint8_t deltas[8u];
    static uint8_t prefix[4u] = { 0xDEu, 0xADu, 0xBEu, 0xEFu };
    uint8_t esc[12u];
    uint32_t len0, len1, len2, i;

    for (i = 0u; i < 8u; i++) deltas[i] = 20u;

    /* Valid small frame: 4 samples, 3 delta bytes, no prefix. */
    len0 = dpcm1_seed(d0, 4u, 0x1234u, deltas, 0, 0u, 0, 0u);
    fuzz_decode_frame(d0, len0);

    /* Valid edge frame: verbatim prefix and an out-of-byte-range delta carried
     * in the escape table, with a zero placeholder in the delta bytes. */
    deltas[2] = 0u;
    zpse_store_u32le(esc, 2u);
    zpse_store_u16le(esc + 4u, (uint16_t)1000u);
    len1 = dpcm1_seed(d1, 4u, 0x1234u, deltas, prefix, 4u, esc, 1u);
    fuzz_decode_frame(d1, len1);

    /* Two escapes, for the strictly-increasing position check. */
    deltas[0] = 0u;
    deltas[1] = 0u;
    zpse_store_u32le(esc, 0u);
    zpse_store_u16le(esc + 4u, (uint16_t)500u);
    zpse_store_u32le(esc + 6u, 1u);
    zpse_store_u16le(esc + 10u, (uint16_t)600u);
    len2 = dpcm1_seed(d2, 4u, 0x1234u, deltas, 0, 0u, esc, 2u);
    fuzz_decode_frame(d2, len2);

    /* Corrupt variants: each must be rejected cleanly, never crash. */
    fuzz_decode_frame(d0, 4u);                    /* magic only */
    fuzz_decode_frame(d0, 15u);                   /* short header */
    fuzz_decode_frame(d0, len0 - 1u);             /* exact need one short */
    fuzz_decode_frame(d0, len0 + 1u);             /* exact need one long */
    d0[0] = 'X';
    fuzz_decode_frame(d0, len0);                  /* wrong magic */
    d0[0] = 'D';
    zpse_store_u32le(d0 + 4u, 9u);
    fuzz_decode_frame(d0, len0);                  /* bad original length */
    zpse_store_u32le(d0 + 4u, 7u);
    fuzz_decode_frame(d0, len0);                  /* odd n */
    zpse_store_u32le(d0 + 4u, 8u);
    zpse_store_u16le(d0 + 10u, 1u);
    fuzz_decode_frame(d0, len0);                  /* odd prefix */
    zpse_store_u16le(d0 + 10u, 8u);
    fuzz_decode_frame(d0, len0);                  /* prefix past n-2 */
    zpse_store_u16le(d0 + 10u, 0u);
    zpse_store_u32le(d0 + 12u, 4u);
    fuzz_decode_frame(d0, len0);                  /* ne > ns-1 */
    zpse_store_u32le(d0 + 12u, 0u);

    zpse_store_u32le(d1 + 23u, 3u);               /* escape pos == ns-1 */
    fuzz_decode_frame(d1, len1);
    zpse_store_u32le(d2 + 19u, 1u);               /* duplicate position */
    fuzz_decode_frame(d2, len2);
}

/* Deterministic MRD1 whole-frame seeds. Arbitrary fuzz bytes almost never
 * carry this magic, so these hand-built frames keep the valid decode path and
 * the hostile-field checks in every invocation's corpus. Layout: a 24-byte
 * header, verbatim prefix, a control stream (0x80 + u16 marks a zero run),
 * then 6 bytes per escape (u32 delta index, i16 true delta). */
static uint32_t mrd_seed(uint8_t *b, uint32_t n, uint16_t first,
                         const uint8_t *pre, uint32_t plen,
                         const uint8_t *cs, uint32_t coff,
                         const uint8_t *esctab, uint32_t ne,
                         uint32_t nruns)
{
    uint32_t i;

    memset(b, 0, 24u + plen + coff + 6u * ne);
    b[0] = 'M'; b[1] = 'R'; b[2] = 'D'; b[3] = '1';
    zpse_store_u32le(b + 4u, n);
    zpse_store_u16le(b + 8u, first);
    zpse_store_u16le(b + 10u, (uint16_t)plen);
    zpse_store_u32le(b + 12u, ne);
    zpse_store_u32le(b + 16u, coff);
    zpse_store_u32le(b + 20u, nruns);
    for (i = 0u; i < plen; i++) b[24u + i] = pre[i];
    for (i = 0u; i < coff; i++) b[24u + plen + i] = cs[i];
    for (i = 0u; i < 6u * ne; i++) b[24u + plen + coff + i] = esctab[i];
    return 24u + plen + coff + 6u * ne;
}

static void fuzz_mrd_seeds(void)
{
    static uint8_t m0[64u];   /* n=32: 15 literal deltas */
    static uint8_t m1[64u];   /* n=64: one RLE run of 31 */
    static uint8_t m2[80u];   /* n=36: prefix + one escape */
    static uint8_t deltas[32u];
    static uint8_t prefix[4u] = { 0xDEu, 0xADu, 0xBEu, 0xEFu };
    uint8_t esc[12u];
    uint32_t len0, len1, len2, i;

    for (i = 0u; i < 15u; i++) deltas[i] = 10u;
    len0 = mrd_seed(m0, 32u, 0x1234u, 0, 0u, deltas, 15u, 0, 0u, 0u);
    fuzz_decode_frame(m0, len0);

    deltas[0] = 0x80u; deltas[1] = 31u; deltas[2] = 0u;
    len1 = mrd_seed(m1, 64u, 0x1234u, 0, 0u, deltas, 3u, 0, 0u, 1u);
    fuzz_decode_frame(m1, len1);

    for (i = 0u; i < 15u; i++) deltas[i] = 10u;
    deltas[5] = 0u; /* escape placeholder */
    zpse_store_u32le(esc, 5u);
    zpse_store_u16le(esc + 4u, 1000u);
    len2 = mrd_seed(m2, 36u, 0x1234u, prefix, 4u, deltas, 15u, esc, 1u, 0u);
    fuzz_decode_frame(m2, len2);

    /* Corrupt variants: each must be rejected cleanly, never crash. */
    fuzz_decode_frame(m0, 4u);                  /* magic only */
    fuzz_decode_frame(m0, 15u);                 /* short header */
    fuzz_decode_frame(m0, len0 - 1u);           /* exact need one short */
    fuzz_decode_frame(m0, len0 + 1u);           /* exact need one long */
    m0[0] = 'X';
    fuzz_decode_frame(m0, len0);                /* wrong magic */
    m0[0] = 'M';
    zpse_store_u32le(m0 + 4u, 31u);
    fuzz_decode_frame(m0, len0);                /* odd n */
    zpse_store_u32le(m0 + 4u, 32u);
    m1[25] = 0xFFu; m1[26] = 0xFFu;
    fuzz_decode_frame(m1, len1);                /* RLE run past n */
    zpse_store_u32le(m2 + 43u, 99999u);         /* escape pos out of range */
    fuzz_decode_frame(m2, len2);

    /* Deterministic reproductions of the two literal-path overflow shapes:
     * (1) coff > ns-1 (n=4 names 100 deltas), and (2) a legal coff where an
     * RLE token leaves didx close to ns-1 and eight literal bytes form one
     * 8-lane store past the final sample. Both must be rejected cleanly. */
    {
        static uint8_t m3[128u];
        static uint8_t m4[64u];
        static uint8_t big[100u];
        uint8_t mix[11u];
        uint32_t len3, len4, j;

        for (j = 0u; j < 100u; j++) big[j] = 1u;
        len3 = mrd_seed(m3, 4u, 1000u, 0, 0u, big, 100u, 0, 0u, 0u);
        fuzz_decode_frame(m3, len3);

        mix[0] = 0x80u; mix[1] = 16u; mix[2] = 0u;
        for (j = 3u; j < 11u; j++) mix[j] = 1u;
        len4 = mrd_seed(m4, 40u, 1000u, 0, 0u, mix, 11u, 0, 0u, 1u);
        fuzz_decode_frame(m4, len4);
    }
}

/* Deterministic RLE1 whole-frame seeds ("RLE1"). Header: magic, n, CRC32C
 * over bytes [0..8); then (value, run-1) pairs where 255 continues the run. */
static uint32_t rle1_seed(uint8_t *b, uint32_t n, const uint8_t *pairs,
                          uint32_t plen)
{
    uint32_t i;

    b[0] = 'R'; b[1] = 'L'; b[2] = 'E'; b[3] = '1';
    zpse_store_u32le(b + 4u, n);
    for (i = 0u; i < plen; i++) {
        b[ZPSE_RLEFAST_HEADER_SIZE + i] = pairs[i];
    }
    zpse_store_u32le(b + 8u, zpse_crc32c(b, 8u));
    return ZPSE_RLEFAST_HEADER_SIZE + plen;
}

static void fuzz_rle1_seeds(void)
{
    static uint8_t s0[32u], s1[32u], s2[32u], s3[32u], s4[32u];
    static const uint8_t p0[4] = { 0x41u, 3u, 0x42u, 0u };   /* 5 bytes */
    static const uint8_t p1[4] = { 0x7Au, 255u, 0x7Au, 3u }; /* 259 */
    static const uint8_t p2[4] = { 0x43u, 0u, 0x44u, 0u };   /* trailing */
    static const uint8_t p3[4] = { 0x41u, 255u, 0x42u, 0u }; /* mismatch */
    uint32_t l0, l1, l2, l3, l4;

    l0 = rle1_seed(s0, 5u, p0, 4u);
    fuzz_decode_frame(s0, l0);
    l1 = rle1_seed(s1, 259u, p1, 4u);
    fuzz_decode_frame(s1, l1);
    l2 = rle1_seed(s2, 1u, p2, 4u);
    fuzz_decode_frame(s2, l2);                   /* payload byte left over */
    l3 = rle1_seed(s3, 256u, p3, 4u);
    fuzz_decode_frame(s3, l3);                   /* continuation value differs */
    l4 = rle1_seed(s4, 0u, p0, 0u);
    fuzz_decode_frame(s4, l4);                   /* empty valid stream */

    /* Hostile lengths, CRC and truncation. */
    s0[8] ^= 1u;
    fuzz_decode_frame(s0, l0);
    s0[8] ^= 1u;
    fuzz_decode_frame(s0, 4u);
    fuzz_decode_frame(s0, ZPSE_RLEFAST_HEADER_SIZE - 1u);
    fuzz_decode_frame(s0, l0 - 1u);
    l0 = rle1_seed(s0, 3u, p0, 4u);              /* run past n */
    fuzz_decode_frame(s0, l0);
    l0 = rle1_seed(s0, 6u, p0, 4u);              /* stream ends mid-run */
    fuzz_decode_frame(s0, l0);
    zpse_store_u32le(s0 + 4u, 6u);               /* n disagrees with CRC */
    fuzz_decode_frame(s0, l0);
}

/* Deterministic ZRPK whole-frame seeds. Header: magic, version 1, width,
 * flags (bit0 = 16-byte map), n u64, payload_len, distinct, CRC-32/IEEE over
 * [0..24) plus the map, then the map and payload. */
static uint32_t fz_crc32_ieee(uint32_t crc, const uint8_t *p, size_t n)
{
    size_t i;
    unsigned k;

    for (i = 0u; i < n; i++) {
        crc ^= p[i];
        for (k = 0u; k < 8u; k++) {
            crc = (crc >> 1) ^
                  ((crc & 1u) ? UINT32_C(0xEDB88320) : 0u);
        }
    }
    return crc;
}

static uint32_t zrpk_seed(uint8_t *b, unsigned w, uint32_t distinct,
                          uint64_t n, const uint8_t *map, uint32_t map_len,
                          const uint8_t *pay, uint32_t plen)
{
    size_t payload_off = 28u + (size_t)map_len;
    uint32_t crc, i;

    memset(b, 0, payload_off);
    b[0] = 'Z'; b[1] = 'R'; b[2] = 'P'; b[3] = 'K';
    b[4] = 1u;
    b[5] = (uint8_t)w;
    zpse_store_u16le(b + 6u, (uint16_t)(w <= 4u ? 1u : 0u));
    zpse_store_u64le(b + 8u, n);
    zpse_store_u32le(b + 16u, plen);
    zpse_store_u32le(b + 20u, distinct);
    for (i = 0u; i < map_len; i++) b[28u + i] = map[i];
    for (i = 0u; i < plen; i++) b[payload_off + i] = pay[i];
    crc = UINT32_C(0xFFFFFFFF);
    crc = fz_crc32_ieee(crc, b, 24u);
    crc = fz_crc32_ieee(crc, b + 28u, (size_t)map_len);
    zpse_store_u32le(b + 24u, ~crc);
    return (uint32_t)(payload_off + (size_t)plen);
}

static void fuzz_zrpk_seeds(void)
{
    static uint8_t s[256u];
    static uint8_t map16[16u];
    static uint8_t map128[128u];
    static const uint8_t p1[2] = { 0u, 0u };
    static const uint8_t p7[7] = { 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    static const uint8_t p2[2] = { 0xAAu, 0xAAu };
    uint32_t len, i;

    memset(map16, 0, sizeof map16);
    map16[0] = 'A';
    map16[1] = 'B';
    memset(map128, 0, sizeof map128);
    for (i = 0u; i < 128u; i++) map128[i] = (uint8_t)i;

    len = zrpk_seed(s, 1u, 1u, 5u, map16, sizeof map16, p1, 1u);
    fuzz_decode_frame(s, len);                    /* tail group */
    len = zrpk_seed(s, 1u, 1u, 16u, map16, sizeof map16, p1, 2u);
    fuzz_decode_frame(s, len);                    /* two full groups */
    len = zrpk_seed(s, 2u, 2u, 8u, map16, sizeof map16, p2, 2u);
    fuzz_decode_frame(s, len);                    /* dynamic map */
    len = zrpk_seed(s, 7u, 128u, 8u, map128, sizeof map128, p7, 7u);
    fuzz_decode_frame(s, len);                    /* w=7 identity path */
    s[156u] ^= 0x5Au;
    fuzz_decode_frame(s, len);                    /* any payload bits legal */
    s[156u] ^= 0x5Au;
    len = zrpk_seed(s, 1u, 0u, 0u, map16, sizeof map16, p1, 0u);
    fuzz_decode_frame(s, len);                    /* empty valid frame */

    /* Hostile header fields and truncation. */
    len = zrpk_seed(s, 1u, 1u, 5u, map16, sizeof map16, p1, 1u);
    s[24] ^= 1u;
    fuzz_decode_frame(s, len);
    s[24] ^= 1u;
    fuzz_decode_frame(s, len - 1u);
    fuzz_decode_frame(s, 43u);
    s[4] = 2u;
    fuzz_decode_frame(s, len);
    s[4] = 1u;
    s[5] = 8u;
    fuzz_decode_frame(s, len);
    s[5] = 1u;
    zpse_store_u16le(s + 6u, 0u);                 /* map16 flag off for w=1 */
    fuzz_decode_frame(s, len);
    zpse_store_u16le(s + 6u, 1u);
    zpse_store_u32le(s + 16u, 0u);                /* payload_len wrong */
    fuzz_decode_frame(s, len);
    zpse_store_u64le(s + 8u, UINT64_MAX);         /* n past output cap */
    fuzz_decode_frame(s, len);
}

/* Deterministic F64F whole-frame seeds. Header: magic, version, flags, two
 * reserved zero bytes, n, transform id, payload_len, CRC32C over [0..20) plus
 * the payload, then payload. */
static uint32_t f64_seed(uint8_t *b, uint8_t flags, uint32_t tid,
                         uint32_t n, const uint8_t *pay, uint32_t plen)
{
    uint32_t crc, i;

    memset(b, 0, (size_t)ZPSE_F64FAST_HEADER_SIZE);
    zpse_store_u32le(b, ZPSE_F64FAST_MAGIC);
    b[4] = ZPSE_F64FAST_VERSION;
    b[5] = flags;
    zpse_store_u32le(b + 8u, n);
    zpse_store_u32le(b + 12u, tid);
    zpse_store_u32le(b + 16u, plen);
    for (i = 0u; i < plen; i++) b[ZPSE_F64FAST_HEADER_SIZE + i] = pay[i];
    crc = zpse_crc32c_init();
    crc = zpse_crc32c_update(crc, b, 20u);
    crc = zpse_crc32c_update(crc, b + ZPSE_F64FAST_HEADER_SIZE, plen);
    zpse_store_u32le(b + 20u, zpse_crc32c_finish(crc));
    return ZPSE_F64FAST_HEADER_SIZE + plen;
}

static void fuzz_f64fast_seeds(void)
{
    static uint8_t s[2048u];
    static uint8_t pay[8u] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    static uint8_t inner[2048u];
    _Alignas(64) static unsigned char enc_arena[ZPSE_ENC_ARENA_SIZE];
    static uint32_t ilen;
    static int ready;
    uint32_t len;

    len = f64_seed(s, ZPSE_F64FAST_FLAG_RAW, ZPSE_F64FAST_TID_RAW,
                   8u, pay, 8u);
    fuzz_decode_frame(s, len);

    /* RAW envelope rejections. */
    s[20] ^= 1u;
    fuzz_decode_frame(s, len);
    s[20] ^= 1u;
    fuzz_decode_frame(s, ZPSE_F64FAST_HEADER_SIZE - 1u);
    fuzz_decode_frame(s, len - 1u);
    s[4] = 2u;
    fuzz_decode_frame(s, len);
    s[4] = ZPSE_F64FAST_VERSION;
    s[5] = (uint8_t)(ZPSE_F64FAST_FLAG_RAW | ZPSE_F64FAST_FLAG_PINNED);
    fuzz_decode_frame(s, len);
    s[5] = ZPSE_F64FAST_FLAG_RAW;
    s[6] = 1u;
    fuzz_decode_frame(s, len);
    s[6] = 0u;
    len = f64_seed(s, ZPSE_F64FAST_FLAG_RAW, ZPSE_F64FAST_TID_RAW,
                   7u, pay, 8u);
    fuzz_decode_frame(s, len);                    /* n % 8 != 0 */
    len = f64_seed(s, ZPSE_F64FAST_FLAG_RAW, ZPSE_F64FAST_TID_PINNED,
                   8u, pay, 8u);
    fuzz_decode_frame(s, len);                    /* raw tid != 0 */
    len = f64_seed(s, ZPSE_F64FAST_FLAG_RAW, ZPSE_F64FAST_TID_RAW,
                   8u, pay, 7u);
    fuzz_decode_frame(s, len);                    /* raw plen != n */
    len = f64_seed(s, ZPSE_F64FAST_FLAG_RAW, ZPSE_F64FAST_TID_RAW,
                   0u, pay, 0u);
    fuzz_decode_frame(s, len);                    /* zero-length shape */
    len = f64_seed(s, ZPSE_F64FAST_FLAG_PINNED, ZPSE_F64FAST_TID_PINNED,
                   8u, pay, 8u);
    fuzz_decode_frame(s, len);                    /* inner payload not PSE1 */

    /* A real pinned envelope around a small PSE1 frame, built once so every
     * fuzz input also exercises the accepted pinned decode path. */
    if (!ready) {
        uint8_t raw[64u];
        size_t got = 0u;
        uint32_t i;

        for (i = 0u; i < 64u; i++) raw[i] = (uint8_t)(i * 7u + 3u);
        if (zpse_compress_frame(raw, sizeof raw, inner, sizeof inner, &got,
                                (uint32_t)sizeof raw, enc_arena) == ZPSE_OK &&
            got > 0u && got <= sizeof inner) {
            ilen = (uint32_t)got;
        }
        ready = 1;
    }
    if (ilen != 0u) {
        len = f64_seed(s, ZPSE_F64FAST_FLAG_PINNED,
                       ZPSE_F64FAST_TID_PINNED, 64u, inner, ilen);
        fuzz_decode_frame(s, len);
        fuzz_decode_frame(s, len - 1u);
        /* Outer CRC valid, inner PSE1 payload corrupt. */
        s[ZPSE_F64FAST_HEADER_SIZE + ilen - 1u] ^= 0x01u;
        {
            uint32_t crc = zpse_crc32c_init();
            crc = zpse_crc32c_update(crc, s, 20u);
            crc = zpse_crc32c_update(crc, s + ZPSE_F64FAST_HEADER_SIZE,
                                     ilen);
            zpse_store_u32le(s + 20u, zpse_crc32c_finish(crc));
        }
        fuzz_decode_frame(s, len);
    }
}

/* Deterministic FLAT7 whole-frame seeds. Header: magic, version 1.0, flags,
 * total n u64, nregions 1, one region {offset, packed_len, out_len, type,
 * reserved[3]}, CRC32C over [0..36), then payload. */
static uint32_t flat7_seed(uint8_t *b, uint32_t n, uint8_t type,
                           uint32_t packed_len, const uint8_t *pay,
                           uint32_t plen)
{
    uint32_t i;

    memset(b, 0, 40u);
    zpse_store_u32le(b, ZPSE_FLAT7_MAGIC);
    b[4] = (uint8_t)ZPSE_FLAT7_VER_MAJOR;
    b[5] = (uint8_t)ZPSE_FLAT7_VER_MINOR;
    zpse_store_u64le(b + 8u, (uint64_t)n);
    zpse_store_u32le(b + 16u, 1u);
    zpse_store_u32le(b + 20u, 0u);
    zpse_store_u32le(b + 24u, packed_len);
    zpse_store_u32le(b + 28u, n);
    b[32] = type;
    for (i = 0u; i < plen; i++) b[40u + i] = pay[i];
    zpse_store_u32le(b + 36u, zpse_crc32c(b, 36u));
    return 40u + plen;
}

static void flat7_fix_crc(uint8_t *b)
{
    zpse_store_u32le(b + 36u, zpse_crc32c(b, 36u));
}

static void fuzz_flat7_seeds(void)
{
    static uint8_t a8[64u], r8[64u], a13[64u];
    static uint8_t p7[7u] = { 0x41u, 0x42u, 0x43u, 0x44u,
                              0x45u, 0x46u, 0x47u };
    static uint8_t p8[8u] = { 0x11u, 0x22u, 0x33u, 0x44u,
                              0x55u, 0x66u, 0x77u, 0x08u };
    static uint8_t p12[12u];
    uint32_t l8, l13, i;

    for (i = 0u; i < 12u; i++) p12[i] = (uint8_t)(0x30u + i);
    l8 = flat7_seed(a8, 8u, ZPSE_FLAT7_REGION_ASCII7, 7u, p7, 7u);
    fuzz_decode_frame(a8, l8);
    l13 = flat7_seed(a13, 13u, ZPSE_FLAT7_REGION_ASCII7, 12u, p12, 12u);
    fuzz_decode_frame(a13, l13);
    flat7_seed(r8, 8u, ZPSE_FLAT7_REGION_RAW, 8u, p8, 8u);
    fuzz_decode_frame(r8, 48u);

    /* Hostile header fields (with the header CRC repaired where needed) and
     * truncated payloads. */
    a8[36] ^= 1u;
    fuzz_decode_frame(a8, l8);
    a8[36] ^= 1u;
    fuzz_decode_frame(a8, l8 - 1u);
    fuzz_decode_frame(a8, 39u);
    a8[4] = 2u;
    fuzz_decode_frame(a8, l8);
    a8[4] = (uint8_t)ZPSE_FLAT7_VER_MAJOR;
    a8[6] = 1u;
    fuzz_decode_frame(a8, l8);
    a8[6] = 0u;
    zpse_store_u32le(a8 + 16u, 0u);
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
    zpse_store_u32le(a8 + 16u, 1u);
    zpse_store_u32le(a8 + 20u, 4u);
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
    zpse_store_u32le(a8 + 20u, 0u);
    a8[32] = 2u;
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
    a8[32] = (uint8_t)ZPSE_FLAT7_REGION_ASCII7;
    a8[33] = 1u;
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
    a8[33] = 0u;
    zpse_store_u32le(a8 + 28u, 9u);
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
    zpse_store_u32le(a8 + 28u, 8u);
    zpse_store_u32le(a8 + 24u, 8u);
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
    zpse_store_u32le(a8 + 24u, 7u);
    zpse_store_u64le(a8 + 8u, UINT64_MAX);
    flat7_fix_crc(a8);
    fuzz_decode_frame(a8, l8);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    /* Split the input: first half as a block, second half as a frame,
     * so both decoders get exercised from every fuzz input. */
    size_t half = size / 2u;

    fuzz_flat_seeds();
    fuzz_text_seeds();
    fuzz_dpcm1_seeds();
    fuzz_mrd_seeds();
    fuzz_rle1_seeds();
    fuzz_zrpk_seeds();
    fuzz_f64fast_seeds();
    fuzz_flat7_seeds();

    fuzz_decode_block(data, size);
    if (half > 0u) {
        fuzz_decode_frame(data + half, size - half);
    }

    return 0;
}
