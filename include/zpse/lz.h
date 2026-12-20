#ifndef ZPSE_LZ_H
#define ZPSE_LZ_H

/* Intra-block LZ (block flag ZPSE_B_LZ): the single raw-LZ4 block form.
 *
 * The payload is a raw LZ4 1.10.0 block preceded by two accounting words:
 *
 *   u32 uncompressed_bytes
 *   u32 command_count        number of LZ4 sequences in the block
 *   raw LZ4 block            LZ4_compress_default output
 *
 * LZ4's 2-byte distances give a 64 KiB window by definition, inside the
 * 256 KiB block cap, so nothing here reads across a block boundary.
 * The old fast and hexadecimal selectors are gone: there is one codec and
 * one payload form. See src/lz4block.c. */

#include <stddef.h>
#include <stdint.h>

#define ZPSE_LZ_MIN_MATCH       4u
#define ZPSE_LZ_MAX_MATCH       259u   /* 4 + 255 */
/* LZ4 owns the match search and needs no caller-supplied table. Only the
 * match bounds used by the block-layer screens stay live here; the old
 * table and hash-width sizing constants are legacy and unused. The two
 * hash-bit values below remain only as inert arguments at the old LZ pass
 * call sites (src/block.c), and ZPSE_LZ_LAZY_MAX is inert too: the lazy
 * window went with the old finder, and the block layer casts it to void. */
#define ZPSE_LZ_HASH_BITS       13u
#define ZPSE_LZ_HASH_BITS_WIDE  14u

#define ZPSE_LZ_MIN_CMD         2u

#ifndef ZPSE_LZ_LAZY_MAX
#define ZPSE_LZ_LAZY_MAX        16384u
#endif

/* Minimum payload the block layer budgets for an LZ candidate. */
#define ZPSE_LZ_MIN_PAYLOAD     10u

/* Encode n <= 65536 bytes into dst[0..cap) as [u32 uncompressed][u32 cmds]
 * followed by a raw LZ4 block. Returns the payload length, or 0 when LZ4
 * cannot fit it in cap (a candidate that cannot fit cannot win, so 0 is not
 * an error). */
uint32_t zpse_lz4_encode(const uint8_t *in, uint32_t n, uint8_t *dst,
                         uint32_t cap);

/* Sample encoder: same payload form as zpse_lz4_encode. */
uint32_t zpse_lz4_encode_sample(const uint8_t *in, uint32_t n, uint8_t *dst,
                                uint32_t cap);

/* Decode a payload of in_len bytes into exactly n bytes at out. Returns
 * ZPSE_OK only when the LZ4 block decodes to exactly n bytes; otherwise a
 * negative status. out is only valid on ZPSE_OK. */
int zpse_lz4_decode(const uint8_t *in, uint32_t in_len, uint8_t *out,
                    uint32_t n);

/* Count the sequences in a raw LZ4 block. `payload` points at the first byte
 * of the raw block (i.e. after a payload's [u32 n][u32 cmds] header) and `len`
 * is that raw block's length. The encoder writes a nonzero placeholder in the
 * count word and the block layer calls this lazily, only once a candidate has
 * passed the cheap size gate that is the count's sole consumer, writing the
 * real value back before the stream is committed. */
uint32_t zpse_lz_cmd_count(const uint8_t *payload, uint32_t len);

/* Compatibility aliases for the pre-LZ4 call names, kept for older callers
 * and tests; the block layer itself uses zpse_lz4_* directly. */
#define zpse_lz_encode       zpse_lz4_encode
#define zpse_lz_encode_sample zpse_lz4_encode_sample
#define zpse_lz_decode       zpse_lz4_decode

#endif /* ZPSE_LZ_H */
