#ifndef ZPSE_LZ_H
#define ZPSE_LZ_H

/* Intra-block LZ (block flag ZPSE_B_LZ): the single raw-LZ4 block form.
 *
 * The payload is a raw LZ4 1.10.0 block preceded by two accounting words:
 *
 *   u32 uncompressed_bytes
 *   u32 command_count        exact number of LZ4 sequences in the block
 *   raw LZ4 block            output of the tuned parser in src/lz4block.c
 *
 * LZ4's 2-byte distances give a 64 KiB window by definition, which matches
 * the default block size, so nothing here reads across a block boundary.
 * The old fast and hexadecimal selectors are gone: there is one parser, one
 * payload form and one vendor decoder. See src/lz4block.c. */

#include <stddef.h>
#include <stdint.h>

#define ZPSE_LZ_MIN_MATCH       4u
#define ZPSE_LZ_MAX_MATCH       259u   /* 4 + 255 */
#define ZPSE_LZ_MIN_CMD         2u

/* Minimum payload the block layer budgets for an LZ candidate. */
#define ZPSE_LZ_MIN_PAYLOAD     10u

/* Encode n bytes into dst[0..cap) as [u32 uncompressed][u32 cmds] followed
 * by a raw LZ4 block. `in` and `dst` must not overlap. Returns the payload
 * length, or 0 when neither a parsed stream nor a literal-only stream fits in
 * cap (a candidate that cannot fit cannot win, so 0 is not an error). */
uint32_t zpse_lz4_encode(const uint8_t *in, uint32_t n, uint8_t *dst,
                         uint32_t cap);

/* Sample encoder: same payload form as zpse_lz4_encode, with a smaller
 * hash table for the 512-byte and 1 KiB screening samples. */
uint32_t zpse_lz4_encode_sample(const uint8_t *in, uint32_t n, uint8_t *dst,
                                uint32_t cap);

/* Decode a payload of in_len bytes into exactly n bytes at out. Returns
 * ZPSE_OK only when the LZ4 block decodes to exactly n bytes; otherwise a
 * negative status. out is only valid on ZPSE_OK. */
int zpse_lz4_decode(const uint8_t *in, uint32_t in_len, uint8_t *out,
                    uint32_t n);

/* Count the sequences in a raw LZ4 block. `payload` points at the first byte
 * of the raw block (i.e. after a payload's [u32 n][u32 cmds] header) and `len`
 * is that raw block's length. The encoder writes the exact count in the count
 * word; the block layer only walks the stream as a fallback when a caller
 * carries an unknown count. */
uint32_t zpse_lz_cmd_count(const uint8_t *payload, uint32_t len);


#endif /* ZPSE_LZ_H */
