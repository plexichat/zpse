#ifndef ZPSE_BLOCK_INTERNAL_H
#define ZPSE_BLOCK_INTERNAL_H

#include <stdint.h>

#include "zpse/arena.h"
#include "zpse/types.h"

/* The arena's physical staging regions grew to 320 KiB so 256 KiB blocks fit.
 * A 64 KiB block must still be priced against the ORIGINAL 64 KiB budget:
 * cap-dependent decisions (which LZ candidate is kept, whether a trial result
 * fits the best buffer) would otherwise change the published 64 KiB stream.
 * Larger blocks use the full physical region. */
static inline uint32_t blk_budget(uint32_t n, uint32_t physical)
{
    return n <= 65536u ? UINT32_C(65536) : physical;
}

/* Tiles the decision probe prices per plane of a SINGLE-segment candidate
 * (see the sweep decision in zpse_block_encode): paid once per candidate
 * against a full trial's 256 tiles. Four is measured against sixteen: the
 * 768-case clen corpus came out byte-identical either way, the 2,718-case
 * fuzz corpus came out 34,174 bytes SMALLER at four (a coarse estimate ties
 * more often, and a tie goes to the earlier candidate -- the identity, which
 * is the better prior on the mixed blocks where the sample is noisiest), and
 * it took 22 us off a 64 KiB block's encode that the probe was spending to
 * price candidates it then rejected.
 *
 * A candidate with more than one plane is priced one tile per plane instead,
 * whatever this says: the planes of a transpose are not interchangeable, so
 * there is no fewer-planes estimate of it that is not biased (see
 * zpse_block_exact_sum). */
#ifndef ZPSE_DECIDE_TILES
#define ZPSE_DECIDE_TILES 4u
#endif

/* LZ screen parameters. The LZ decision uses ZPSE_LZ_MIN_BPC at every
 * level because raw LZ4 writes the same stream at every effort level. */
#define ZPSE_LZ4_SCREEN_NUM 18u
#define ZPSE_LZ4_SCREEN_SAMPLES 2u

/* ---- The LZ4 form's decode bill, one global acceleration factor ---- *
 *
 * An LZ4 stream decodes at the speed of its own command loop, so its rate
 * follows the average run length between sequences. The form is taken when
 * its commands average at least ZPSE_LZ_BPC_CROSS / ZPSE_LZ_ACCEL output
 * bytes. Every level shares this one bill. */
#ifndef ZPSE_LZ_BPC_CROSS
#define ZPSE_LZ_BPC_CROSS 96u
#endif
#define ZPSE_LZ_ACCEL 16u
#define ZPSE_LZ_MIN_BPC (ZPSE_LZ_BPC_CROSS / ZPSE_LZ_ACCEL)

/* The smallest win that pays for the LZ form's slower decode. A stream one
 * byte smaller is not worth trading a 12 GB/s decoder for a command loop,
 * and the rule is deliberately coarse: the LZ form's own size is estimated
 * well (the sweep compares real totals), the win test only has to stop the
 * one-byte "wins", which are noise on the sampling and cost 20x the decode.
 * 1/32 is the same margin the candidate sweep keeps. */
#ifndef ZPSE_LZ_MIN_WIN_DIV
#define ZPSE_LZ_MIN_WIN_DIV 32u
#endif

/* Shared between block.c and lzplan.c. */
void zpse_block_fill_header(ZpseBlockHeader *h, uint8_t flags,
                            uint32_t n, uint32_t c, uint8_t tid,
                            uint8_t sc, uint16_t meta_len,
                            uint32_t seq, uint32_t decoded_crc);
uint32_t zpse_block_proxy_exact(ZpseEncoder *e, const uint8_t *in,
                                uint32_t n, uint32_t blk_n,
                                uint8_t tid, uint8_t sc,
                                const uint8_t *meta_bytes,
                                uint16_t meta_len, unsigned tiles,
                                uint32_t limit, int every_plane,
                                int *prefix_ok);

/* LZ candidate screening and trial stream writer (src/lzplan.c). */
int zpse_block_lz_screen(ZpseEncoder *e, const uint8_t *in, uint32_t n,
                         uint8_t tid, uint8_t sc, const uint8_t *mb,
                         uint16_t meta_len, uint32_t speed,
                         int have_best, uint32_t best_total,
                         uint32_t cache[2]);
int zpse_block_lz_final_screen(ZpseEncoder *e, const uint8_t *in,
                               uint32_t n, uint8_t tid, uint8_t sc,
                               const uint8_t *mb, uint16_t meta_len,
                               uint32_t speed, int have_best,
                               uint32_t best_total);
int zpse_block_lz_wins(uint32_t n, uint8_t *stream, uint32_t lz_total,
                       int have_best, uint32_t best_total);
void zpse_block_lz_finish_count(uint8_t *stream, uint32_t total);
int zpse_block_try_lz2(ZpseEncoder *e, const uint8_t *in, uint32_t n,
                       uint32_t in_crc, int is_last, uint32_t seq,
                       uint8_t *dst, uint32_t cap, uint32_t *total_out,
                       uint32_t *cmds_out);
int zpse_block_try_lz(ZpseEncoder *e, const uint8_t *in, uint32_t n,
                      uint32_t in_crc, int is_last, uint32_t seq,
                      uint8_t *dst, uint32_t cap, uint32_t *total_out,
                      uint32_t *cmds_out);

#endif /* ZPSE_BLOCK_INTERNAL_H */
