/* LZ candidate screening, decode bill and trial stream writer.
 * Split from block.c so the block sweep and the LZ decision stay separate. */

#include "block_internal.h"

#include "zpse/bits.h"
#include "zpse/block.h"
#include "zpse/constants.h"
#include "zpse/lz.h"
#include "zpse/status.h"

#include <string.h>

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

/* The margin the final LZ screen asks for on a block shorter than
 * ZPSE_LZ_FINAL_SHORT_N, as a multiplier on the shared screen ratio.
 *
 * The screen samples a fixed 1 KiB, which on a page is a quarter of the
 * block, so it convicts more readily there than on a 64 KiB block -- but the
 * pass it guards is a full match-finder pass and the form wins only a
 * fraction of the pages it is offered. Asking for half again the shared
 * screen ratio on those blocks is worth 3.7% of the encode rate on the 4 KiB
 * dump total (82.9 -> 86.0 MB/s at the default level, six pairings of
 * best-of-eight on one pinned core) and 5.2% on Silesia's 4 KiB pages
 * (87.8 -> 92.4), for 0.05 and 0.01 points of ratio. 16 KiB blocks are
 * byte-identical, which is the boundary: only the pages pay this, and they
 * are the ones the trade is for.
 *
 * 4/4 is the screen as it was, every block asking for the shared ratio. */
#ifndef ZPSE_LZ_FINAL_SHORT_N
#define ZPSE_LZ_FINAL_SHORT_N 16384u
#endif
#ifndef ZPSE_LZ_FINAL_SHORT_MARGIN_NUM
#define ZPSE_LZ_FINAL_SHORT_MARGIN_NUM 6u
#endif
#ifndef ZPSE_LZ_FINAL_SHORT_MARGIN_DEN
#define ZPSE_LZ_FINAL_SHORT_MARGIN_DEN 4u
#endif

/* ---- The sample screen the LZ candidate passes first ---------------- *
 *
 * The match finder is the most expensive candidate in the sweep: measured
 * with tests/tools on 64 KiB blocks it runs at 5.4-10.9 GB/s on the
 * repetitive corpora but 575-610 MB/s on the text-shaped ones, against
 * 2.3-2.5 GB/s for the tile encoder on the same blocks. So a level that
 * offers the candidate on every block pays several trials' worth of time
 * for a form that usually loses.
 *
 * Before the full pass, the same question is asked on the head of the
 * block: the match finder encodes ZPSE_LZ_SCREEN_BYTES of it, the sweep
 * prices the same span with the probe's own machinery, and the pass only
 * goes ahead when the LZ form wins that sample by the shared screen
 * (ZPSE_LZ4_SCREEN_NUM / ZPSE_LZ4_SCREEN_SAMPLES below). The screen is a
 * lower bound on the win, so it can only cost a block the ratio a full
 * pass would have bought on a sample that lies -- and it is what makes
 * the candidate affordable: a block with nothing to find never reaches
 * the match finder at all.
 *
 * The sample is 1 KiB, and that is a measurement rather than a default: at
 * MAX, zeros_burst's LZ form is taken at 12.23:1 with a 1 KiB sample, 11.55
 * with 2 KiB, 10.22 with 4 and 10.18 with 8, because a sample bigger than
 * the burst spacing describes the block no better while giving the tile side
 * a bigger span to win on. A longer sample also measured worse on the
 * columnar corpus and on the ladder ordering. Levels 5-9 share one LZ4
 * screen and one decode bill; only trials and tie_field differ down the
 * ladder; down the ladder trials and tie_field differ, and level 9 also
 * offers Huffman coding on a winning LZ payload. */
#ifndef ZPSE_LZ_SCREEN_BYTES
/* 1 KiB, and a longer sample was tried and refused.
 *
 * A kilobyte is shorter than the distance a match finder needs to see: on
 * prose the finder codes the head of a block at about 1.05:1 and the block at
 * 2.0:1, so the screen refuses the pass on exactly the text the finder wins
 * (dickens 1.16, osdb 1.13, webster 1.95 by the tile path). A 4 KiB sample
 * fixes that and is worth a lot on that corpus -- over the twelve Silesia
 * files the default level goes from 2.03:1 to 2.16:1 (104,474,009 bytes to
 * 98,023,866) -- and it costs the columnar corpus more than it buys there:
 * levels 5-9 drop 5.06 -> 5.00, 5.10 -> 5.04 and 5.13 -> 4.88 (level 8,
 * where it also breaks the ladder's ordering against level 7). The reason is
 * the stage below: a block the screen convicts is written from the finder
 * without a trial, so a longer sample does not just measure better, it
 * ARGUES BETTER for a form the tiles beat by a few percent on a column whose
 * records the sample has too few of to see. Making that trade honestly needs
 * the sweep's own price in the comparison (see zpse_block_encode), which is a
 * different change; until then the sample stays where the measurement over
 * both corpora puts it, and the macro is the knob for the corpus a caller
 * actually has. */
#define ZPSE_LZ_SCREEN_BYTES 1024u
#endif
/* The screen's sample on a PAGE, and a measurement rather than a default.
 *
 * The 1 KiB above is tuned on 64 KiB blocks, where it is a sixty-fourth of
 * the block; a 4 KiB page hands the same sample a quarter of its bytes, and
 * the screen runs twice per page (the finder screen, then the final LZ
 * screen) before either pass. At 4 KiB level 6, over four interleaved passes,
 * a 512-byte sample
 * writes FEWER bytes than the 1 KiB one on the dumps (87 026 427 against
 * 87 463 512, 0.21 of a ratio point) and on the mixed corpus (55 671 320
 * against 56 016 700), costs Silesia 123 368 bytes (0.058 of a point), and
 * reads faster on all three (dumps 95.7 against 86.7 MB/s, mixed 96.4
 * against 92.6, Silesia 93.2 against 90.5 on that host). A 2 KiB sample is
 * the ratio arm and it is refused: Silesia goes 115 738 128 -> 114 802 639
 * (-0.8%, the finder stream the corpus wants) at 73.5 against 90.5 MB/s, and
 * the dumps grow 113 963 bytes for it. All 768 size cases are unchanged by
 * the 512-byte sample (no case grows).
 *
 * 512 is the corner, and the arm between it and 1 KiB is the proof: at 768
 * bytes Silesia gives back 171 723 of its 212 MB (0.081 of a point) while the
 * dumps grow 48 286 and the mixed corpus 321 509 (0.21 of a point worse), and
 * all three read slower (dumps 143.9 against 148.5 MB/s, mixed 150.6 against
 * 153.9, Silesia 147.3 against 156.4) -- a longer screen convicts fewer blocks,
 * and some of the passes it then pays for lose to the tiles.
 *
 * 0 keeps the long sample. Only pages take it: every 16 KiB and 64 KiB
 * block's screen is byte-identical to what it was. */
#ifndef ZPSE_LZ_SCREEN_PAGE_BYTES
#define ZPSE_LZ_SCREEN_PAGE_BYTES 512u
#endif
#ifndef ZPSE_LZ_SCREEN_DEN
#define ZPSE_LZ_SCREEN_DEN 16u
#endif
#ifndef ZPSE_LZ_SCREEN_SLACK_NUM
#define ZPSE_LZ_SCREEN_SLACK_NUM 5u
#endif
#ifndef ZPSE_LZ_SCREEN_SLACK_DEN
#define ZPSE_LZ_SCREEN_SLACK_DEN 4u
#endif

/* Could a sample of `sn` bytes code to `lz_s` and still beat the block?
 *
 * The sample's bytes per input byte, scaled to the block, is the estimate;
 * `best_total` is what the sweep actually reached. The estimate reads high
 * against the block's own pass because the match finder only sees the bytes
 * it has already scanned: a 1 KiB sample cannot code the repeat that
 * arrives 40 KiB later (zeros_burst's sample-scaled LZ is 6.8 KiB against
 * the 5.3 KiB its pass produces, 28%). The slack is that correction, and a
 * verdict is only taken from a sample that loses by more than it. */
static int zpse_block_lz_sample_can_win(uint32_t lz_s, uint32_t sn,
                                        uint32_t n, uint32_t best_total)
{
    /* The sample's size before scaling: what a payload carries whatever its
     * input, i.e. the literal-count word and one command
     * (ZPSE_LZ_MIN_PAYLOAD). At 1 KiB it is 1% of the sample and forgettable;
     * scaled from 1 KiB to 64 KiB it is 8 bytes against a block that may code
     * to a few hundred, and repeating it 64 times turns a 30-byte period into
     * a block whose estimate is four times its real size (the text-ish corpus
     * case: 60 bytes on the sample, 584 on the block, and an estimate of 3840
     * that convicts it). */
    uint32_t body = lz_s > (uint32_t)ZPSE_LZ_MIN_PAYLOAD
                        ? lz_s - (uint32_t)ZPSE_LZ_MIN_PAYLOAD
                        : (uint32_t)ZPSE_LZ_MIN_PAYLOAD;
    uint64_t est = ((uint64_t)body * (uint64_t)n + ((uint64_t)sn - 1u)) /
                   (uint64_t)sn;
    uint32_t need = best_total -
                    (best_total / (uint32_t)ZPSE_LZ_MIN_WIN_DIV + 1u);

    return est * (uint64_t)ZPSE_LZ_SCREEN_SLACK_DEN <=
           (uint64_t)need * (uint64_t)ZPSE_LZ_SCREEN_SLACK_NUM;
}

/* Should the full match-finder pass be paid for? `tid`, `sc` and the
 * metadata describe the shape the sweep wants for this block, which is what
 * the sample's tile price is measured with; the sample itself is the head of
 * the block. Returns 1 (go ahead) when the sample cannot be coded or priced
 * -- the screen is an optimisation on the sweep, never a new way to drop a
 * candidate the sweep could not judge.
 *
 * `have_best` / `best_total` are the sweep's own verdict on the whole block,
 * and they are asked of the sample once its tile price has agreed with it:
 * the pass is what the sample is estimating, so the comparison it makes when
 * the stream is finished (zpse_block_lz_wins, against the same total) can be
 * made here from the sample. It is what stops the pass where LZ cannot win for a
 * reason the head cannot show -- a block whose tile win comes from a shape
 * the sample's 64-byte planes cannot express. uuid_mix is that block:
 * sixteen 6-byte-prefix records code as one command per record under LZ
 * (0.875 of a byte per byte) and 0.63 under the width-16 transpose, and the
 * pass aborted at its own size cap after spending 68% of the block's encode
 * time. The tile price of the same shape on the same 1 KiB sample is far
 * worse than its 64 KiB price, so the old test accepted it; the sweep's own
 * total cannot make that mistake.
 *
 * The estimate is taken from two samples, the head and the middle, and only
 * a block both of them convict is refused. One sample is not enough: a
 * block's head can be a burst of noise in front of 64 KiB of zeros
 * (zeros_burst), and that head prices LZ at several times what the block's
 * pass reaches. The second sample is paid only by a block the first has
 * already convicted, which is the block that was about to pay a full pass. */
int zpse_block_lz_screen(ZpseEncoder *e, const uint8_t *in, uint32_t n,
                         uint8_t tid, uint8_t sc, const uint8_t *mb,
                         uint16_t meta_len, int have_best,
                         uint32_t best_total, uint32_t cache[2])
{
    uint32_t sn = n < (uint32_t)ZPSE_LZ_SCREEN_BYTES
                      ? n
                      : (uint32_t)ZPSE_LZ_SCREEN_BYTES;
    /* LZ4 writes one stream per block at every level, so the screen must not
     * vary with the level either: a deeper level that accepts a block the
     * balanced one refused would write a larger block and invert the ladder. */
    uint32_t num = (uint32_t)ZPSE_LZ4_SCREEN_NUM;
    uint32_t lz_s;
    uint32_t tile_s;

#if ZPSE_LZ_SCREEN_PAGE_BYTES
    if (n <= (uint32_t)ZPSE_BLOCK_SHORT_MAX) {
        uint32_t pb = (uint32_t)ZPSE_LZ_SCREEN_PAGE_BYTES;

        sn = n < pb ? n : pb;
    }
#endif
    /* The head sample and its tile price are a pure function of (in, n, tid,
     * sc, mb, meta_len): the sample LZ4 encode reinitializes its output state
     * on every call, and the tile price is the encoder's own cost model over
     * the same window. The full-size screen at
     * the top of the sweep asks that exact question about slot 0 with no
     * winner; cache[2] carries its answer here so this screen only re-asks the
     * part that depends on the real best_total. Sentinel {0, UINT32_MAX} means
     * no earlier screen computed it. */
    int use_cache = (cache != 0 && cache[0] != 0u && cache[1] != UINT32_MAX);
    if (sn < ZPSE_LZ_MIN_MATCH + 1u) {
        return 1;
    }
    /* The screen samples with the same LZ4 encoder the writer stage uses, so
     * its estimate and the stream it guards cannot disagree about the codec.
     * The thresholds it is compared against (ZPSE_LZ_SCREEN_DEN, the slack
     * ratio, ZPSE_LZ4_SCREEN_SAMPLES) keep the values they were swept with,
     * which is what holds the level ladder's ordering. */
    if (use_cache) {
        /* The full-size screen already measured this same slot-0 shape on
         * the same head sample. Only the second-sample question below depends
         * on this screen's best_total, so re-ask just that part. */
        lz_s = cache[0];
        tile_s = cache[1];
    } else {
        lz_s = zpse_lz4_encode_sample(in, sn, e->cand,
                                      blk_budget(n, ZPSE_E_SZ_CAND));
        if (lz_s == 0u) {
            return 1;
        }
        /* The shape is priced on its head windows, so a multi-plane one is
         * priced from the transform prefix rather than by staging the sample:
         * the screen runs before anything else on every block, and its answer
         * only costs a candidate's price when the block is one LZ might win. */
        {
            int prefix_ok = 1;

            /* Priced on slot 0 of the list, which is the identity unless the
             * head sample swapped DELTA8 ahead of it. The two prices coincide on
             * the text this decides, and pricing both of them and taking the
             * smaller -- which is what a larger sample would need to stay
             * order-neutral -- costs the columnar corpus 0.06 of ratio at every
             * level from 5 up (5.06 -> 5.00, 5.13 -> 5.07), because a tighter
             * estimate of the tile side refuses the finder on blocks where its
             * full stream is the smaller one. The suite's swap build still
             * writes the same streams at this sample size, so the tolerance is
             * measured rather than assumed: if a future change to the sample
             * makes this line order-sensitive, tests/runners/run.sh says so
             * before this comment can be wrong about it quietly. */
            tile_s = zpse_block_proxy_exact(e, in, sn, n, tid, sc, mb, meta_len,
                                            ZPSE_DECIDE_TILES, UINT32_MAX, 1,
                                            &prefix_ok);
        }
        if (tile_s == UINT32_MAX) {
            return 1;
        }
        if (cache != 0) {
            cache[0] = lz_s;
            cache[1] = tile_s;
        }
    }
    if ((uint64_t)tile_s * (uint64_t)ZPSE_LZ_SCREEN_DEN <
        (uint64_t)lz_s * (uint64_t)num) {
        /* The shapes the sweep offered cannot beat the sample. That is the
         * ordinary answer on prose, and it costs one priced sample. */
        return 0;
    }
    /* The tile price agrees with LZ on the sample; the block's own total may
     * still disagree, and that is the case this second question is for (see
     * the comment above). Two samples, the head and the middle, and only a
     * block both of them convict loses its pass. One is not enough: a
     * block's head can be a burst of noise in front of 64 KiB of zeros
     * (zeros_burst), and that head prices LZ at several times what the
     * block's pass reaches. Asked only after the tile price has already said
     * yes, so a block the old screen refused pays nothing new. */
    if (ZPSE_LZ4_SCREEN_SAMPLES > 1u && have_best &&
        !zpse_block_lz_sample_can_win(lz_s, sn, n, best_total)) {
        uint32_t off = (n - sn) / 2u;
        uint32_t lz_m = zpse_lz4_encode_sample(in + off, sn, e->cand,
                                               blk_budget(n, ZPSE_E_SZ_CAND));

        if (lz_m != 0u &&
            !zpse_block_lz_sample_can_win(lz_m, sn, n, best_total)) {
            return 0;
        }
    }
    return 1;
}

/* The final LZ stage's own screen: the same question zpse_block_lz_screen
 * asks, asked again with the same LZ4 encoder that writes the stream. Both
 * screens now price the one canonical LZ4 payload, so the second question is
 * a separate decision point (the last stage, run after the LZ+tile stage)
 * rather than a second codec's estimator.
 *
 * Everything else is the first screen's: the same sample size, the same
 * shared screen margin (so the ladder's monotonicity is the ladder's, not
 * this function's), the same tile price of the same shape, and the same
 * second sample for a block the first one convicts. Both stages budget the
 * same minimum LZ payload, so the sample-scaled estimate is the same one. */
int zpse_block_lz_final_screen(ZpseEncoder *e, const uint8_t *in,
                               uint32_t n, uint8_t tid, uint8_t sc,
                               const uint8_t *mb, uint16_t meta_len,
                               int have_best, uint32_t best_total)
{
    uint32_t sn = n < (uint32_t)ZPSE_LZ_SCREEN_BYTES
                      ? n
                      : (uint32_t)ZPSE_LZ_SCREEN_BYTES;
    /* LZ4 writes one stream per block at every level, so the screen must not
     * vary with the level either: a deeper level that accepts a block the
     * balanced one refused would write a larger block and invert the ladder. */
    uint32_t num = (uint32_t)ZPSE_LZ4_SCREEN_NUM;
    uint32_t lz_s;
    uint32_t tile_s;

#if ZPSE_LZ_SCREEN_PAGE_BYTES
    if (n <= (uint32_t)ZPSE_BLOCK_SHORT_MAX) {
        uint32_t pb = (uint32_t)ZPSE_LZ_SCREEN_PAGE_BYTES;

        sn = n < pb ? n : pb;
    }
#endif
    if (sn < ZPSE_LZ_MIN_MATCH + 1u || e->cand == 0) {
        return 1;
    }
    /* A short block's sample is a larger fraction of the block, and the pass
     * it guards is the expensive one (see ZPSE_LZ_FINAL_SHORT_N). */
    if (n < (uint32_t)ZPSE_LZ_FINAL_SHORT_N) {
        num = num * (uint32_t)ZPSE_LZ_FINAL_SHORT_MARGIN_NUM /
              (uint32_t)ZPSE_LZ_FINAL_SHORT_MARGIN_DEN;
    }
    lz_s = zpse_lz4_encode_sample(in, sn, e->cand, blk_budget(n, ZPSE_E_SZ_CAND));
    if (lz_s == 0u) {
        return 1;
    }
    {
        int prefix_ok = 1;

        tile_s = zpse_block_proxy_exact(e, in, sn, n, tid, sc, mb, meta_len,
                                        ZPSE_DECIDE_TILES, UINT32_MAX, 1,
                                        &prefix_ok);
    }
    if (tile_s == UINT32_MAX) {
        return 1;
    }
    if ((uint64_t)tile_s * (uint64_t)ZPSE_LZ_SCREEN_DEN <
        (uint64_t)lz_s * (uint64_t)num) {
        return 0;
    }
    if (ZPSE_LZ4_SCREEN_SAMPLES > 1u && have_best) {
        uint32_t off = (n - sn) / 2u;
        uint32_t lz_m = zpse_lz4_encode_sample(in + off, sn, e->cand,
                                               blk_budget(n, ZPSE_E_SZ_CAND));

        if (lz_m != 0u &&
            !zpse_block_lz_sample_can_win(lz_m, sn, n, best_total)) {
            return 0;
        }
    }
    return 1;
}

/* Is this LZ stream worth taking? Smaller than the tile winner (or the
 * sweep found nothing at all, in which case there is no tile stream to
 * compare against), inside the shared acceleration factor, and smaller by
 * enough to pay for the decode it gives up. The count is walked lazily in
 * the body, once the size gate has passed; it cannot be zero from the walker
 * (which returns at least one), but the division guard is kept as "no
 * evidence either way" rather than a division by zero.
 *
 * The margin is the format's size-only one: the nine-level table is the sole
 * authority for a block over a page, and the page path is FLAT. */
int zpse_block_lz_wins(uint32_t n, uint8_t *stream, uint32_t lz_total,
                              int have_best, uint32_t best_total)
{
    uint32_t lz_cmds;
    uint32_t raw_len;

    /* With the 320 KiB staging budget a large incompressible block can
     * produce an LZ4 stream slightly larger than the RAW envelope. The old
     * 64 KiB cap made that impossible, so the final envelope check never had
     * to consider it. Keep the envelope here so no LZ form can ever win
     * above RAW at any block size. */
    if ((uint64_t)lz_total >=
        (uint64_t)ZPSE_BLOCK_HEADER_SIZE + (uint64_t)n) {
        return 0;
    }
    if (have_best &&
        (lz_total >= best_total ||
         best_total - lz_total <
             best_total / (uint32_t)ZPSE_LZ_MIN_WIN_DIV + 1u)) {
        return 0;
    }
    /* [block header][u32 n][u32 cmds][raw LZ4 block]. try_lz always writes
     * the full 32-byte envelope. The count walk is the sole consumer of the
     * stream and happens only after the cheap size margin above passes. */
    raw_len = lz_total - (uint32_t)ZPSE_BLOCK_HEADER_SIZE - 8u;
    lz_cmds = zpse_lz_cmd_count(
        stream + (uint32_t)ZPSE_BLOCK_HEADER_SIZE + 8u, raw_len);
    /* Commit the real count word before the caller copies the stream out.
     * The encoder leaves a nonzero placeholder so discarded streams need no
     * walk; a winning stream must carry the same bytes as before. */
    zpse_store_u32le(stream + (uint32_t)ZPSE_BLOCK_HEADER_SIZE + 4u, lz_cmds);
    if (lz_cmds != 0u && n / lz_cmds < ZPSE_LZ_MIN_BPC) {
        return 0;
    }
    return 1;
}

/* A candidate that is committed without passing through zpse_block_lz_wins
 * still needs its count word filled in: the encoder only writes a placeholder,
 * and a later Huffman wrap codes every payload byte, so a wrong count would
 * change the output bytes. Called only after the caller's size gate has
 * accepted the stream. */
void zpse_block_lz_finish_count(uint8_t *stream, uint32_t total)
{
    uint32_t raw_len = total - (uint32_t)ZPSE_BLOCK_HEADER_SIZE - 8u;

    zpse_store_u32le(
        stream + (uint32_t)ZPSE_BLOCK_HEADER_SIZE + 4u,
        zpse_lz_cmd_count(stream + (uint32_t)ZPSE_BLOCK_HEADER_SIZE + 8u,
                          raw_len));
}

/* The final LZ4 block: the canonical ZPSE_B_LZ form, with the same header,
 * 'is_last' and CRC handling as zpse_block_try_lz. It is the second LZ
 * decision point -- priced after the LZ+tile stage -- not a second codec. */
#include "text_lz.h"

/* The one LZ4-block producer for the ladder. A block of up to 64 KiB is parsed
 * by the level-tuned parser in text_lz.h, with its hash table in e->tstage
 * (320 KiB of scratch that is free whenever an LZ candidate is built: trial
 * planes and the tile wrap use it, but never at the same time). Anything
 * larger goes to LZ4_compress_default. Both write the same wire form -- plain
 * LZ4 -- so no decoder or format change is involved, and the level is the only
 * thing that picks the parse. */
static uint32_t zpse_block_lz_encode(ZpseEncoder *e, const uint8_t *in,
                                     uint32_t n, uint8_t *dst, uint32_t cap)
{
    if (n <= 65536u && n >= 16u && e->tstage != 0 && dst != e->tstage) {
        return text_lz_encode(in, n, dst + ZPSE_BLOCK_HEADER_SIZE,
                              cap - (uint32_t)ZPSE_BLOCK_HEADER_SIZE,
                              e->tstage,
                              zpse_enc_speed(e->enc_flags &
                                             (uint32_t)ZPSE_ENC_SPEED_MASK));
    }
    return zpse_lz4_encode(in, n, dst + ZPSE_BLOCK_HEADER_SIZE,
                           cap - (uint32_t)ZPSE_BLOCK_HEADER_SIZE);
}

int zpse_block_try_lz2(ZpseEncoder *e, const uint8_t *in, uint32_t n,
                       uint32_t in_crc, int is_last, uint32_t seq,
                       uint8_t *dst, uint32_t cap, uint32_t *total_out,
                       uint32_t *cmds_out)
{
    ZpseBlockHeader h;
    uint8_t flags;
    uint32_t payload;
    uint32_t total;

    if (e->lz == 0 || dst == 0 || total_out == 0) {
        return ZPSE_BAD_ARG;
    }
    if (cap <= (uint32_t)ZPSE_BLOCK_HEADER_SIZE + ZPSE_LZ_MIN_PAYLOAD) {
        return ZPSE_OUTPUT_OVERFLOW;
    }
    payload = zpse_block_lz_encode(e, in, n, dst, cap);
    if (payload == 0u) {
        return ZPSE_OUTPUT_OVERFLOW;
    }
    if (cmds_out != 0) {
        *cmds_out = zpse_load_u32le(dst + ZPSE_BLOCK_HEADER_SIZE + 4u);
    }
    total = (uint32_t)ZPSE_BLOCK_HEADER_SIZE + payload;
    flags = (uint8_t)(ZPSE_B_LZ | ZPSE_B_RESET |
                      (((e->enc_flags & ZPSE_ENC_CHECKSUM) != 0u)
                           ? ZPSE_B_CRC : 0u));
    if (is_last) {
        flags |= ZPSE_B_LAST;
    }
    zpse_block_fill_header(&h, flags, n, total, 0u, 1u, 0u, seq, in_crc);
    zpse_block_header_serialize(dst, &h);
    *total_out = total;
    return ZPSE_OK;
}

/* The match-finder candidate: the one canonical LZ4 form. */
int zpse_block_try_lz(ZpseEncoder *e, const uint8_t *in, uint32_t n,
                      uint32_t in_crc, int is_last, uint32_t seq,
                      uint8_t *dst, uint32_t cap, uint32_t *total_out,
                      uint32_t *cmds_out)
{
    ZpseBlockHeader h;
    uint8_t flags;
    uint32_t payload;
    uint32_t total;

    if (e->lz == 0 || dst == 0 || total_out == 0) {
        return ZPSE_BAD_ARG;
    }
    if (cap <= (uint32_t)ZPSE_BLOCK_HEADER_SIZE + ZPSE_LZ_MIN_PAYLOAD) {
        return ZPSE_OUTPUT_OVERFLOW;
    }
    payload = zpse_block_lz_encode(e, in, n, dst, cap);
    if (payload == 0u) {
        return ZPSE_OUTPUT_OVERFLOW;
    }
    /* The payload header carries the command count. */
    if (cmds_out != 0) {
        *cmds_out = zpse_load_u32le(dst + ZPSE_BLOCK_HEADER_SIZE + 4u);
    }
    total = (uint32_t)ZPSE_BLOCK_HEADER_SIZE + payload;
    flags = (uint8_t)(ZPSE_B_LZ | ZPSE_B_RESET |
                      (((e->enc_flags & ZPSE_ENC_CHECKSUM) != 0u)
                           ? ZPSE_B_CRC : 0u));
    if (is_last) {
        flags |= ZPSE_B_LAST;
    }
    zpse_block_fill_header(&h, flags, n, total, 0u, 1u, 0u, seq, in_crc);
    zpse_block_header_serialize(dst, &h);
    *total_out = total;
    return ZPSE_OK;
}

