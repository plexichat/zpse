#include "zpse/arena.h"
#include "zpse/status.h"
#include <string.h>

int zpse_arena_is_aligned(const void *p)
{
    if (p == 0) {
        return 0;
    }
    return ((uintptr_t)p % (uintptr_t)ZPSE_ARENA_ALIGN) == 0 ? 1 : 0;
}

/* Per-block state only. Factored out so the pointer layout below stays
 * context-level and is computed once, while these fields are the part a
 * fresh block has to start with cleared. */
static void zpse_decoder_reset(ZpseDecoder *d)
{
    d->seg_const = 0u;
    d->seg_const_byte = 0u;
}

static void zpse_encoder_reset(ZpseEncoder *e)
{
    e->enc_flags = 0u;
    e->flat_covered = 0u;
    e->flat_paid = 0u;
    e->const_plane = 0;
    e->ascii_gate = 0u;
    e->hist_tid = 0u;
    e->hist_sc = 0u;
    e->hist_valid = 0u;
    e->hist_streak = 0u;
}

/* Pointer assignment for one of the two decoder layouts. Kept in one place
 * so the page family cannot drift from the full one.
 *
 * `page` must only be set when the block is at most ZPSE_BLOCK_SHORT_MAX:
 * the page regions are smaller than the full ones, so a block above that
 * size overruns them. The one-shot API is what enforces that, from the
 * block size it was handed. */
static void zpse_decoder_layout(ZpseDecoder *d, uint8_t *base, int page)
{
    d->arena = base;
    if (page) {
        d->recon = base + ZPSE_DP_OFF_RECON;
        d->out_stage = base + ZPSE_DP_OFF_OUT;
        d->comb = base + ZPSE_DP_OFF_COMB;
        d->lzbuf = base + ZPSE_DP_OFF_LZBUF;
    } else {
        d->recon = base + ZPSE_D_OFF_RECON;
        d->out_stage = base + ZPSE_D_OFF_OUT;
        d->comb = base + ZPSE_D_OFF_COMB;
        d->lzbuf = base + ZPSE_D_OFF_LZBUF;
    }
    zpse_decoder_reset(d);
}

int zpse_decoder_init(ZpseDecoder *d, void *arena_mem, size_t arena_len)
{
    if (d == 0 || arena_mem == 0) {
        return ZPSE_BAD_ARG;
    }
    if (arena_len < (size_t)ZPSE_DEC_ARENA_SIZE) {
        return ZPSE_BAD_ARG;
    }
    if (!zpse_arena_is_aligned(arena_mem)) {
        return ZPSE_BAD_ARG;
    }
    /* No arena-wide clear. A 256 KiB memset on every block call was
     * pure overhead: every region that can be read before it is written
     * is re-initialised at the point of use instead --
     *   recon      fully written by the per-segment decodes before
     *              zpse_transform_inverse reads it (SUM(seg_len) == N)
     *   comb       written by the dense/tile exception decoder
     *              (zpse_residual_decode) before it is read
     *   out_stage  written before it is read: block decode puts the last
     *              eight planes of a 16-wide interleave here, skewed (see
     *              ZPSE_D_PLANE_SKEW), and the inverse transform reads
     *              them back; no other block shape touches it
     *   lzbuf      written by the LZ_TILE decode before the inverse reads it
     * The control-cushion region is reserved and never read, as is the
     * hole where the ORDER1/ORDER2 tables used to live. */
    zpse_decoder_layout(d, (uint8_t *)arena_mem, 0);
    return ZPSE_OK;
}

int zpse_decoder_init_page(ZpseDecoder *d, void *arena_mem, size_t arena_len)
{
    if (d == 0 || arena_mem == 0) {
        return ZPSE_BAD_ARG;
    }
    if (arena_len < (size_t)ZPSE_DEC_PAGE_ARENA_SIZE) {
        return ZPSE_BAD_ARG;
    }
    if (!zpse_arena_is_aligned(arena_mem)) {
        return ZPSE_BAD_ARG;
    }
    zpse_decoder_layout(d, (uint8_t *)arena_mem, 1);
    return ZPSE_OK;
}

/* See zpse_decoder_layout: same rule, same caller contract. */
static void zpse_encoder_layout(ZpseEncoder *e, uint8_t *base, int page)
{
    e->arena = base;
    if (page) {
        e->input = base + ZPSE_EP_OFF_INPUT;
        e->tstage = base + ZPSE_EP_OFF_TSTAGE;
        e->cand = base + ZPSE_EP_OFF_CAND;
        e->best = base + ZPSE_EP_OFF_BEST;
        e->comb = base + ZPSE_EP_OFF_COMB;
        e->hist = base + ZPSE_EP_OFF_HIST;
        e->lz = base + ZPSE_EP_OFF_LZ;
    } else {
        e->input = base + ZPSE_E_OFF_INPUT;
        e->tstage = base + ZPSE_E_OFF_TSTAGE;
        e->cand = base + ZPSE_E_OFF_CAND;
        e->best = base + ZPSE_E_OFF_BEST;
        e->comb = base + ZPSE_E_OFF_COMB;
        e->hist = base + ZPSE_E_OFF_HIST;
        e->lz = base + ZPSE_E_OFF_LZ;
    }
    zpse_encoder_reset(e);
}

int zpse_encoder_init(ZpseEncoder *e, void *arena_mem, size_t arena_len)
{
    if (e == 0 || arena_mem == 0) {
        return ZPSE_BAD_ARG;
    }
    if (arena_len < (size_t)ZPSE_ENC_ARENA_SIZE) {
        return ZPSE_BAD_ARG;
    }
    if (!zpse_arena_is_aligned(arena_mem)) {
        return ZPSE_BAD_ARG;
    }
    /* See zpse_decoder_init: same reasoning, and each encoder region is
     * written before it is read (tstage by the forward transform, cand
     * by the trial, best by the winning memcpy, input/hist/comb by the tile
     * search). */
    zpse_encoder_layout(e, (uint8_t *)arena_mem, 0);
    return ZPSE_OK;
}

int zpse_encoder_init_page(ZpseEncoder *e, void *arena_mem, size_t arena_len)
{
    if (e == 0 || arena_mem == 0) {
        return ZPSE_BAD_ARG;
    }
    if (arena_len < (size_t)ZPSE_ENC_PAGE_ARENA_SIZE) {
        return ZPSE_BAD_ARG;
    }
    if (!zpse_arena_is_aligned(arena_mem)) {
        return ZPSE_BAD_ARG;
    }
    zpse_encoder_layout(e, (uint8_t *)arena_mem, 1);
    return ZPSE_OK;
}

