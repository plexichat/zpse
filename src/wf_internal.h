#ifndef ZPSE_WF_INTERNAL_H
#define ZPSE_WF_INTERNAL_H

/* Private bridge between the frame API and the parallel frame encode: the
 * whole-frame codec ladder (REPACK, RLEFAST, F64FAST, DPCM1, MRD) is one
 * decision, so both entry points must make it at the same point in a frame.
 * Not installed and not part of the public API. */
#include <stddef.h>
#include <stdint.h>

#include "zpse/bits.h"
#include "zpse/constants.h"

/* Shared 16-bit sample helpers for the whole-frame DPCM codecs (DPCM1 and
 * MRD). The prefix probe and fit test are kept identical so both codecs
 * make the same content gate decision on the same input. */
static inline int32_t zpse_wf_delta16(uint16_t cur, uint16_t prev)
{
    int32_t d = (int32_t)cur - (int32_t)prev;

    if (d > 32767) d -= 65536;
    else if (d < -32768) d += 65536;
    return d;
}

static inline int zpse_wf_fits_i8(int32_t d)
{
    return d >= -127 && d <= 127;
}

/* Smallest even p <= min(4096, n-2) where the 16 bytes [p-16,p) are all zero,
 * the sample at p is nonzero, and the next 64 deltas have at least 60 int8
 * fits with mean |delta| in [18,200]. Returns 0 when no such boundary exists.
 * On the Silesia x-ray file this returns 240, the end of its header. */
static inline uint32_t zpse_wf_prefix_probe(const uint8_t *in, uint32_t n)
{
    uint32_t lim = n - 2u;
    uint32_t p;

    if (lim > 4096u) lim = 4096u;
    for (p = 16u; p <= lim; p += 2u) {
        uint32_t k, fit = 0u, sumabs = 0u;
        uint16_t prev;

        /* Need sample[p .. p+128] for 64 deltas (65 samples). */
        if (p + 130u > n) break;
        if (in[p] == 0u && in[p + 1u] == 0u) continue;
        for (k = 0u; k < 16u; ++k) {
            if (in[p - 16u + k] != 0u) break;
        }
        if (k != 16u) continue;

        prev = zpse_load_u16le(in + p);
        for (k = 0u; k < 64u; ++k) {
            uint16_t s = zpse_load_u16le(in + p + 2u * (k + 1u));
            int32_t d = zpse_wf_delta16(s, prev);

            if (zpse_wf_fits_i8(d)) ++fit;
            sumabs += (uint32_t)(d < 0 ? -d : d);
            prev = s;
        }
        if (fit >= 60u && sumabs >= 18u * 64u && sumabs <= 200u * 64u) {
            return p;
        }
    }
    return 0u;
}

/* Whole-frame codec flags. These five bits are private to the frame API and
 * parallel encode rather than in a public header. They sit above every
 * allocated ZPSE_ENC_* bit (the highest live one is HUF at 8; bits 9-13 are
 * free or reserved), so no existing caller's flags change meaning.
 *
 * Bits 14-16 (REPACK / RLEFAST / F64FAST) are pure opt-ins: no bit means no
 * attempt. Bits 17-18 (DPCM1 / MRD) are deprecated no-ops: the two 16-bit
 * codecs are content-gated and run by default on every whole-frame attempt
 * without CHECKSUM, so passing either bit produces the same bytes as passing
 * none. The bits remain accepted so an older caller still compiles and
 * round-trips. All five are stripped before the block encoder sees them. */
#define ZPSE_ENC_REPACK  (UINT32_C(1) << 14)
#define ZPSE_ENC_RLEFAST (UINT32_C(1) << 15)
#define ZPSE_ENC_F64FAST (UINT32_C(1) << 16)
#define ZPSE_ENC_DPCM1   (UINT32_C(1) << 17)
#define ZPSE_ENC_MRD     (UINT32_C(1) << 18)
#define ZPSE_WHOLE_FRAME_FLAGS                                                \
    ((uint32_t)(ZPSE_ENC_REPACK | ZPSE_ENC_RLEFAST | ZPSE_ENC_F64FAST |      \
                ZPSE_ENC_DPCM1 | ZPSE_ENC_MRD))

/* Same encoder option validation as the frame API: whole-frame flags and
 * block options are accepted, junk bits and out-of-range levels are not. */
static inline int zpse_wf_flags_ok(uint32_t enc_flags)
{
    uint32_t lvl;

    if ((enc_flags &
         ~(uint32_t)(ZPSE_ENC_CHECKSUM | ZPSE_ENC_SPEED_MASK |
                     ZPSE_ENC_LZ_FAST | ZPSE_ENC_HUF |
                     ZPSE_WHOLE_FRAME_FLAGS)) != 0u) {
        return 0;
    }
    lvl = (uint32_t)((enc_flags & ZPSE_ENC_SPEED_MASK) >>
                     ZPSE_ENC_SPEED_SHIFT);
    return lvl <= 9u;
}

#ifdef __cplusplus
extern "C" {
#endif

/* The f64fast shape gate, shared with the frame pre-gate so both use the one
 * predicate in f64fast.c. n must fit in uint32 for the gate to accept. */
int zpse_f64fast_looks_like(const uint8_t *in, size_t n);

/* Try the whole-frame forms in their fixed order; the first commit wins.
 * Returns 1 and sets *out_len_out when `out` holds a complete frame, or 0
 * without touching `out` or *out_len_out when every codec declines. `in`, `out`,
 * `out_len_out` and `enc_arena` must be non-NULL, n must be nonzero, and
 * enc_flags must have passed the caller's option validation. */
int zpse_whole_frame_try(const uint8_t *in, size_t n, uint8_t *out,
                         size_t out_cap, size_t *out_len_out,
                         uint32_t enc_flags, void *enc_arena);

#ifdef __cplusplus
}
#endif

#endif /* ZPSE_WF_INTERNAL_H */
