#ifndef ZPSE_WF_INTERNAL_H
#define ZPSE_WF_INTERNAL_H

/* Private bridge between the frame API and the parallel frame encode: the
 * whole-frame codec ladder (REPACK, RLEFAST, F64FAST, DPCM1, MRD) is one
 * decision, so both entry points must make it at the same point in a frame.
 * Not installed and not part of the public API. */
#include <stddef.h>
#include <stdint.h>

#include "zpse/constants.h"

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
