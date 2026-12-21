/* Every transform id against the scalar definition of the format.
 *
 * The encoder emits ids 0 (RAW_BYTES), 1 (DELTA8), 3-6 (the plain
 * transposes) and 7-10 (the delta transposes); ids 2 and 11 are reachable
 * only from streams another encoder produced -- and nothing in the tree
 * tested them: no suite called zpse_transform_forward or
 * zpse_transform_inverse at all. This is that test.
 *
 * It also covers BITSHUFFLE_16 (id 15), which the block path and the
 * whole-frame BSM1 form both call: zpse_bs16_forward/inverse dispatch to a
 * per-ISA kernel at runtime, and no suite called them, so a kernel that
 * faults on one toolchain was invisible to the whole suite set.
 *
 * The reference is computed here from the definition and never calls the
 * library: plane s holds the input bytes at positions s, s+w, s+2w, ...
 * (plane s one byte longer than plane s+1 when n is not a multiple of w),
 * and the delta (ids 1, 7-10) or xor (id 2) chain runs over each plane on
 * its own, seeded by seeds[s]. Both directions are checked, so a split that
 * agrees with its own merge but not with the format fails here.
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "zpse/zpse.h"
#include "zpse/transform.h"
/* The bitshuffle module is private to src/txf and not on the suite's include
 * path; the suite reaches it the way it reaches the corpus headers. */
#include "../../src/txf/bitshuffle16.h"

#define MAXN 65536u

static uint8_t in[MAXN] __attribute__((aligned(64)));
static uint8_t out[MAXN] __attribute__((aligned(64)));
/* The widest plane is the whole block: w=1 splits a 64 KiB block into one
 * 64 KiB plane, w=2 into two 32 KiB ones. Sizing these for the w=2 case
 * made the w=1 reference write past the end of the array. */
static uint8_t planes[16][MAXN] __attribute__((aligned(64)));
static uint8_t ref[16][MAXN] __attribute__((aligned(64)));

static int is_delta(unsigned id)
{
    return id == 1u || (id >= 7u && id <= 10u);
}

static int is_xor(unsigned id)
{
    return id == 2u;
}

static uint32_t rng = 0x243F6A88u;

static uint8_t rnd(void)
{
    rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
    return (uint8_t)(rng >> 24);
}

/* BITSHUFFLE_16: both directions against the scalar oracle, at the AVX2
 * lane widths and around them, four times each. The repeat is the point --
 * the fault this case exists for depends on where the frame lands, so a
 * single call can pass by luck. */
static int bs16_case(unsigned *checks)
{
    static const uint32_t sizes[] = {
        8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u, 192u, 256u, 1024u, 4096u,
        65536u
    };
    static uint8_t fwd[MAXN + 64];
    static uint8_t sca[MAXN + 64];
    static uint8_t back[MAXN + 64];
    unsigned k, rep;
    int fails = 0;

    for (k = 0; k < (unsigned)(sizeof sizes / sizeof sizes[0]); k++) {
        uint32_t n = sizes[k];
        uint32_t i;

        for (i = 0; i < n; i++) {
            in[i] = (uint8_t)((i * 7u) ^ (i >> 9));
        }
        for (rep = 0; rep < 4u; rep++) {
            memset(fwd, 0xA5, sizeof fwd);
            memset(sca, 0x5A, sizeof sca);
            memset(back, 0x3C, sizeof back);
            if (zpse_bs16_forward(in, n, fwd, (uint32_t)sizeof fwd) != 0 ||
                zpse_bs16_forward_scalar(in, n, sca,
                                         (uint32_t)sizeof sca) != 0) {
                printf("FAIL bs16 n=%u: forward rc\n", n);
                fails++;
                continue;
            }
            (*checks)++;
            if (memcmp(fwd, sca, n) != 0) {
                printf("FAIL bs16 n=%u: forward differs from the scalar oracle\n",
                       n);
                fails++;
            }
            if (zpse_bs16_inverse(fwd, n, back, (uint32_t)sizeof back) != 0 ||
                memcmp(back, in, n) != 0) {
                printf("FAIL bs16 n=%u: inverse does not rebuild the input\n", n);
                fails++;
            }
            (*checks)++;
        }
    }

#if defined(__GNUC__) && !defined(__clang__) && defined(_WIN32) && \
    !defined(ZPSE_BS16_ALLOW_AVX2_STACK32)
    /* gcc on Windows cannot align the 32-byte stack slot the AVX2 kernel's
     * spills need (include/zpse/hot.h), so that kernel must not be
     * advertised here: if it is, the calls above fault on a frame that lands
     * 16-mod-32. This is the guard that keeps it unreachable. */
    (*checks)++;
    if ((zpse_bs16_cpu_caps() & 4u) != 0u) {
        printf("FAIL bs16: AVX2 advertised on a toolchain that cannot align "
               "its spill slot\n");
        fails++;
    }
#endif
    return fails;
}

int main(void)
{
    static const uint32_t sizes[] = { 65536u, 65535u, 4097u, 300u, 17u, 16u };
    unsigned checks = 0;
    int fails = 0;
    unsigned n_i, id;

    setvbuf(stdout, NULL, _IONBF, 0);

    for (n_i = 0; n_i < sizeof sizes / sizeof sizes[0]; n_i++) {
        uint32_t n = sizes[n_i];
        uint32_t i;

        for (i = 0; i < n; i++) {
            in[i] = rnd();
        }
        for (id = 0; id < 12u; id++) {
            ZpseTransformMeta m;
            uint32_t lens[16];
            uint8_t *segs[16];
            const uint8_t *csegs[16];
            uint8_t w = 0;
            uint8_t sc = 0;
            unsigned c;
            unsigned s;
            uint32_t j;
            int delta = is_delta(id);
            int xorr = is_xor(id);

            for (c = 1; c <= 16u; c <<= 1) {
                if (zpse_transform_width((uint8_t)id, (uint8_t)c, &w) == ZPSE_OK) {
                    sc = (uint8_t)c;
                    break;
                }
            }
            if (sc == 0u || w == 0u) {
                printf("FAIL id=%u: no width\n", id);
                fails++;
                continue;
            }
            memset(&m, 0, sizeof m);
            m.transform_id = (uint8_t)id;
            m.width_W = w;
            if (delta || xorr) {
                m.has_seeds = 1;
            }

            /* Segments: s, s+w, ... -- independently of zpse_segment_lengths,
             * which is then checked against this. */
            for (s = 0; s < (unsigned)w; s++) {
                uint32_t at = (uint32_t)s;
                uint32_t ok_len = (n + (uint32_t)w - 1u - (uint32_t)s) / (uint32_t)w;

                lens[s] = ok_len;
                segs[s] = planes[s];
                csegs[s] = planes[s];
                for (j = 0; j < ok_len; j++) {
                    if (in[at] != in[(uint32_t)s + j * (uint32_t)w]) {
                        printf("FAIL id=%u: segment walk\n", id);
                        fails++;
                    }
                    at += (uint32_t)w;
                }
                m.seeds[s] = (uint8_t)(0x40u + s * 7u);
            }
            {
                uint32_t other[16];

                if (zpse_segment_lengths(n, w, other) != ZPSE_OK) {
                    printf("FAIL id=%u n=%u: segment_lengths\n", id, n);
                    fails++;
                    continue;
                }
                for (s = 0; s < (unsigned)w; s++) {
                    if (other[s] != lens[s]) {
                        printf("FAIL id=%u n=%u: segment_lengths[%u] %u != %u\n",
                               id, n, s, other[s], lens[s]);
                        fails++;
                    }
                }
            }

            /* Reference, from the definition. */
            for (s = 0; s < (unsigned)w; s++) {
                uint8_t prev = m.seeds[s];

                for (j = 0; j < lens[s]; j++) {
                    uint8_t raw = in[(uint32_t)s + j * (uint32_t)w];

                    ref[s][j] = delta ? (uint8_t)(raw - prev)
                               : xorr ? (uint8_t)(raw ^ prev)
                                      : raw;
                    prev = raw;
                }
            }

            if (zpse_transform_forward(&m, w, in, n, segs, lens) != ZPSE_OK) {
                printf("FAIL id=%u n=%u: forward rc\n", id, n);
                fails++;
                continue;
            }
            for (s = 0; s < (unsigned)w; s++) {
                checks++;
                if (memcmp(planes[s], ref[s], lens[s]) != 0) {
                    printf("FAIL id=%u n=%u: plane %u differs from reference\n",
                           id, n, s);
                    fails++;
                    break;
                }
            }

            for (s = 0; s < (unsigned)w; s++) {
                csegs[s] = planes[s];
            }
            if (zpse_transform_inverse(&m, w, csegs, lens, out, n) != ZPSE_OK) {
                printf("FAIL id=%u n=%u: inverse rc\n", id, n);
                fails++;
                continue;
            }
            checks++;
            if (memcmp(out, in, n) != 0) {
                for (i = 0; i < n; i++) {
                    if (out[i] != in[i]) {
                        printf("FAIL id=%u n=%u: byte %u is %02X, input %02X\n",
                               id, n, i, (unsigned)out[i], (unsigned)in[i]);
                        break;
                    }
                }
                fails++;
            }
        }
    }

    fails += bs16_case(&checks);

    if (fails == 0) {
        printf("TRANSFORMS: ALL OK (%u checks)\n", checks);
    } else {
        printf("TRANSFORMS: %d FAILURES\n", fails);
    }
    return fails != 0;
}
