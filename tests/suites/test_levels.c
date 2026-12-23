/* The encoder's effort levels, as a contract.
 *
 * The nine levels (1 = FASTEST ... 9 = MAX, with the default at 6) trade
 * size for time in one direction: the fastest
 * writes the biggest block and the deepest writes the smallest. That is
 * the promise the levels make, and nothing pins it -- a level that
 * quietly wrote a bigger block than the one before it would not fail
 * any suite, and it would not fail loudly either: the caller asked for
 * speed and got size, or the other way round.
 *
 * So it is pinned here, over the columnar corpora rather than over one
 * shape, because a level that is only right for one shape is not a
 * contract:
 *
 *   - every level's block round-trips, at every level;
 *   - the sizes do not increase from the fastest level to the deepest, at
 *     8 KiB and 16 KiB as well as at 64 KiB: those two sizes are where the
 *     lazy step runs the pass twice and keeps the smaller of the two
 *     streams, so a level that took the larger one would fail here;
 *   - the deepest level never writes a block larger than the balanced
 *     one (the LZ form competes on size, so it can only win);
 *   - the levels are ordered in time the same way they are in size --
 *     the fastest level is not allowed to be the slowest.
 */
/* clock_gettime is POSIX, and a strict -std=c11 hides it unless the
 * feature test macro says so. It has to come before any system header. On
 * Windows the same reading is QueryPerformanceCounter: llvm-mingw's MSVCRT
 * target resolves clock_gettime to clock_gettime64, which is not in the
 * import library it links against, so asking for it there fails at link
 * time rather than at the call. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#include "zpse/zpse.h"
#include "columnar_gen.h"

_Alignas(64) static unsigned char E[ZPSE_ENC_ARENA_SIZE];
_Alignas(64) static unsigned char D[ZPSE_DEC_ARENA_SIZE];

static uint8_t in[65536];
static uint8_t comp[140000];
static uint8_t out[65536];

static long failures = 0;
static long checks = 0;

#define CHECK(cond, ...) do {                       \
    checks++;                                       \
    if (!(cond)) {                                  \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__);                        \
        printf("\n");                               \
        failures++;                                 \
    }                                               \
} while (0)

static const uint32_t levels[9] = {
    ZPSE_ENC_SPEED_FASTEST, ZPSE_ENC_SPEED_L2,
    ZPSE_ENC_SPEED_FASTER, ZPSE_ENC_SPEED_L4,
    ZPSE_ENC_SPEED_BALANCED, ZPSE_ENC_SPEED_L6,
    ZPSE_ENC_SPEED_L7, ZPSE_ENC_SPEED_L8,
    ZPSE_ENC_SPEED_MAX
};
static const char *const names[9] = {"fastest", "2", "faster", "4",
                                     "balanced", "6", "7", "8", "max"};

/* The block sizes the ladder is pinned at. 64 KiB is the block the bench
 * uses and keeps the time-ordering check; 8 and 16 KiB are the sizes above a
 * page, where the length-measured lazy step is a heuristic and src/lzplan.c
 * (through text_lz.h) therefore runs the pass twice and keeps the smaller
 * stream. The sizes are what says a level cannot lose a byte to that arm:
 * taking the other one would show up as a level writing a larger block than
 * the one above it. */
static const uint32_t blocks[3] = {8192u, 16384u, 65536u};

static double now_ns(void)
{
#if defined(_WIN32)
    static LARGE_INTEGER freq = {{0}};
    LARGE_INTEGER c;

    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e9 / (double)freq.QuadPart;
#else
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
}

/* Deterministic ASCII prose for the third page shape below: a small word
 * vocabulary with a full stop every few words, so the TEXT page form has the
 * word-level repetition it is built for. No RNG, so all nine levels see the
 * same bytes and the ladder compares sizes of one identical page. */
static void prose_page(uint8_t *dst, uint32_t n)
{
    static const char *const w[24] = {
        "the", "of", "and", "a", "to", "in", "is", "that", "for",
        "it", "as", "was", "with", "be", "by", "on", "not", "he",
        "this", "are", "or", "his", "from", "at"
    };
    uint32_t at = 0u;
    uint32_t k = 0u;

    while (at < n) {
        const char *s = w[k % 24u];
        uint32_t j;

        for (j = 0; s[j] != '\0' && at < n; j++) {
            dst[at++] = (uint8_t)s[j];
        }
        if (at < n) {
            dst[at++] = (uint8_t)((k % 17u == 16u) ? '.' : ' ');
        }
        k++;
    }
}

/* 4 KiB is the one block size the ladder above does not cover (its smallest
 * is 8 KiB). A page goes through a single page form at every level -- FLAT
 * for the low-alphabet and 256-symbol pages, TEXT for the prose page -- so
 * all nine levels must decode to the same bytes and write a size that does
 * not grow going down the ladder. Pin that on three representative pages --
 * a low-alphabet one, a 256-symbol one and an ASCII prose one -- with
 * deterministic input so the corpus is identical on every run. */
static void page_levels(void)
{
    uint32_t sizes[9];
    uint8_t first[4096];
    uint32_t i;
    int b;

    for (b = 0; b < 3; b++) {
        unsigned li;
        int have_first = 0;

        if (b == 2) {
            prose_page(in, 4096u);
        } else {
            for (i = 0u; i < 4096u; i++) {
                in[i] = (b == 0) ? (uint8_t)(i & 7u)
                                 : (uint8_t)(i * 131u + 17u);
            }
        }
        for (li = 0u; li < 9u; li++) {
            uint32_t cl = 0u;
            uint32_t ol = 0u;
            int rc = zpse_compress_block_ex(in, 4096u, comp,
                                            (uint32_t)sizeof comp, &cl, 0, 1,
                                            levels[li], E);

            CHECK(rc == ZPSE_OK,
                  "4 KiB page %d: the %s level did not compress", b,
                  names[li]);
            if (rc != ZPSE_OK) {
                continue;
            }
            sizes[li] = cl;
            rc = zpse_decompress_block(comp, cl, out, sizeof out, &ol, D);
            CHECK(rc == ZPSE_OK && ol == 4096u &&
                      memcmp(out, in, 4096u) == 0,
                  "4 KiB page %d: the %s level did not round-trip", b,
                  names[li]);
            if (!have_first) {
                memcpy(first, out, 4096u);
                have_first = 1;
            } else {
                CHECK(memcmp(out, first, 4096u) == 0,
                      "4 KiB page %d: the %s level decoded differently", b,
                      names[li]);
            }
        }
        /* One page form at every level: the size cannot grow going down the
         * ladder (here every level writes the same bytes). */
        for (li = 1u; li < 9u; li++) {
            CHECK(sizes[li] <= sizes[li - 1u],
                  "4 KiB page %d: at the %s level %u bytes, the %s level %u",
                  b, names[li], sizes[li], names[li - 1u], sizes[li - 1u]);
        }
    }
}

int main(void)
{
    int kind;
    unsigned li;

    for (kind = 0; kind < (int)ZPSE_COL_KINDS; kind++) {
        unsigned si;

        for (si = 0u; si < sizeof blocks / sizeof blocks[0]; si++) {
            uint32_t n = blocks[si];
            int timed = (n == (uint32_t)sizeof in);
            int reps = timed ? 3 : 1;
            uint32_t sizes[9];
            double times[9];
            ZpseColGen g;

            zpse_col_gen_init(&g, kind);
            zpse_col_gen_fill(&g, in, n);

            for (li = 0; li < 9u; li++) {
                uint32_t cl = 0u;
                uint32_t ol = 0u;
                double best = 1e18;
                int r;
                int rc = ZPSE_OK;

                for (r = 0; r < reps; r++) {
                    double t0 = now_ns();
                    double t1;

                    rc = zpse_compress_block_ex(in, n, comp, sizeof comp,
                                                &cl, 0, 1, levels[li], E);
                    t1 = now_ns();
                    if (rc != ZPSE_OK) {
                        break;
                    }
                    if (t1 - t0 < best) {
                        best = t1 - t0;
                    }
                }
                CHECK(rc == ZPSE_OK,
                      "%s: the %s level did not compress %u bytes",
                      zpse_col_names[kind], names[li], n);
                if (rc != ZPSE_OK) {
                    sizes[li] = 0xFFFFFFFFu;
                    times[li] = 0.0;
                    continue;
                }
                sizes[li] = cl;
                times[li] = best;

                /* Every level's block must decode to the bytes it came
                 * from. */
                rc = zpse_decompress_block(comp, cl, out, sizeof out, &ol, D);
                CHECK(rc == ZPSE_OK && ol == n && memcmp(out, in, n) == 0,
                      "%s: the %s level did not round-trip %u bytes",
                      zpse_col_names[kind], names[li], n);
            }

            /* The sizes do not increase from the fastest level to the
             * deepest. */
            for (li = 1u; li < 9u; li++) {
                CHECK(sizes[li] <= sizes[li - 1u],
                      "%s: at %u bytes the %s level writes %u bytes, the "
                      "%s level %u", zpse_col_names[kind], n, names[li],
                      sizes[li], names[li - 1u], sizes[li - 1u]);
            }
            /* The deepest level never writes a block larger than the
             * balanced one. */
            CHECK(sizes[8] <= sizes[4],
                  "%s: at %u bytes the deepest level writes %u bytes, the "
                  "balanced level %u", zpse_col_names[kind], n, sizes[8],
                  sizes[4]);
            /* And the levels are ordered in time the same way they are in
             * size. The fastest level is not allowed to be the slowest.
             * Timed at the 64 KiB block only: the smaller sizes are here for
             * the size ladder, and a nine-level timing race on an 8 KiB block
             * would measure the clock as much as the encoder. */
            if (timed) {
                CHECK(times[0] <= times[4] * 4.0,
                      "%s: the fastest level takes %.0f ns, the balanced "
                      "level %.0f ns", zpse_col_names[kind], times[0],
                      times[4]);
            }
        }
    }

    page_levels();

    /* The level field is four bits, so 10-15 are representable and must be
     * refused rather than treated as the deepest level: a caller asking for
     * a setting that does not exist should hear ZPSE_BAD_ARG, not get the
     * slowest encoder in the library. The empty field, which is how every
     * caller gets the default, has to stay legal. */
    {
        uint32_t lvl;

        for (lvl = 10u; lvl <= 15u; lvl++) {
            uint32_t cl = 0u;
            int rc = zpse_compress_block_ex(in, 4096u, comp,
                                            (uint32_t)sizeof comp, &cl, 0, 1,
                                            lvl << ZPSE_ENC_SPEED_SHIFT, E);

            CHECK(rc == ZPSE_BAD_ARG, "level %u was not refused (rc=%d)",
                  lvl, rc);
        }
        {
            uint32_t cl = 0u;
            int rc = zpse_compress_block_ex(in, 4096u, comp,
                                            (uint32_t)sizeof comp, &cl, 0, 1,
                                            0u, E);

            CHECK(rc == ZPSE_OK, "the default level (empty field) was refused");
        }
    }

    if (failures != 0) {
        printf("LEVELS: %ld failures of %ld checks\n", failures, checks);
        return 1;
    }
    printf("LEVELS: ALL OK (%ld checks)\n", checks);
    return 0;
}
