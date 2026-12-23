/* Allocation regression suite.
 *
 * Exercises every path that used to call the heap allocator: MRD, RLE1,
 * F64FAST and frame decode through the caller arenas. The test itself uses
 * only static storage. The symbol check in tests/runners/check_no_alloc.sh
 * proves the library object has no allocator references; this suite proves
 * the formerly allocating paths still commit and round-trip.
 */
#include <stdio.h>
#include <string.h>
#include "zpse/zpse.h"
#include "zpse/mrd.h"
#include "zpse/rlefast.h"
#include "zpse/f64fast.h"

#define N       65536u
#define FN      16384u

#define WF_RLEFAST_FLAG (UINT32_C(1) << 15)
#define WF_F64FAST_FLAG (UINT32_C(1) << 16)

static unsigned char ea[ZPSE_ENC_ARENA_SIZE] __attribute__((aligned(64)));
static unsigned char da[ZPSE_DEC_ARENA_SIZE] __attribute__((aligned(64)));
static uint8_t in[N];
static uint8_t comp[300000];
static uint8_t out[N + 64u];

static int fails = 0;
static int checks = 0;

#define CHECK(cond, ...) do {                       \
    checks++;                                       \
    if (!(cond)) {                                  \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__);                        \
        printf("\n");                               \
        fails++;                                    \
    }                                               \
} while (0)

static int tail_is(const uint8_t *p, size_t from, size_t to, uint8_t v)
{
    size_t i;

    for (i = from; i < to; i++) {
        if (p[i] != v) {
            return 0;
        }
    }
    return 1;
}

static uint16_t wrap16(int32_t v)
{
    while (v < 0) v += 65536;
    while (v > 65535) v -= 65536;
    return (uint16_t)v;
}

static void fill_mr(uint8_t *p, uint32_t n)
{
    static const int16_t step[12] = {
        0, 12, -11, 14, -12, 10, -14, 11, -10, 13, -11, 12
    };
    uint32_t ns = n / 2u;
    uint32_t i;
    uint16_t v = 1000u;

    for (i = 1u; i < ns; i++) {
        v = wrap16((int32_t)v + step[(i - 1u) % 12u]);
        p[2u * i] = (uint8_t)v;
        p[2u * i + 1u] = (uint8_t)(v >> 8);
    }
    p[0] = (uint8_t)1000u;
    p[1] = (uint8_t)(1000u >> 8);
}

static void fill_runs(uint8_t *p, uint32_t n)
{
    uint32_t i;

    for (i = 0u; i < n; i++) {
        p[i] = (uint8_t)((i / 8u) & 0x7Fu);
    }
}

static void fill_f64(uint8_t *p, uint32_t n)
{
    uint32_t lane, b;
    uint32_t lanes = n / 8u;

    memset(p, 0, n);
    for (lane = 0u; lane < lanes; lane++) {
        uint64_t v = UINT64_C(0x3FF0000000000000) +
                     (uint64_t)lane * UINT64_C(0x10000000);

        for (b = 0u; b < 8u; b++) {
            p[lane * 8u + b] = (uint8_t)(v >> (8u * b));
        }
    }
}

static void check_frame(const char *name, const uint8_t *src, uint32_t n,
                        uint32_t enc_flags, const char *magic)
{
    size_t clen = 0, olen = 0;

    memset(comp, 0xA5, sizeof comp);
    CHECK(zpse_compress_frame_ex(src, n, comp, sizeof comp, &clen, n,
                                 enc_flags, ea) == ZPSE_OK,
          "%s frame encode", name);
    CHECK(clen >= 4u && memcmp(comp, magic, 4u) == 0,
          "%s frame magic %s (got %.4s)", name, magic, (const char *)comp);
    memset(out, 0x5A, sizeof out);
    CHECK(zpse_decompress_frame(comp, clen, out, sizeof out, &olen, da) ==
              ZPSE_OK,
          "%s frame decode", name);
    CHECK(olen == n && memcmp(out, src, n) == 0,
          "%s frame round-trip", name);
    CHECK(tail_is(out, n, sizeof out, 0x5Au),
          "%s frame decode wrote past output", name);
}

static void test_mrd(void)
{
    uint32_t elen = 0;
    uint32_t cap = zpse_mrd_bound(N);

    fill_mr(in, N);
    CHECK(cap <= (uint32_t)sizeof comp, "MRD bound fits test buffer");
    memset(comp, 0xA5, sizeof comp);
    CHECK(zpse_mrd_encode(in, N, comp, cap, &elen) == ZPSE_MRD_COMMIT,
          "MRD direct encode");
    CHECK(elen <= cap && tail_is(comp, elen, sizeof comp, 0xA5u),
          "MRD direct encode stayed inside its length");
    memset(out, 0x5A, sizeof out);
    CHECK(zpse_mrd_decode(comp, elen, out, N) == ZPSE_MRD_COMMIT,
          "MRD direct decode");
    CHECK(memcmp(out, in, N) == 0 && tail_is(out, N, sizeof out, 0x5Au),
          "MRD direct round-trip and guard");
    check_frame("MRD", in, N, 0u, "MRD1");
}

static void test_rle1(void)
{
    uint32_t elen = 0;
    uint32_t cap = zpse_rlefast_bound(N);

    fill_runs(in, N);
    CHECK(cap <= (uint32_t)sizeof comp, "RLE1 bound fits test buffer");
    memset(comp, 0xA5, sizeof comp);
    CHECK(zpse_rlefast_encode(in, N, comp, cap, &elen) == 1,
          "RLE1 direct encode");
    CHECK(elen <= cap && tail_is(comp, elen, sizeof comp, 0xA5u),
          "RLE1 direct encode stayed inside its length");
    memset(out, 0x5A, sizeof out);
    CHECK(zpse_rlefast_decode(comp, elen, out, N) == 0,
          "RLE1 direct decode");
    CHECK(memcmp(out, in, N) == 0 && tail_is(out, N, sizeof out, 0x5Au),
          "RLE1 direct round-trip and guard");
    check_frame("RLE1", in, N, WF_RLEFAST_FLAG, "RLE1");
}

static void test_f64fast(void)
{
    uint32_t elen = 0;
    uint32_t cap = zpse_f64fast_bound(FN);

    fill_f64(in, FN);
    CHECK(cap != 0u && cap <= (uint32_t)sizeof comp,
          "F64FAST bound fits test buffer");
    memset(comp, 0xA5, sizeof comp);
    CHECK(zpse_f64fast_encode(in, FN, comp, cap, &elen, ea) ==
              ZPSE_F64FAST_COMMIT,
          "F64FAST direct encode");
    CHECK(elen <= cap && tail_is(comp, elen, sizeof comp, 0xA5u),
          "F64FAST direct encode stayed inside its length");
    memset(out, 0x5A, sizeof out);
    CHECK(zpse_f64fast_decode(comp, elen, out, FN, da) == ZPSE_F64FAST_COMMIT,
          "F64FAST direct decode");
    CHECK(memcmp(out, in, FN) == 0 && tail_is(out, FN, sizeof out, 0x5Au),
          "F64FAST direct round-trip and guard");
    check_frame("F64FAST", in, FN, WF_F64FAST_FLAG, "F64F");
}

int main(void)
{
    test_mrd();
    test_rle1();
    test_f64fast();
    printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
