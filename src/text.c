#include "zpse/text.h"

#include <stddef.h>
#include <stdint.h>

#include "zpse/tile.h" /* zpse_ascii_scan / _pack_stream / _unpack_stream */

/* Finder-free 7-bit pack for the TEXT block form.
 *
 * Every input byte must be ASCII (<128). Eight bytes become seven: bit 7i+k
 * of a packed group is bit k of input byte i, and the payload length is
 * always n - (n>>3). The codec itself lives in src/tile.c so the tile ASCII
 * form, TEXT and FLAT7 share one implementation (scalar/SSE2/BMI2/AVX2 pack
 * and scalar/SSE2/BMI2/AVX2 unpack). This file keeps the TEXT wire and API
 * semantics: eligibility scan on encode, exact-length validation on decode,
 * and the pricing entry point. */

uint32_t zpse_text_encode(const uint8_t *restrict in, uint32_t n,
                          uint8_t *restrict dst, uint32_t cap)
{
    uint32_t need;

    if (n == 0u || in == NULL || dst == NULL) {
        return 0u;
    }
    if (!zpse_ascii_scan(in, n)) {
        return 0u; /* non-ASCII input is ineligible for this form */
    }
    need = zpse_ascii_len(n);
    if (cap < need) {
        return 0u;
    }
    return zpse_ascii_pack_stream(in, n, dst);
}

/* Precondition: every byte of in[0..n) is <128. The block writer establishes
 * this with its ASCII gate and zpse_text_price before handing over the exact
 * payload length; skipping the scan here is byte-for-byte identical to
 * zpse_text_encode for every eligible input and saves a full pass over the
 * block. The public entry point keeps its scan for direct callers. */
uint32_t zpse_text_encode_ascii(const uint8_t *restrict in, uint32_t n,
                                uint8_t *restrict dst, uint32_t cap)
{
    uint32_t need;

    if (n == 0u || in == NULL || dst == NULL) {
        return 0u;
    }
    need = zpse_ascii_len(n);
    if (cap < need) {
        return 0u;
    }
    return zpse_ascii_pack_stream(in, n, dst);
}

int zpse_text_decode(const uint8_t *in, uint32_t in_len, uint8_t *out,
                     uint32_t n)
{
    uint32_t expected;

    if (n == 0u || in == NULL || out == NULL) {
        return -1;
    }
    expected = n - (n >> 3);
    if (in_len != expected) {
        return -1; /* the only structural constraint of a fixed-rate pack:
                    * every bit pattern is payload, so length is all there is
                    * to validate. Bit 7 is routinely set on packed bytes. */
    }
    zpse_ascii_unpack_stream(in, in_len, out, n);
    return 0;
}

uint32_t zpse_text_price(const uint8_t *in, uint32_t n)
{
    if (n == 0u || in == NULL) {
        return 0u;
    }
    if (!zpse_ascii_scan(in, n)) {
        return 0u;
    }
    return zpse_ascii_len(n);
}
