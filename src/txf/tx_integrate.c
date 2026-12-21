#include "zpse_tx.h"

#include "bitshuffle16.h"
#include "bitshuffle32.h"
#include "delta264.h"
#include "wordxor64.h"

int zpse_tx_inverse(int tid, const uint8_t *src, uint32_t n, uint8_t *dst)
{
    if (src == 0 || dst == 0 || n == 0u) {
        return 0;
    }
    switch (tid) {
    case 15:
        return zpse_bs16_inverse(src, n, dst, n) == 0;
    case 12:
        return zpse_bs32_inverse(src, n, dst, n) == ZPSE_BS32_OK;
    case 13:
        return zpse_d264_inverse(src, n, dst, n) == ZPSE_D264_OK;
    case 14:
        return zpse_wx64_inverse(src, n, dst, n) == WX64_OK;
    default:
        return 0;
    }
}

static uint16_t tx_load16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

int zpse_tx_mr_probe(const uint8_t *in, uint32_t n)
{
    const uint32_t sample = 256u;
    const uint32_t skip = 256u;
    uint32_t step, i, fit = 0u, sumabs = 0u, zeros = 0u;

    if (in == 0 || n < 4096u) {
        return 0;
    }
    step = ((n - skip) / 2u) / sample;
    if (step == 0u) {
        step = 1u;
    }
    for (i = 0u; i < sample; i++) {
        uint32_t at = skip + 2u * (i * step);
        uint16_t a, b;
        int32_t d;

        if (at + 4u > n) {
            break;
        }
        a = tx_load16(in + at);
        b = tx_load16(in + at + 2u);
        d = (int32_t)(int16_t)(uint16_t)(b - a);
        if (d >= -127 && d <= 127) {
            fit++;
        }
        sumabs += (uint32_t)(d < 0 ? -d : d);
        if (d == 0) {
            zeros++;
        }
    }
    return (fit * 20u >= sample * 19u &&
            sumabs >= 4u * sample && sumabs < 14u * sample &&
            zeros * 20u >= sample) ? 1 : 0;
}
