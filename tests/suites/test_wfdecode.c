/* Run the decoder fuzz target's deterministic seeds as a normal suite, so
 * the local normal and ASan/UBSan runners cover the hand-built block and
 * whole-frame seeds as well as the OSS-Fuzz target. */
#include <stddef.h>
#include <stdint.h>

#include "fuzz_decode.c"

int main(void)
{
    static uint8_t data[256];
    static const size_t sizes[] = { 0u, 1u, 4u, 16u, 64u, 256u };
    uint32_t s = 0x12345678u;
    size_t i;

    for (i = 0u; i < sizeof data; i++) {
        s = s * UINT32_C(1664525) + UINT32_C(1013904223);
        data[i] = (uint8_t)(s >> 24);
    }
    for (i = 0u; i < sizeof sizes / sizeof sizes[0]; i++) {
        LLVMFuzzerTestOneInput(data, sizes[i]);
    }
    return 0;
}
