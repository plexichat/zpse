#ifndef ZPSE_VECTOR_H
#define ZPSE_VECTOR_H

/* CPU capability detection and cached query. Scalar C in the .c files is
 * normative; SIMD kernels are selected at runtime by zpse_cpu_caps(). */

#include <stdint.h>

#if defined(_MSC_VER)
#define ZPSE_ALWAYS_INLINE __forceinline
#else
#define ZPSE_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

typedef enum ZpseCpuCaps {
    ZPSE_CPU_SSE2   = 1 << 0,
    ZPSE_CPU_SSSE3  = 1 << 1,
    ZPSE_CPU_AVX2   = 1 << 2
} ZpseCpuCaps;

uint32_t zpse_cpu_caps(void);

/* The same answer, cached at the call site.
 *
 * `zpse_cpu_caps` carries the whole CPUID/XGETBV body, so gcc will not
 * inline it: every ask is a call plus a relaxed atomic load plus a
 * compare, 6-12 cycles. That is fine once per block and not fine where it
 * is asked -- the per-tile paths ask it two to four times per tile, on
 * both encode (classify, the at_pred fill, pack) and decode (tile decode,
 * the residual dispatchers), which is 15-45 cycles of a 500-cycle tile.
 *
 * The answer cannot change while the process runs and the computation is
 * idempotent, so the hot sites read a cache of their own and only fall
 * back to the real function on the first call. `ZPSE_FORCE_SCALAR` is
 * honoured because the fallback is the function that implements it. */
#if defined(_MSC_VER)
#define ZPSE_CPU_CAPS_FAST() zpse_cpu_caps()
#elif defined(__cplusplus)
#include <atomic>

static inline uint32_t zpse_cpu_caps_fast(void)
{
    static std::atomic<uint32_t> zpse_caps_cache(0xFFFFFFFFu);
    uint32_t caps = zpse_caps_cache.load(std::memory_order_relaxed);

    if (caps != 0xFFFFFFFFu) {
        return caps;
    }
    caps = zpse_cpu_caps();
    zpse_caps_cache.store(caps, std::memory_order_relaxed);
    return caps;
}

#define ZPSE_CPU_CAPS_FAST() zpse_cpu_caps_fast()
#else
#include <stdatomic.h>

static inline uint32_t zpse_cpu_caps_fast(void)
{
    static _Atomic uint32_t zpse_caps_cache = 0xFFFFFFFFu;
    uint32_t caps = atomic_load_explicit(&zpse_caps_cache,
                                         memory_order_relaxed);

    if (caps != 0xFFFFFFFFu) {
        return caps;
    }
    caps = zpse_cpu_caps();
    atomic_store_explicit(&zpse_caps_cache, caps, memory_order_relaxed);
    return caps;
}

#define ZPSE_CPU_CAPS_FAST() zpse_cpu_caps_fast()
#endif

#endif /* ZPSE_VECTOR_H */
