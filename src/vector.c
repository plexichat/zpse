#include "zpse/vector.h"

/* MSVC spells the cache access path out in vector.h without atomics (it
 * needs /experimental:c11atomics to expose <stdatomic.h>), so the header is
 * only needed where that path is compiled. */
#if !defined(_MSC_VER)
#include <stdatomic.h>
#endif

/* Unity-build safe: no globals or allocation. */

/* ---- Architecture detection (compile time) ---- */
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#define ZPSE_HAVE_X86 1
#else
#define ZPSE_HAVE_X86 0
#endif

/* Guard all arch intrinsics/includes: x86-only headers below. */
#if ZPSE_HAVE_X86
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if ZPSE_HAVE_X86 && !defined(_MSC_VER) && !defined(ZPSE_FORCE_SCALAR)
static unsigned long long zpse_xgetbv_gcc(void)
{
    uint32_t lo = 0;
    uint32_t hi = 0;
    /* XGETBV with ECX=0; raw opcode avoids <immintrin.h> feature gates. */
    __asm__ volatile(".byte 0x0f,0x01,0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
#endif

uint32_t zpse_cpu_caps(void)
{
#ifdef ZPSE_FORCE_SCALAR
    /* Conformance builds: pretend no SIMD exists so the scalar reference
     * paths run. tests/test_parity.c builds the same corpus both ways
     * and requires byte-identical output. */
    return 0;
#else
    /* CPUID is a serialising instruction and an expensive one under
     * virtualisation: measured at ~2.5 us per call on the development
     * machine, which is more than the work of an entire 256-byte tile.
     * Dispatch that asks once per tile therefore spends more on the
     * question than on the code it selects -- the AVX2 classify path was
     * 17x slower than the scalar one for exactly this reason. The answer
     * cannot change while the process runs, so compute it once and cache
     * it; the computation is idempotent. Atomic cache makes concurrent
     * first-call safe (all threads compute the same value).
     *
     * MSVC has no <stdatomic.h> unless /experimental:c11atomics is passed,
     * and vector.h's fast path already calls this function on each site
     * there, so the cache is never consulted: skip it rather than demand a
     * non-default switch. */
#if !defined(_MSC_VER)
    static _Atomic uint32_t cached = 0xFFFFFFFFu; /* sentinel: not yet computed */
#endif
    uint32_t caps;

#if !defined(_MSC_VER)
    caps = (uint32_t)atomic_load_explicit(&cached, memory_order_relaxed);
    if (caps != 0xFFFFFFFFu) {
        return caps;
    }
#endif
    caps = 0;

#if ZPSE_HAVE_X86
#if defined(_MSC_VER)
    {
        int info[4];
        __cpuid(info, 1);
        if (info[3] & (1 << 26)) {
            caps |= (uint32_t)ZPSE_CPU_SSE2;
        }
        if (info[2] & (1 << 9)) {
            caps |= (uint32_t)ZPSE_CPU_SSSE3;
        }
        if ((info[2] & (1 << 28)) && (info[2] & (1 << 27))) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 0x6ULL) == 0x6ULL) {
                __cpuid(info, 0);
                if (info[0] >= 7) {
                    __cpuidex(info, 7, 0);
                    if (info[1] & (1 << 5)) {
                        caps |= (uint32_t)ZPSE_CPU_AVX2;
                    }
                }
            }
        }
    }
#else
    {
        unsigned int a = 0;
        unsigned int b = 0;
        unsigned int c = 0;
        unsigned int d = 0;
        if (__get_cpuid(1, &a, &b, &c, &d)) {
            if (d & (1u << 26)) {
                caps |= (uint32_t)ZPSE_CPU_SSE2;
            }
            if (c & (1u << 9)) {
                caps |= (uint32_t)ZPSE_CPU_SSSE3;
            }
            if ((c & (1u << 28)) && (c & (1u << 27))) {
                unsigned long long xcr0 = zpse_xgetbv_gcc();
                if ((xcr0 & 0x6ULL) == 0x6ULL) {
                    unsigned int maxleaf = __get_cpuid_max(0, NULL);
                    if (maxleaf >= 7u) {
                        unsigned int a7 = 0;
                        unsigned int b7 = 0;
                        unsigned int c7 = 0;
                        unsigned int d7 = 0;
                        __get_cpuid_count(7, 0, &a7, &b7, &c7, &d7);
                        (void)a7;
                        (void)c7;
                        (void)d7;
                        if (b7 & (1u << 5)) {
                            caps |= (uint32_t)ZPSE_CPU_AVX2;
                        }
                    }
                }
            }
        }
    }
#endif
#endif

#if !defined(_MSC_VER)
    atomic_store_explicit(&cached, caps, memory_order_relaxed);
#endif
    return caps;
#endif /* ZPSE_FORCE_SCALAR */
}
