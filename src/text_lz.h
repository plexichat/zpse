/* Private to lzplan.c. Greedy parser for standard raw LZ4. No new wire bits.
 * Table offsets fit in 16 bits because the dispatcher caps n at 65536.
 * Zero slots refer to position zero, a valid match from position one on. */
static inline uint8_t *tl_ext(uint8_t *p, uint32_t x)
{
    while (x >= 255) { *p++ = 255; x -= 255; }
    *p++ = (uint8_t)x;
    return p;
}

static inline uint32_t tl_end(const uint8_t *s,uint32_t n,uint32_t i,uint32_t d)
{
    uint32_t end=i+4;
    while (end+8<=n-5) {
        uint64_t x=zpse_load_u64le(s+end)^zpse_load_u64le(s+end-d);
        if (x) {
#if defined(__GNUC__) || defined(__clang__)
            end+=(uint32_t)__builtin_ctzll(x)/8;
#endif
            break;
        }
        end+=8;
    }
    while (end<n-5 && s[end]==s[end-d]) ++end;
    return end;
}

/* One greedy LZ4 parse, with the width=5 hash, stride=1 and table geometry
 * fixed at compile time. Three instantiations cover every caller:
 *   base     bits=15, no match-side map  (levels 1-7)
 *   strong2  bits=16, one backup slot    (level 8)
 *   strong3  bits=16, backup + skip check (level 9)
 * The constants and the level branches fold away so the hot loop has no
 * per-position table-size or backfill tests; every emitted byte is identical
 * to the generic form. */
#define TL_PARSE_DEFINE(NAME, BITS, FILL)                                      \
static uint32_t NAME(const uint8_t *s, uint32_t n, uint8_t *dst,               \
                     uint32_t cap, uint8_t *table)                             \
{                                                                              \
    const uint64_t mul = UINT64_C(0x9e3779b185ebca87);                         \
    const unsigned shift = 64u - (unsigned)(BITS);                             \
    uint32_t a = 0u, i = 1u, count = 0u;                                       \
    uint8_t *p = dst + 8u;                                                     \
    memset(table, 0, (size_t)(2u + ((FILL) == 3 ? 2u : 0u)) << (BITS));        \
    while (i + 12u <= n) {                                                     \
        uint32_t h = 2u * (uint32_t)(((zpse_load_u64le(s + i) << 24) * mul)    \
                                     >> shift);                                \
        uint32_t r = zpse_load_u16le(table + h);                               \
        uint32_t prev = (FILL) == 3                                            \
            ? zpse_load_u16le(table + h + 131072u) : 0u;                       \
        if ((FILL) == 3)                                                       \
            zpse_store_u16le(table + h + 131072u, (uint16_t)r);                \
        zpse_store_u16le(table + h, (uint16_t)i);                              \
        if (zpse_load_u32le(s + r) != zpse_load_u32le(s + i)) {                \
            i += 1u;                                                           \
            continue;                                                          \
        }                                                                      \
        uint32_t d = i - r, end = tl_end(s, n, i, d);                          \
        if ((FILL) == 3) {                                                     \
            uint32_t alt = prev;                                               \
            if (zpse_load_u32le(s + alt) == zpse_load_u32le(s + i)) {          \
                uint32_t other = tl_end(s, n, i, i - alt);                     \
                if (other > end) { d = i - alt; end = other; }                 \
            }                                                                  \
            if (i + 13u <= n && end - i < 32u) {                               \
                uint32_t q = zpse_load_u16le(table + 2u *                      \
                    (uint32_t)(((zpse_load_u64le(s + i + 1u) << 24) * mul)     \
                               >> shift));                                     \
                if (zpse_load_u32le(s + q) == zpse_load_u32le(s + i + 1u) &&   \
                    tl_end(s, n, i + 1u, i + 1u - q) > end + 1u) {             \
                    ++i;                                                       \
                    continue;                                                  \
                }                                                              \
            }                                                                  \
        }                                                                      \
        while (i > a && i > d && s[i - 1u] == s[i - d - 1u]) --i;              \
        uint32_t ll = i - a, ml = end - i - 4u;                                \
        if (cap - (uint32_t)(p - dst) < ll + 5u + ll / 255u + ml / 255u)       \
            return 0u;                                                         \
        *p++ = (uint8_t)(((ll < 15u ? ll : 15u) << 4) |                        \
                         (ml < 15u ? ml : 15u));                               \
        if (ll >= 15u) p = tl_ext(p, ll - 15u);                                \
        if (ll <= 8u && cap - (uint32_t)(p - dst) >= 8u)                       \
            memcpy(p, s + a, 8u);                                              \
        else                                                                   \
            memcpy(p, s + a, ll);                                              \
        p += ll;                                                               \
        zpse_store_u16le(p, (uint16_t)d);                                      \
        p += 2u;                                                               \
        if (ml >= 15u) p = tl_ext(p, ml - 15u);                                \
        ++count;                                                               \
        if ((FILL) != 0 && end + 8u <= n) {                                    \
            uint32_t j = ((FILL) >= 2 && end - i < 40u) ? i + 1u : end - 2u;   \
            for (; j < end; ++j)                                               \
                zpse_store_u16le(table + 2u * (uint32_t)                       \
                    (((zpse_load_u64le(s + j) << 24) * mul) >> shift),         \
                    (uint16_t)j);                                              \
        }                                                                      \
        a = i = end;                                                           \
    }                                                                          \
    uint32_t tail = n - a;                                                     \
    if (!count || cap - (uint32_t)(p - dst) < tail + 2u + tail / 255u)         \
        return 0u;                                                             \
    *p++ = (uint8_t)((tail < 15u ? tail : 15u) << 4);                          \
    if (tail >= 15u) p = tl_ext(p, tail - 15u);                                \
    memcpy(p, s + a, tail);                                                    \
    zpse_store_u32le(dst, n);                                                  \
    zpse_store_u32le(dst + 4u, count);                                         \
    return (uint32_t)(p - dst) + tail;                                         \
}

TL_PARSE_DEFINE(tl_parse_base, 15, 0)
TL_PARSE_DEFINE(tl_parse_strong2, 16, 2)
TL_PARSE_DEFINE(tl_parse_strong3, 16, 3)
#undef TL_PARSE_DEFINE

/* One LZ4-block parse per level. Levels 5-7 share a single parse (the ladder's
 * LZ screens, not the parser, are what separate them), and 8 and 9 each run a
 * stronger parse as well and keep whichever stream is smaller, so a deeper
 * level can never write more bytes than a shallower one -- a greedy parser is
 * not monotone in its own search effort, so the ladder's ordering is made true
 * by construction here rather than hoped for from the parameters.
 *
 * `t` is >= 320 KiB of scratch: the hash table (up to 256 KiB) followed by
 * 64 KiB of staging for the stronger parse's output. */
#define TL_TABLE_BYTES (4u << 16)
#define TL_STAGE_BYTES (65536u)

static uint32_t text_lz_encode(const uint8_t *s,uint32_t n,uint8_t *dst,
                               uint32_t cap,uint8_t *t,unsigned level)
{
    uint32_t base, strong, scap;

    if (cap<9) return 0;
    base = tl_parse_base(s,n,dst,cap,t);
    if (level < 8u) return base;
    scap = cap < TL_STAGE_BYTES ? cap : TL_STAGE_BYTES;
    strong = (level >= 9u ? tl_parse_strong3 : tl_parse_strong2)(
        s,n,t+TL_TABLE_BYTES,scap,t);
    if (strong != 0u && (base == 0u || strong < base)) {
        memcpy(dst, t+TL_TABLE_BYTES, strong);
        return strong;
    }
    return base;
}
