/* Private to block.c. Greedy parser for standard raw LZ4. No new wire bits.
 * Table offsets fit in 16 bits because the dispatcher caps n at 65536.
 * Zero slots refer to position zero, a valid match from position one on. */
static inline uint8_t *tl_ext(uint8_t *p, uint32_t x)
{
    while (x >= 255) { *p++ = 255; x -= 255; }
    *p++ = (uint8_t)x;
    return p;
}

static inline uint32_t tl_hash(const uint8_t *s, unsigned width, unsigned bits)
{
    return (uint32_t)(((zpse_load_u64le(s) << (64-8*width)) *
                       UINT64_C(0x9e3779b185ebca87)) >> (64-bits));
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

static inline uint32_t tl_parse(const uint8_t *s, uint32_t n, uint8_t *dst,
    uint32_t cap, uint8_t *table, unsigned width, unsigned bits, unsigned stride,
    int fill)
{
    uint32_t a=0, i=1, count=0;
    uint8_t *p=dst+8;
    memset(table,0,(fill==3?4u:2u)<<bits);
    while (i+12 <= n) {
        uint32_t h=2*tl_hash(s+i,width,bits), r=zpse_load_u16le(table+h);
        uint32_t prev=fill==3?zpse_load_u16le(table+h+131072):0;
        if (fill==3) zpse_store_u16le(table+h+131072,(uint16_t)r);
        zpse_store_u16le(table+h,(uint16_t)i);
        if (zpse_load_u32le(s+r) != zpse_load_u32le(s+i)) {
            i+=stride;
            continue;
        }
        uint32_t d=i-r, end=tl_end(s,n,i,d);
        if (fill==3) {
            uint32_t alt=prev;
            if (zpse_load_u32le(s+alt)==zpse_load_u32le(s+i)) {
                uint32_t other=tl_end(s,n,i,i-alt);
                if (other>end) { d=i-alt; end=other; }
            }
            if (i+13<=n && end-i<32) {
                uint32_t q=zpse_load_u16le(table+2*tl_hash(s+i+1,width,bits));
                if (zpse_load_u32le(s+q)==zpse_load_u32le(s+i+1) &&
                    tl_end(s,n,i+1,i+1-q)>end+1) { ++i; continue; }
            }
        }
        while (i>a && i>d && s[i-1]==s[i-d-1]) --i;
        uint32_t ll=i-a, ml=end-i-4;
        /* Bound both length extensions before writing anything. */
        if (cap-(uint32_t)(p-dst)<ll+5+ll/255+ml/255) return 0;
        *p++=(uint8_t)(((ll<15?ll:15)<<4) | (ml<15?ml:15));
        if (ll>=15) p=tl_ext(p,ll-15);
        if (ll<=8 && cap-(uint32_t)(p-dst)>=8) memcpy(p,s+a,8);
        else memcpy(p,s+a,ll);
        p+=ll;
        zpse_store_u16le(p,(uint16_t)d); p+=2;
        if (ml>=15) p=tl_ext(p,ml-15);
        ++count;
        if (fill && end+8<=n) {
            for (uint32_t j=fill>=2 && end-i<40?i+1:end-2;j<end;++j)
                zpse_store_u16le(table+2*tl_hash(s+j,width,bits),(uint16_t)j);
        }
        a=i=end;
    }
    uint32_t tail=n-a;
    if (!count || cap-(uint32_t)(p-dst)<tail+2+tail/255) return 0;
    *p++=(uint8_t)((tail<15?tail:15)<<4);
    if (tail>=15) p=tl_ext(p,tail-15);
    memcpy(p,s+a,tail);
    zpse_store_u32le(dst,n);
    zpse_store_u32le(dst+4,count);
    return (uint32_t)(p-dst)+tail;
}

/* The level 5-7 parse, specialized: (width 5, bits 15, stride 1, fill 0) is
 * the single most-paid-for loop in the codec on text -- every full-size block
 * runs it once, and the levels below 8 run nothing else. With the four
 * arguments fixed the fill/stride arms and the fill==3 record are compile-time
 * dead, which is worth 12-20% over the generic loop (measured on this device:
 * dickens 278 -> 311 MB/s, html 641 -> 773, json 435 -> 590, logs 610 -> 710
 * with byte-identical output on every block of all four corpora).
 *
 * Byte identity is by construction, not by hope: the body below is
 * tl_parse's fill==0 path with the arguments substituted, and the encoder
 * still calls the generic form for every other level. tests/suites/test_parity
 * pins the three-build digest. */
static uint32_t tl_parse_f0(const uint8_t *s, uint32_t n, uint8_t *dst,
                            uint32_t cap, uint8_t *table)
{
    uint32_t a = 0, i = 1, count = 0;
    uint8_t *p = dst + 8;

    memset(table, 0, 2u << 15);
    while (i + 12 <= n) {
        uint32_t h = 2u * tl_hash(s + i, 5, 15);
        uint32_t r = zpse_load_u16le(table + h);
        zpse_store_u16le(table + h, (uint16_t)i);
        if (zpse_load_u32le(s + r) != zpse_load_u32le(s + i)) {
            i++;
            continue;
        }
        {
            uint32_t d = i - r, end = tl_end(s, n, i, d);
            while (i > a && i > d && s[i - 1] == s[i - d - 1]) --i;
            {
                uint32_t ll = i - a, ml = end - i - 4;
                if (cap - (uint32_t)(p - dst) < ll + 5 + ll / 255 + ml / 255)
                    return 0;
                *p++ = (uint8_t)(((ll < 15 ? ll : 15) << 4) |
                                 (ml < 15 ? ml : 15));
                if (ll >= 15) p = tl_ext(p, ll - 15);
                if (ll <= 8 && cap - (uint32_t)(p - dst) >= 8)
                    memcpy(p, s + a, 8);
                else
                    memcpy(p, s + a, ll);
                p += ll;
                zpse_store_u16le(p, (uint16_t)d);
                p += 2;
                if (ml >= 15) p = tl_ext(p, ml - 15);
                ++count;
                a = i = end;
            }
        }
    }
    {
        uint32_t tail = n - a;
        if (!count || cap - (uint32_t)(p - dst) < tail + 2 + tail / 255)
            return 0;
        *p++ = (uint8_t)((tail < 15 ? tail : 15) << 4);
        if (tail >= 15) p = tl_ext(p, tail - 15);
        memcpy(p, s + a, tail);
        zpse_store_u32le(dst, n);
        zpse_store_u32le(dst + 4, count);
        return (uint32_t)(p - dst) + tail;
    }
}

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
    unsigned fill;

    if (cap<9) return 0;
    base = tl_parse_f0(s,n,dst,cap,t);
    if (level < 8u) return base;
    fill = level >= 9u ? 3u : 2u;
    scap = cap < TL_STAGE_BYTES ? cap : TL_STAGE_BYTES;
    strong = tl_parse(s,n,t+TL_TABLE_BYTES,scap,t,5,16,1,(int)fill);
    if (strong != 0u && (base == 0u || strong < base)) {
        memcpy(dst, t+TL_TABLE_BYTES, strong);
        return strong;
    }
    return base;
}
