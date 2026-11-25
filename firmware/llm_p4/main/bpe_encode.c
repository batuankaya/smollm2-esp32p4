/*
 * bpe_encode.c - bkz. bpe_encode.h. Hem ESP-IDF'te hem PC'de (test/host_assistant.c) derlenir.
 */
#include "bpe_encode.h"

#include <stdlib.h>
#include <string.h>

enum { CL_L, CL_N, CL_S, CL_O };

typedef struct { uint32_t lo, hi; uint8_t cls; } Range;

// ASCII disi kod noktalari: listede olmayan her sey harf (L) sayilir.
static const Range k_ranges[] = {
    {0x0085, 0x0085, CL_S}, {0x00A0, 0x00A0, CL_S},
    {0x00A1, 0x00A9, CL_O}, {0x00AB, 0x00B1, CL_O}, {0x00B2, 0x00B3, CL_N}, {0x00B4, 0x00B4, CL_O},
    {0x00B6, 0x00B8, CL_O}, {0x00B9, 0x00B9, CL_N}, {0x00BB, 0x00BB, CL_O}, {0x00BC, 0x00BE, CL_N},
    {0x00BF, 0x00BF, CL_O}, {0x00D7, 0x00D7, CL_O}, {0x00F7, 0x00F7, CL_O},
    {0x02C2, 0x02C5, CL_O}, {0x02D2, 0x02DF, CL_O}, {0x02E5, 0x02EB, CL_O}, {0x02ED, 0x02ED, CL_O},
    {0x02EF, 0x036F, CL_O},                       // birlesik isaretler (Mn): harf degil
    {0x0483, 0x0489, CL_O}, {0x0591, 0x05C7, CL_O}, {0x0660, 0x0669, CL_N}, {0x06F0, 0x06F9, CL_N},
    {0x0966, 0x096F, CL_N},
    {0x1680, 0x1680, CL_S}, {0x2000, 0x200A, CL_S}, {0x200B, 0x2027, CL_O}, {0x2028, 0x2029, CL_S},
    {0x202A, 0x202E, CL_O}, {0x202F, 0x202F, CL_S}, {0x2030, 0x205E, CL_O}, {0x205F, 0x205F, CL_S},
    {0x2060, 0x206F, CL_O}, {0x2070, 0x2070, CL_N}, {0x2074, 0x2079, CL_N}, {0x207A, 0x207E, CL_O},
    {0x2080, 0x2089, CL_N}, {0x208A, 0x208E, CL_O}, {0x20A0, 0x20FF, CL_O}, {0x2100, 0x2101, CL_O},
    {0x2103, 0x2106, CL_O}, {0x2108, 0x2109, CL_O}, {0x2114, 0x2114, CL_O}, {0x2116, 0x2118, CL_O},
    {0x211E, 0x2123, CL_O}, {0x2125, 0x2125, CL_O}, {0x2127, 0x2127, CL_O}, {0x2129, 0x2129, CL_O},
    {0x212E, 0x212E, CL_O}, {0x213A, 0x213B, CL_O}, {0x2140, 0x2144, CL_O}, {0x214A, 0x214D, CL_O},
    {0x214F, 0x214F, CL_O}, {0x2150, 0x2182, CL_N}, {0x2185, 0x2189, CL_N}, {0x218A, 0x245F, CL_O},
    {0x2460, 0x249B, CL_N}, {0x249C, 0x24E9, CL_O}, {0x24EA, 0x24FF, CL_N}, {0x2500, 0x2775, CL_O},
    {0x2776, 0x2793, CL_N}, {0x2794, 0x2BFF, CL_O}, {0x2E00, 0x2E7F, CL_O},
    {0x3000, 0x3000, CL_S}, {0x3001, 0x3004, CL_O}, {0x3007, 0x3007, CL_N}, {0x3008, 0x3020, CL_O},
    {0x3021, 0x3029, CL_N}, {0x302A, 0x3030, CL_O},
    {0xD800, 0xF8FF, CL_O},                       // vekil/ozel kullanim
    {0xFE00, 0xFE0F, CL_O}, {0xFE10, 0xFE19, CL_O}, {0xFE20, 0xFE6F, CL_O}, {0xFEFF, 0xFEFF, CL_O},
    {0xFF01, 0xFF0F, CL_O}, {0xFF10, 0xFF19, CL_N}, {0xFF1A, 0xFF20, CL_O}, {0xFF3B, 0xFF40, CL_O},
    {0xFF5B, 0xFF65, CL_O}, {0xFFE0, 0xFFFF, CL_O},
    {0x1D7CE, 0x1D7FF, CL_N}, {0x1F000, 0x1F0FF, CL_O}, {0x1F100, 0x1F10C, CL_N},
    {0x1F10D, 0x1FAFF, CL_O},                     // emoji, semboller
    {0xE0000, 0xE007F, CL_O},
};

static int cp_class(uint32_t c) {
    if (c < 0x80) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return CL_L;
        if (c >= '0' && c <= '9') return CL_N;
        if (c == ' ' || (c >= '\t' && c <= '\r')) return CL_S;
        return CL_O;
    }
    int lo = 0, hi = (int)(sizeof(k_ranges) / sizeof(k_ranges[0])) - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (c < k_ranges[mid].lo) hi = mid - 1;
        else if (c > k_ranges[mid].hi) lo = mid + 1;
        else return k_ranges[mid].cls;
    }
    return CL_L;
}

// Bir UTF-8 karakterinin bayt uzunlugu ve kod noktasi; gecersiz bayt -> 1 bayt, sinif O.
static int utf8_next(const unsigned char *s, size_t n, uint32_t *cp) {
    unsigned char c = s[0];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || (size_t)len > n) { *cp = 0xFFFD; return 1; }
    uint32_t v = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xFFFD; return 1; }
        v = (v << 6) | (s[i] & 0x3F);
    }
    *cp = v;
    return len;
}

static int read_i32(const uint8_t *p) { int32_t v; memcpy(&v, p, 4); return v; }

int bpe_load(BpeEncoder *e, const void *data, size_t size) {
    const uint8_t *p = data;
    if (size < 4 + 16 + 512 || memcmp(p, "BPE1", 4) != 0) return -1;
    e->vocab_size = read_i32(p + 4);
    e->n_merges = read_i32(p + 8);
    e->im_start = read_i32(p + 12);
    e->im_end = read_i32(p + 16);
    memcpy(e->byte_id, p + 20, 512);
    if (e->n_merges < 0 || size < 532 + (size_t)e->n_merges * 8) return -2;
    e->entries = p + 532;
    return 0;
}

// (a,b) ciftinin rank'i ve sonucu; yoksa -1.
static int merge_lookup(const BpeEncoder *e, int a, int b, int *result) {
    uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
    int lo = 0, hi = e->n_merges - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        uint32_t k;
        memcpy(&k, e->entries + (size_t)mid * 8, 4);
        if (key < k) hi = mid - 1;
        else if (key > k) lo = mid + 1;
        else {
            uint16_t r, id;
            memcpy(&r, e->entries + (size_t)mid * 8 + 4, 2);
            memcpy(&id, e->entries + (size_t)mid * 8 + 6, 2);
            *result = id;
            return r;
        }
    }
    return -1;
}

// Tek on-bolme parcasinda BPE; sonucu out'a ekler.
static int bpe_piece(const BpeEncoder *e, const unsigned char *s, size_t len, int *out, int n, int cap) {
    int *sym = malloc((len ? len : 1) * sizeof(int));
    if (!sym) return -1;
    int m = 0;
    for (size_t i = 0; i < len; i++)
        if (e->byte_id[s[i]] >= 0) sym[m++] = e->byte_id[s[i]];
    for (;;) {
        int best = -1, best_rank = 1 << 30, best_id = 0;
        for (int i = 0; i + 1 < m; i++) {
            int id, r = merge_lookup(e, sym[i], sym[i + 1], &id);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; best_id = id; }
        }
        if (best < 0) break;
        sym[best] = best_id;
        memmove(sym + best + 1, sym + best + 2, (size_t)(m - best - 2) * sizeof(int));
        m--;
    }
    if (n + m > cap) { free(sym); return -1; }
    memcpy(out + n, sym, (size_t)m * sizeof(int));
    free(sym);
    return n + m;
}

int bpe_encode(const BpeEncoder *e, const char *text, size_t len, int *out, int cap) {
    const unsigned char *s = (const unsigned char *)text;
    // kod noktasi siniflari (bayt ofsetiyle)
    int nc = 0;
    int *off = malloc((len + 1) * sizeof(int));
    uint8_t *cls = malloc(len + 1);
    uint32_t *cps = malloc((len + 1) * sizeof(uint32_t));
    if (!off || !cls || !cps) { free(off); free(cls); free(cps); return -1; }
    for (size_t i = 0; i < len;) {
        uint32_t cp;
        int l = utf8_next(s + i, len - i, &cp);
        off[nc] = (int)i; cps[nc] = cp; cls[nc] = (uint8_t)cp_class(cp);
        nc++;
        i += l;
    }
    off[nc] = (int)len;

    int n = 0;
    for (int i = 0; i < nc && n >= 0;) {
        int j = i;  // parca: [i, j) kod noktasi
        uint32_t c = cps[i];
        int nx = i + 1 < nc ? cls[i + 1] : -1;
        // 1) kisaltmalar: 's 't 're 've 'm 'll 'd (kucuk harf, regex'teki gibi)
        if (c == '\'' && i + 1 < nc) {
            uint32_t a = cps[i + 1], b = i + 2 < nc ? cps[i + 2] : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) j = i + 3;
        }
        // 2-4)  ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+
        if (j == i) {
            int k = i, want = -1;
            if (c == ' ' && nx >= 0 && nx != CL_S) { k = i + 1; want = nx; }
            else if (cls[i] != CL_S) want = cls[i];
            if (want >= 0) {
                while (k < nc && cls[k] == want) k++;
                j = k;
            }
        }
        // 5-6) \s+(?!\S) | \s+
        if (j == i) {
            int k = i;
            while (k < nc && cls[k] == CL_S) k++;
            if (k == nc || k - i == 1) j = k;   // sona kadar ya da tek bosluk (\s+)
            else j = k - 1;                     // son boslugu sonraki parcaya birak
        }
        n = bpe_piece(e, s + off[i], (size_t)(off[j] - off[i]), out, n, cap);
        i = j;
    }
    free(off); free(cls); free(cps);
    return n;
}
