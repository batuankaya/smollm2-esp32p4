/*
 * llm_math.h - platformdan bagimsiz, deterministik expf / sinf / cosf / pow.
 *
 * NEDEN: libm'in expf/sinf/cosf/powf sonuclari son bitte kutuphaneye baglidir (ESP'de newlib,
 * PC'de mingw/msvcrt). Hat B (serbest metin, gramersiz, keskin olmayan dagilim) kartta PC'den
 * ayrisiyordu; bu dosyadaki fonksiyonlar yalnizca IEEE temel islemleri (+ - * / ve
 * int<->float donusumu, bit kopyalama) kullanir, yani ayni derleyici ayarlariyla (FMA birlestirme
 * KAPALI: -ffp-contract=off) her platformda AYNI BITI verir.
 *
 * Dogruluk: expf/sinf/cosf ~1-2 ulp (goreli ~1e-7), pow double ile ~1e-15. Model icin yeterli;
 * onemli olan her yerde ayni bit. Kullananlar: firmware main/llm.c (ternary yolu) ve
 * export/c_ref/runt.c (PC referansi). fp32 v0 yolu (run.c ile karsilastirma) libm'de kalir.
 * Algoritmalar: expf/sinf/cosf Cephes (Moshier) sade surumleri; log/exp double: Taylor + aralik indirgeme.
 */
#ifndef LLM_MATH_H
#define LLM_MATH_H

#include <stdint.h>
#include <string.h>

// Kartta FMA birlestirme (-ffp-contract=off, CONFIG_LLM_STRICT_FP) kapaliysa sonuclar PC'den ayrisir.
#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#if !CONFIG_LLM_STRICT_FP
#error "llm_math.h: CONFIG_LLM_STRICT_FP kapali; PC ile bit-bit ayni sonuc icin acik olmali (-ffp-contract=off)"
#endif
// double islemleri rvfplib (ROM) ile yapilirsa IEEE-754 ile birebir olmaz; PC ile ayni sonuc icin GCC kutuphanesi sart
#if defined(CONFIG_COMPILER_FLOAT_LIB_FROM_RVFPLIB) && CONFIG_COMPILER_FLOAT_LIB_FROM_RVFPLIB
#error "llm_math.h: CONFIG_COMPILER_FLOAT_LIB_FROM_RVFPLIB acik; double islemleri IEEE olmayan ROM rvfplib'e gider ve PC ile bit-bit ayni sonuc bozulur. CONFIG_COMPILER_FLOAT_LIB_FROM_GCCLIB=y kullan"
#endif
#endif

static inline float llm_pow2i(int n) { // 2^n, n in [-126, 127]
    uint32_t b = (uint32_t)(n + 127) << 23;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static inline float llm_expf(float x) {
    if (x != x) return x; // NaN: (int) donusumu tanimsiz davranis olmasin
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float fn = x * 1.44269504088896341f;
    int n = (int)(fn + (fn >= 0.0f ? 0.5f : -0.5f)); // en yakin tamsayi (yarim sifirdan uzak); (int) kesme IEEE-tanimli
    float nf = (float)n;
    float r = (x - nf * 0.693359375f) - nf * (-2.12194440e-4f); // Cody-Waite: 0.693359375 * n tam
    float z = r * r;
    float p = ((((1.9875691500E-4f * r + 1.3981999507E-3f) * r + 8.3334519073E-3f) * r + 4.1665795894E-2f) * r
               + 1.6666665459E-1f) * r + 5.0000001201E-1f;
    float y = p * z + r + 1.0f;
    return y * llm_pow2i(n);
}

// sin/cos: Cephes sinf/cosf (|x| < ~8192 icin ~1e-7 mutlak hata; burada |x| <= seq_len*1 rad)
static inline float llm_sincos_core(float x, int want_cos) {
    if (x != x) return x; // NaN
    if (x > 1.0e6f || x < -1.0e6f) return want_cos ? 1.0f : 0.0f; // aralik disi: (int) tasmasi olmasin (RoPE'ta |x| <= seq_len)
    int sign = 1;
    if (x < 0.0f) { x = -x; if (!want_cos) sign = -1; }
    int j = (int)(x * 1.27323954473516f); // x / (pi/4)
    float y = (float)j;
    if (j & 1) { j++; y += 1.0f; }
    j &= 7;
    if (j > 3) { sign = -sign; j -= 4; }
    if (want_cos && j > 1) sign = -sign;
    float z = ((x - y * 0.78515625f) - y * 2.4187564849853515625e-4f) - y * 3.77489497744594108e-8f;
    float zz = z * z;
    float r;
    int use_sin_poly = want_cos ? (j == 1 || j == 2) : !(j == 1 || j == 2);
    if (use_sin_poly)
        r = (((-1.9515295891E-4f * zz + 8.3321608736E-3f) * zz - 1.6666654611E-1f) * zz * z) + z;
    else
        r = (((2.443315711809948E-005f * zz - 1.388731625493765E-003f) * zz + 4.166664568298827E-002f) * zz * zz)
            - 0.5f * zz + 1.0f;
    return sign < 0 ? -r : r;
}
static inline float llm_sinf(float x) { return llm_sincos_core(x, 0); }
static inline float llm_cosf(float x) { return llm_sincos_core(x, 1); }

// x^y, x > 0, double (RoPE frekanslari: modeli yuklerken bir kez). ln x = e*ln2 + 2*atanh((m-1)/(m+1)),
// exp(t) = 2^n * Taylor(r). Yalnizca + - * / ve bit islemleri.
static inline double llm_log_d(double x) {
    uint64_t b;
    memcpy(&b, &x, 8);
    int e = (int)((b >> 52) & 0x7ff) - 1023;
    b = (b & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
    double m;
    memcpy(&m, &b, 8);
    if (m > 1.4142135623730951) { m *= 0.5; e += 1; }
    double s = (m - 1.0) / (m + 1.0), s2 = s * s;
    double p = 0.0;
    for (int k = 15; k >= 0; k--) p = p * s2 + 1.0 / (double)(2 * k + 1);
    return (double)e * 0.6931471805599453 + 2.0 * s * p;
}
static inline double llm_exp_d(double t) { // |t| < 700
    double nd = t * 1.4426950408889634;
    int n = (int)(nd + (nd >= 0.0 ? 0.5 : -0.5));
    double r = (t - (double)n * 6.93147180369123816490e-01) - (double)n * 1.90821492927058770002e-10;
    double term = 1.0, sum = 1.0;
    for (int k = 1; k <= 20; k++) { term = term * r / (double)k; sum += term; }
    uint64_t b = (uint64_t)(n + 1023) << 52;
    double sc;
    memcpy(&sc, &b, 8);
    return sum * sc;
}
// 1 / theta^e (float): HF inv_freq = 1 / theta^(2j/head_size); eski kod 1.0f / powf(theta, e)
static inline float llm_inv_pow(float theta, float e) {
    return 1.0f / (float)llm_exp_d((double)e * llm_log_d((double)theta));
}

#endif // LLM_MATH_H
