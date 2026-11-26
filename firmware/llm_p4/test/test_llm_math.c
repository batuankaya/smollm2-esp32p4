/*
 * test_llm_math.c - llm_math.h dogruluk testi + platform libm'inin bit bagimliligi kaniti.
 *   derle: gcc -O2 -ffp-contract=off -std=gnu11 -o test_llm_math test_llm_math.c -lm
 * Cikti (CSV benzeri satirlar): fonksiyon, aralik, n, max_ulp (llm_*), libm ile ayni bit orani.
 * Referans: cift duyarli libm (exp/sin/cos/pow) float'a yuvarlanmis (neredeyse dogru yuvarlama).
 */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../main/llm_math.h"

static int32_t ord(float f) { int32_t i; memcpy(&i, &f, 4); return i < 0 ? (int32_t)0x80000000 - i : i; }
static double ulp_err(float a, float b) { return fabs((double)ord(a) - (double)ord(b)); }

typedef struct { double max_ulp_det, max_ulp_libm; long n, same_det, same_libm; } Acc;
static void add(Acc *a, float det, float libm, float ref) {
    double e1 = ulp_err(det, ref), e2 = ulp_err(libm, ref);
    if (e1 > a->max_ulp_det) a->max_ulp_det = e1;
    if (e2 > a->max_ulp_libm) a->max_ulp_libm = e2;
    a->n++;
    a->same_det += det == ref;
    a->same_libm += libm == ref;
}
static void report(const char *name, const char *range, const Acc *a) {
    printf("%-6s %-22s n=%ld  llm_*: max %.0f ulp, referansla ayni %.2f%%  |  libm: max %.0f ulp, referansla ayni %.2f%%\n",
           name, range, a->n, a->max_ulp_det, 100.0 * a->same_det / a->n, a->max_ulp_libm, 100.0 * a->same_libm / a->n);
}

int main(void) {
    srand(1);
    Acc a = {0};
    for (long i = 0; i < 2000000; i++) { // softmax girdileri x - max <= 0 ve SiLU -val
        float x = -30.0f * (float)rand() / RAND_MAX;
        add(&a, llm_expf(x), expf(x), (float)exp((double)x));
    }
    report("expf", "[-30,0]", &a);
    memset(&a, 0, sizeof a);
    for (long i = 0; i < 2000000; i++) {
        float x = -20.0f + 40.0f * (float)rand() / RAND_MAX;
        add(&a, llm_expf(x), expf(x), (float)exp((double)x));
    }
    report("expf", "[-20,20]", &a);
    memset(&a, 0, sizeof a);
    for (long i = 0; i < 2000000; i++) { // RoPE acilari: pos * inv_freq, pos<=512
        float x = 512.0f * (float)rand() / RAND_MAX;
        add(&a, llm_sinf(x), sinf(x), (float)sin((double)x));
    }
    report("sinf", "[0,512]", &a);
    memset(&a, 0, sizeof a);
    for (long i = 0; i < 2000000; i++) {
        float x = 512.0f * (float)rand() / RAND_MAX;
        add(&a, llm_cosf(x), cosf(x), (float)cos((double)x));
    }
    report("cosf", "[0,512]", &a);
    // mutlak hata (sin/cos sifira yakin goreli ulp yaniltici olabilir)
    double mabs = 0;
    for (long i = 0; i < 2000000; i++) {
        float x = 512.0f * (float)rand() / RAND_MAX;
        double e1 = fabs((double)llm_sinf(x) - sin((double)x)), e2 = fabs((double)llm_cosf(x) - cos((double)x));
        if (e1 > mabs) mabs = e1;
        if (e2 > mabs) mabs = e2;
    }
    printf("sin/cos [0,512] max MUTLAK hata (llm_*): %.3g\n", mabs);
    // RoPE inv_freq: tum theta/head_size kombinasyonlari (SmolLM2: theta=100000, hs=64; 10000 de)
    Acc p = {0};
    float thetas[3] = {10000.0f, 100000.0f, 1000000.0f};
    for (int t = 0; t < 3; t++)
        for (int hs = 16; hs <= 128; hs += 16)
            for (int j = 0; j < hs / 2; j++) {
                float e = (float)(2 * j) / (float)hs;
                float det = llm_inv_pow(thetas[t], e), libm = 1.0f / powf(thetas[t], e);
                float ref = (float)(1.0 / pow((double)thetas[t], (double)e));
                add(&p, det, libm, ref);
            }
    report("invpow", "theta x head_size", &p);
    return 0;
}
