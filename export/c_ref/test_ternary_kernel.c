/*
 * runt.c cekirdek birim testi: quantize_act + matmul_ternary (+ fp32 yolu).
 * eval/test_ternary_kernel.py girdi dosyasini uretir ve ciktiyi PyTorch
 * (train/ternary.py act_quant_int8 + tamsayi matmul) ile karsilastirir.
 *
 * Girdi (little-endian): int32 n, d, n_cases; float s[d]; uint8 p[d*n/4];
 *                        n_cases kez float x[n]
 * Cikti: n_cases kez: float x_s; int8 q[n]; float y_int8[d]; float y_f32[d]
 */
#define RUNT_NO_MAIN
#include "runt.c"

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "kullanim: %s girdi.bin cikti.bin\n", argv[0]); return 1; }
    long sz;
    unsigned char *buf = read_whole_file(argv[1], &sz), *ptr = buf;
    int n, d, nc;
    memcpy(&n, ptr, 4); memcpy(&d, ptr + 4, 4); memcpy(&nc, ptr + 8, 4); ptr += 12;
    TernaryTensor w;
    ptr = (unsigned char *)map_ternary(&w, ptr, d, n);
    init_trit_lut();
    int8_t *q = malloc(n);
    float *y = malloc((size_t)d * 4), *y2 = malloc((size_t)d * 4);
    FILE *f = fopen(argv[2], "wb");
    for (int c = 0; c < nc; c++) {
        const float *x = (const float *)ptr; ptr += (size_t)n * 4;
        float xs = quantize_act(q, x, n, 1e-5f);
        matmul_ternary(y, q, xs, &w, n, d);
        matmul_ternary_f32(y2, x, &w, n, d);
        fwrite(&xs, 4, 1, f); fwrite(q, 1, n, f); fwrite(y, 4, d, f); fwrite(y2, 4, d, f);
    }
    fclose(f);
    if (ptr - buf != sz) { fprintf(stderr, "girdi boyutu uyusmuyor\n"); return 1; }
    free(q); free(y); free(y2); free(buf);
    return 0;
}
