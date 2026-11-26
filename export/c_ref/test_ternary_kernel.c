/*
 * runt.c cekirdek birim testi: quantize_act + matmul_ternary (+ fp32 yolu).
 * eval/test_ternary_kernel.py girdi dosyasini uretir ve ciktiyi PyTorch
 * (train/ternary.py act_quant_int8 + tamsayi matmul) ile karsilastirir.
 *
 * Kullanim: test_ternary_kernel girdi.bin cikti.bin [row | group G [fp16] | int8]
 *   row (varsayilan, eski bicim): int32 n, d, n_cases; float s[d]; uint8 p[d*n/4]; n_cases kez float x[n]
 *   group G (v4 grup olcegi):     int32 n, d, n_cases; float s[d*ng]; uint8 p[d*n/4]; x...  (ng = ceil(n/G))
 *   group G fp16:                 ayni, ama s yerine uint16 sh[d*ng] (IEEE fp16 olcekler, half_to_float)
 *   int8 (v4 int8 katman):        int32 n, d, n_cases; float s[d]; int8 q[d*n]; x...
 * Cikti: n_cases kez: float x_s; int8 q[n]; float y_int8[d]; float y_f32[d]
 * (group/int8: runt.c'nin matvec_q / matvec_f dagiticilari uzerinden)
 */
#define RUNT_NO_MAIN
#include "runt.c"

int main(int argc, char **argv) {
    if (argc < 3 || argc > 6) {
        fprintf(stderr, "kullanim: %s girdi.bin cikti.bin [row | group G [fp16] | int8]\n", argv[0]);
        return 1;
    }
    int mode = 0, gs = 0, fp16 = 0; /* 0 row, 1 group, 2 int8 */
    if (argc >= 4 && !strcmp(argv[3], "group")) {
        if (argc < 5) { fprintf(stderr, "group G gerekli\n"); return 1; }
        mode = 1; gs = atoi(argv[4]);
        if (argc == 6) {
            if (strcmp(argv[5], "fp16")) { fprintf(stderr, "bilinmeyen secenek %s\n", argv[5]); return 1; }
            fp16 = 1;
        }
        if (gs <= 0 || gs % 16) { fprintf(stderr, "G 16'nin kati olmali\n"); return 1; }
    } else if (argc >= 4 && !strcmp(argv[3], "int8")) mode = 2;
    else if (argc >= 4 && strcmp(argv[3], "row")) { fprintf(stderr, "bilinmeyen mod %s\n", argv[3]); return 1; }
    long sz;
    unsigned char *buf = read_whole_file(argv[1], &sz), *ptr = buf;
    int n, d, nc;
    memcpy(&n, ptr, 4); memcpy(&d, ptr + 4, 4); memcpy(&nc, ptr + 8, 4); ptr += 12;
    TernaryTensor w;
    memset(&w, 0, sizeof(w));
    if (mode == 0) ptr = (unsigned char *)map_ternary(&w, ptr, d, n);
    else if (mode == 1) {
        int ng = (n + gs - 1) / gs;
        if (fp16) { w.sh = (const uint16_t *)ptr; ptr += (size_t)d * ng * 2; }
        else { w.s = (const float *)ptr; ptr += (size_t)d * ng * 4; }
        w.p = (const uint8_t *)ptr; ptr += (size_t)d * (n / 4);
        w.gs = gs;
    } else {
        w.s = (const float *)ptr; ptr += (size_t)d * 4;
        w.q = (const int8_t *)ptr; ptr += (size_t)d * n;
    }
    init_trit_lut();
    int8_t *q = malloc(n);
    float *y = malloc((size_t)d * 4), *y2 = malloc((size_t)d * 4);
    FILE *f = fopen(argv[2], "wb");
    for (int c = 0; c < nc; c++) {
        const float *x = (const float *)ptr; ptr += (size_t)n * 4;
        float xs = quantize_act(q, x, n, 1e-5f);
        if (mode == 0) {
            matmul_ternary(y, q, xs, &w, n, d);
            matmul_ternary_f32(y2, x, &w, n, d);
        } else {
            matvec_q(y, q, xs, &w, n, d);
            matvec_f(y2, x, &w, n, d);
        }
        fwrite(&xs, 4, 1, f); fwrite(q, 1, n, f); fwrite(y, 4, d, f); fwrite(y2, 4, d, f);
    }
    fclose(f);
    if (ptr - buf != sz) { fprintf(stderr, "girdi boyutu uyusmuyor\n"); return 1; }
    free(q); free(y); free(y2); free(buf);
    return 0;
}
