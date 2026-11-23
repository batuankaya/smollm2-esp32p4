/* JSON grameriyle kisitli cozumleme. Aciklama: constrained.h */
#include "constrained.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined _WIN32
#include <windows.h>
double cg_now_us(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e6 / (double)f.QuadPart;
}
#elif defined ESP_PLATFORM
#include "esp_timer.h"
double cg_now_us(void) { return (double)esp_timer_get_time(); }
#else
#include <time.h>
double cg_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
#endif

int cg_load(CGrammar *g, const char *path) {
    memset(g, 0, sizeof(*g));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "gramer acilamadi: %s\n", path); return -1; }
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(size);
    if (!b || fread(b, 1, size, f) != (size_t)size) { fclose(f); free(b); return -1; }
    fclose(f);
    int32_t h[5];
    if (size < 24 + 256 || memcmp(b, "CJG1", 4)) { fprintf(stderr, "gramer magic hatali\n"); free(b); return -1; }
    memcpy(h, b + 4, sizeof(h));
    g->n_states = h[0]; g->n_classes = h[1]; g->start = h[2]; g->elem_size = h[3]; g->meta_len = h[4];
    g->dead = g->n_states;
    size_t off = 24;
    memcpy(g->cls, b + off, 256); off += 256;
    g->accept = b + off; off += (size_t)g->n_states + 1;
    size_t tsz = (size_t)(g->n_states + 1) * g->n_classes * g->elem_size;
    if ((g->elem_size != 2 && g->elem_size != 4) || off + tsz + g->meta_len != (size_t)size) {
        fprintf(stderr, "gramer dosya boyutu tutarsiz\n"); free(b); return -1;
    }
    /* T hizalanmamis olabilir (off tek sayi olabilir): ayri, hizali kopya */
    void *t = malloc(tsz);
    memcpy(t, b + off, tsz);
    if (g->elem_size == 2) g->T16 = t; else g->T32 = t;
    off += tsz;
    g->meta = (const char *)b + off;
    g->blob = b;
    return 0;
}

void cg_free(CGrammar *g) {
    free((void *)(g->elem_size == 2 ? (const void *)g->T16 : (const void *)g->T32));
    free(g->blob);
    memset(g, 0, sizeof(*g));
}

int cg_walk(const CGrammar *g, int s, const unsigned char *p, int len) {
    for (int i = 0; i < len; i++) {
        s = cg_next(g, s, p[i]);
        if (s == g->dead) return s;
    }
    return s;
}

int cg_mask_logits(const CGrammar *g, int s, unsigned char *const *piece, const int *len,
                   int vocab_size, int eos_id, float *logits, uint32_t *hash_out) {
    int n = 0;
    uint32_t h = 2166136261u;
    for (int t = 0; t < vocab_size; t++) {
        int ok;
        if (t == eos_id) ok = g->accept[s];
        else ok = len[t] > 0 && cg_walk(g, s, piece[t], len[t]) != g->dead;
        if (ok) { n++; h = (h ^ (uint32_t)t) * 16777619u; }
        else logits[t] = -INFINITY;
    }
    if (hash_out) *hash_out = h;
    return n;
}

int cg_advance(const CGrammar *g, int s, int token, unsigned char *const *piece,
               const int *len, int eos_id) {
    if (token == eos_id) return CG_DONE;
    return cg_walk(g, s, piece[token], len[token]);
}
