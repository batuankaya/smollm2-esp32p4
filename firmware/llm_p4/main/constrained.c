/* JSON grameriyle kisitli cozumleme (firmware). Aciklama: constrained.h
 * Algoritma export/c_ref/constrained.c ile birebir ayni; yalnizca yukleme tampondan. */
#include "constrained.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "llm.h" /* llm_alloc_large / llm_free */

int cg_load_buffer(CGrammar *g, const void *data, size_t size) {
    memset(g, 0, sizeof(*g));
    const unsigned char *b = data;
    int32_t h[5];
    if (size < 24 + 256 || memcmp(b, "CJG1", 4)) { fprintf(stderr, "gramer magic hatali\n"); return -1; }
    memcpy(h, b + 4, sizeof(h));
    g->n_states = h[0]; g->n_classes = h[1]; g->start = h[2]; g->elem_size = h[3]; g->meta_len = h[4];
    g->dead = g->n_states;
    size_t off = 24;
    memcpy(g->cls, b + off, 256); off += 256;
    g->accept = b + off; off += (size_t)g->n_states + 1;
    size_t tsz = (size_t)(g->n_states + 1) * g->n_classes * g->elem_size;
    if ((g->elem_size != 2 && g->elem_size != 4) || off + tsz + g->meta_len != size) {
        fprintf(stderr, "gramer dosya boyutu tutarsiz\n");
        return -1;
    }
    /* T hizalanmamis olabilir (off tek sayi olabilir): ayri, hizali kopya */
    void *t = llm_alloc_large(tsz);
    if (!t) { fprintf(stderr, "gramer tablosu icin %u bayt yok\n", (unsigned)tsz); return -2; }
    memcpy(t, b + off, tsz);
    g->table = t;
    if (g->elem_size == 2) g->T16 = t; else g->T32 = t;
    off += tsz;
    g->meta = (const char *)b + off;
    return 0;
}

void cg_free(CGrammar *g) {
    if (g->table) llm_free(g->table);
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
