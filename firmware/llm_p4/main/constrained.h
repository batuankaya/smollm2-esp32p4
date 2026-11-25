/*
 * constrained.h - JSON grameriyle kisitli cozumleme (firmware kopyasi).
 *
 * export/c_ref/constrained.{c,h} ile AYNI algoritma (PC referansi runt.exe -g bunu
 * kullanir); tek fark yukleme: grammar.bin bir bellek tamponundan okunur
 * (flash'a gomulu ya da SD'den okunmus). Tablo tabanli bayt-DFA:
 *   T[durum][sinif] -> sonraki durum   (sinif = cls[bayt]; DEAD = n_states)
 *   accept[durum]   -> JSON tamamlandi mi
 * Token maskesi: durum s'de token t izinli <=> t'nin baytlari s'den yurutulunce
 * DEAD'e dusmuyor. Kabul durumunda yalnizca eos izinli.
 *
 * grammar.bin formati (little-endian):
 *   "CJG1", int32 n_states, n_classes, start, elem_size(2|4), meta_len,
 *   uint8 cls[256], uint8 accept[n_states+1], T[(n_states+1)*n_classes], meta.
 */
#ifndef LLM_CONSTRAINED_H
#define LLM_CONSTRAINED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_states, n_classes, start, dead, elem_size;
    uint8_t cls[256];
    const uint8_t *accept;   /* n_states+1, tamponun icine isaret eder */
    const uint16_t *T16;     /* elem_size == 2 (hizali kopya) */
    const uint32_t *T32;     /* elem_size == 4 (hizali kopya) */
    const char *meta;
    int meta_len;
    void *table;             /* hizali T kopyasi (cg_free serbest birakir) */
} CGrammar;

#define CG_DONE (-1)         /* eos uretildi, gramer bitti */

/* data tamponu cg_free'ye kadar yasamali (accept/meta ona isaret eder). 0 = basarili */
int cg_load_buffer(CGrammar *g, const void *data, size_t size);
void cg_free(CGrammar *g);

static inline int cg_next(const CGrammar *g, int s, unsigned char b) {
    size_t i = (size_t)s * g->n_classes + g->cls[b];
    return g->elem_size == 2 ? (int)g->T16[i] : (int)g->T32[i];
}

int cg_walk(const CGrammar *g, int s, const unsigned char *p, int len);

/* izinsiz token'larin logit'i -INFINITY; izinli sayisini doner; hash: FNV-1a (Python ile ayni) */
int cg_mask_logits(const CGrammar *g, int s, unsigned char *const *piece, const int *len,
                   int vocab_size, int eos_id, float *logits, uint32_t *hash_out);

int cg_advance(const CGrammar *g, int s, int token, unsigned char *const *piece,
               const int *len, int eos_id);

#ifdef __cplusplus
}
#endif
#endif
