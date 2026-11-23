/*
 * JSON grameriyle kisitli cozumleme (constrained decoding), C tarafi.
 *
 * Gramer PC'de eval/constrained.py ile train/schema.py'den uretilir ve
 * grammar.bin olarak yazilir: bayt duzeyinde, tablo tabanli bir DFA.
 *   T[durum][sinif] -> sonraki durum   (sinif = cls[bayt]; DEAD = n_states)
 *   accept[durum]   -> JSON tamamlandi mi (kabul durumlarinin devami yok)
 * Token maskesi: durum s'de token t izinli <=> t'nin baytlari s'den
 * yurutulunce DEAD'e dusmuyor. Kabul durumunda yalnizca eos izinli.
 *
 * Bellek (SmolLM2 v1.1 gramerinde ~1.9k durum x 47 sinif):
 *   tablo (n_states+1)*n_classes*2 bayt (~172 KiB, uint16) + accept + 256 bayt.
 *   Adim basina dinamik bellek YOK; token baytlari tokenizer'dan okunur.
 *   ESP'de tablo flash'ta const dizi (constrained.py --c_header) ya da
 *   PSRAM'e yuklenen grammar.bin olabilir. Durum = tek bir int.
 *
 * grammar.bin formati (little-endian):
 *   "CJG1", int32 n_states, n_classes, start, elem_size(2|4), meta_len,
 *   uint8 cls[256], uint8 accept[n_states+1], T[(n_states+1)*n_classes],
 *   meta (JSON, sema etiketi/hash).
 */
#ifndef C_REF_CONSTRAINED_H
#define C_REF_CONSTRAINED_H

#include <stdint.h>

typedef struct {
    int n_states, n_classes, start, dead, elem_size;
    uint8_t cls[256];
    const uint8_t *accept;   /* n_states+1 */
    const uint16_t *T16;     /* elem_size == 2 */
    const uint32_t *T32;     /* elem_size == 4 */
    const char *meta;        /* meta_len bayt, '\0' ile bitmez olabilir */
    int meta_len;
    void *blob;              /* dosyadan okunan tek blok (cg_free serbest birakir) */
} CGrammar;

#define CG_DONE (-1)         /* eos uretildi, gramer bitti */

int cg_load(CGrammar *g, const char *path);           /* 0 = basarili */
void cg_free(CGrammar *g);

static inline int cg_next(const CGrammar *g, int s, unsigned char b) {
    size_t i = (size_t)s * g->n_classes + g->cls[b];
    return g->elem_size == 2 ? (int)g->T16[i] : (int)g->T32[i];
}
static inline int cg_accepting(const CGrammar *g, int s) { return s >= 0 && g->accept[s]; }

/* bayt dizisini yurut; olurse g->dead doner */
int cg_walk(const CGrammar *g, int s, const unsigned char *p, int len);

/*
 * Durum s icin izinsiz token'larin logit'ini -INFINITY yapar. Izinli token
 * sayisini dondurur. hash_out != NULL ise izinli id'ler uzerinde FNV-1a
 * (Python constrained.mask_hash ile ayni) yazilir.
 */
int cg_mask_logits(const CGrammar *g, int s, unsigned char *const *piece, const int *len,
                   int vocab_size, int eos_id, float *logits, uint32_t *hash_out);

/* secilen token'dan sonra yeni durum (eos -> CG_DONE) */
int cg_advance(const CGrammar *g, int s, int token, unsigned char *const *piece,
               const int *len, int eos_id);

double cg_now_us(void);  /* yuksek cozunurluklu saat (mikrosaniye) */

#endif
