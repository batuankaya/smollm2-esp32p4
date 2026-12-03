/*
 * Ternary (BitNet b1.58) referans cikarim (version 3 .bin), PC'de derlenir,
 * ESP32-P4'e (firmware/llm_p4) tasinmak uzere yazildi.
 *
 * runq.c'den (o da Karpathy llama2.c runq.c'den, MIT, bkz. LICENSE_llama2c)
 * turetilmistir. Dosya formati: export/export_llama2c.py icindeki TERNARY_FORMAT.
 *
 * Sayisal tanim (train/ternary.py BitLinear ile ayni):
 *   Agirlik  W = T * w_s      T in {-1,0,+1}, w_s satir (cikis kanali) basi fp32
 *   Aktivasyon (int8, token basi absmax):
 *            x_s = max( max|x| / 127 , act_eps )
 *            X_q = clamp( rint(x / x_s), -128, 127 )
 *   Cikis    y_i = x_s * w_s[i] * sum_j X_q[j] * T[i][j]
 *                  `---- fp32 ----'   `--- int32, TAM ---'
 *
 * Version 4 (export_llama2c.py TERNARY_V4_FORMAT): v3 + iki secenek
 *   - grup olcegi: w_s[i][g], G'lik giris gruplari. SABIT toplama sirasi (firmware ile ayni):
 *        acc_g = sum_{j in g} X_q[j] * T[i][j]   (int32, TAM)
 *        sum = 0; g = 0..ng-1:  sum += (float)acc_g * w_s[i][g];   y_i = sum * x_s
 *   - karisik hassasiyet: layer_format[l] = 1 olan katmanlarin 7 matrisi int8 (satir basi olcek):
 *        y_i = (float)(sum_j X_q[j] * Q[i][j]) * (x_s * w_s[i])
 *   - fp16 grup olcegi (baslik 41 = 1): olcekler fp16 saklanir, kullanimda half_to_float ile TAM
 *     fp32'ye cevrilir (ayni fp32 deger -> fp32 saklamayla ayni sonuc, firmware ile bit-bit).
 *   v3 dosyalari aynen (ayni kodla) okunur.
 *
 * Kurallar (ESP'ye tasinabilirlik):
 *   - Skaler, tasinabilir C11. SIMD yok, double yok (zaman olcumu haric, common.h).
 *   - Model dosyasi tek blok olarak bellege okunur; calisma tamponlari da TEK bir
 *     malloc blogundan dagitilir (ESP'de bu blok PSRAM/dahili RAM'e konur).
 *   - Python ile ayni yuvarlama: torch.round "yarim -> cift"tir. C'de bunu
 *     rintf (varsayilan FE_TONEAREST modunda) verir. roundf DEGIL (o yarimi
 *     sifirdan uzaga yuvarlar: 2.5 -> 3, torch 2.5 -> 2).
 *   - Bolme: Python x / x_s yapar; burada da x[i] / s (1/s ile carpmak bir ulp
 *     farkli sonuc verip yuvarlama sinirinda farkli int8 uretebilir).
 */
#include <math.h>
#include <stdint.h>
#include "common.h"
#include "../../firmware/llm_p4/main/llm_math.h" /* firmware ile ayni deterministik expf/sinf/cosf/pow */

#ifndef RUNT_MATMUL
#define RUNT_MATMUL 1   /* 0: LUT + 4 carp-topla (en basit); 1: satiri once int8'e ac, sonra duz nokta carpim */
#endif
#define RUNT_MAX_IN 4096 /* satir tamponu (yigitta, n <= RUNT_MAX_IN; yuklemede kontrol edilir) */

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
} Config;

/* bir ternary matris (out=d satir, in=n sutun); v4'te int8 katman matrisi de (q != NULL) */
typedef struct {
    const float *s;   /* (d,) satir basi olcek w_s; gs > 0 ise (d, ng) grup olcekleri */
    const uint8_t *p; /* (d, n/4)  paketli trit'ler: 4 trit/bayt, kod = t+1   */
    const int8_t *q;  /* v4 int8 katman: (d, n) int8 (NULL: ternary)            */
    int gs;           /* v4 grup boyu G (0: satir basi olcek)                    */
    const uint16_t *sh; /* v4 fp16 grup olcekleri (d, ng) (NULL: fp32, s kullanilir) */
} TernaryTensor;

typedef struct {
    const int8_t *q; /* (rows, dim) */
    const float *s;  /* (rows,)     satir basi olcek */
} RowInt8;

typedef struct {
    const float *rms_att_weight, *rms_ffn_weight, *rms_final_weight;
    RowInt8 emb, cls;              /* cls paylasimliysa emb ile ayni */
    TernaryTensor *wq, *wk, *wv, *wo, *w1, *w2, *w3; /* her biri n_layers eleman */
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *key_cache, *value_cache;
    int8_t *xq;      /* (max(dim, hidden_dim),) int8 aktivasyon */
    float *inv_freq; /* (head_size/2,) RoPE frekanslari, acilista bir kez */
    float *rope_cs;  /* (head_size,) bu pozisyonun cos/sin ciftleri        */
    void *block;     /* hepsinin geldigi tek malloc blogu                    */
    size_t block_bytes;
} RunState;

typedef struct {
    Config config;
    float rope_theta, norm_eps, act_eps;
    int act_quant;   /* 1: int8 aktivasyon, 0: fp32 aktivasyon */
    int version, group_size, n_int8; /* v4: grup boyu (0: satir), int8 katman sayisi */
    uint8_t lfmt[128];               /* v4 katman bicimi (0 ternary, 1 int8); v3'te hep 0 */
    int scale_fp16;                  /* v4: grup olcekleri fp16 */
    TransformerWeights weights;
    TernaryTensor *tt_all; /* 7*n_layers TernaryTensor (tek malloc) */
    RunState state;
    void *data;
    long file_size;
} Transformer;

/* ------------------------------------------------------------------------- */
/* 2-bit cozme tablosu                                                        */
/*
 * Bir bayt 4 trit tasir: bayt = c0 | c1<<2 | c2<<4 | c3<<6, c_k = t_k + 1.
 * TRIT_LUT[b][k] = ((b >> 2k) & 3) - 1  -> 256 x 4 int8 = 1 KiB tablo.
 * Ic dongude kaydirma/maskeleme yerine tek tablo okumasi; ESP'de bu tablo
 * dahili SRAM'de (hatta DRAM'de) durur. Kod 3 (11b) gecersizdir; yuklemede
 * dosyada hic gecmedigi kontrol edilir.
 */
static int8_t TRIT_LUT[256][4];

static void init_trit_lut(void) {
    for (int b = 0; b < 256; b++)
        for (int k = 0; k < 4; k++) TRIT_LUT[b][k] = (int8_t)(((b >> (2 * k)) & 3) - 1);
}

/*
 * IEEE binary16 -> binary32, TAM (her fp16 degeri fp32'de birebir temsil edilir; yuvarlama yok).
 * Bit islemiyle yapilir, platformdan bagimsiz: firmware llm.c'deki half_to_float ile ayni kod.
 * Python tarafi: torch.float16 -> float32 (train/ternary.py fp16_round). Alt-normaller dahil.
 */
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, f;
    if (e == 0) {
        if (m == 0) f = sign;                         /* +-0 */
        else {                                        /* alt-normal: m * 2^-24 -> normalize et */
            e = 113;                                  /* 127 - 15 + 1 */
            while (!(m & 0x400u)) { m <<= 1; e--; }
            f = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) f = sign | 0x7f800000u | (m << 13); /* inf / nan */
    else f = sign | ((e + 112) << 23) | (m << 13);         /* normal: e - 15 + 127 */
    float r;
    memcpy(&r, &f, 4);
    return r;
}

/* grup olcegi w_s[i][g] (fp16 ya da fp32 saklanmis olabilir; ikisi de ayni fp32 degeri verir) */
static inline float grp_scale(const TernaryTensor *w, size_t k) {
    return w->sh ? half_to_float(w->sh[k]) : w->s[k];
}

/* katman l'nin bicimi; v3'te ve l >= 128'de tablo YOK -> 0 (ternary). v3 dosyalari her katman
 * sayisinda eskisi gibi okunur (tablo yalnizca v4'te, n_layers <= 128). */
#define LFMT(t_, l_) ((l_) < 128 ? (t_)->lfmt[l_] : 0)

/* ------------------------------------------------------------------------- */
/* Yukleme                                                                    */

static size_t align16(size_t n) { return (n + 15) & ~(size_t)15; }

static void malloc_run_state(RunState *s, Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int head_size = p->dim / p->n_heads;
    int maxd = p->dim > p->hidden_dim ? p->dim : p->hidden_dim;
    size_t kv = (size_t)p->n_layers * p->seq_len * kv_dim;
    /* (eleman sayisi, eleman boyutu) listesi; hepsi 16 bayt hizali tek blokta */
    size_t sizes[][2] = {
        {p->dim, 4}, {p->dim, 4}, {p->dim, 4}, {p->hidden_dim, 4}, {p->hidden_dim, 4},
        {p->dim, 4}, {kv_dim, 4}, {kv_dim, 4}, {(size_t)p->n_heads * p->seq_len, 4},
        {p->vocab_size, 4}, {kv, 4}, {kv, 4}, {maxd, 1}, {head_size / 2, 4}, {head_size, 4},
    };
    int n = sizeof(sizes) / sizeof(sizes[0]);
    size_t total = 0;
    for (int i = 0; i < n; i++) total += align16(sizes[i][0] * sizes[i][1]);
    unsigned char *b = calloc(1, total);
    if (!b) { fprintf(stderr, "malloc(%zu) basarisiz\n", total); exit(EXIT_FAILURE); }
    s->block = b; s->block_bytes = total;
    void **dst[] = {(void **)&s->x, (void **)&s->xb, (void **)&s->xb2, (void **)&s->hb, (void **)&s->hb2,
                    (void **)&s->q, (void **)&s->k, (void **)&s->v, (void **)&s->att,
                    (void **)&s->logits, (void **)&s->key_cache, (void **)&s->value_cache,
                    (void **)&s->xq, (void **)&s->inv_freq, (void **)&s->rope_cs};
    for (int i = 0; i < n; i++) { *dst[i] = b; b += align16(sizes[i][0] * sizes[i][1]); }
}

static const unsigned char *map_ternary(TernaryTensor *t, const unsigned char *ptr, int d, int n) {
    t->s = (const float *)ptr;  ptr += (size_t)d * sizeof(float);
    t->p = (const uint8_t *)ptr; ptr += (size_t)d * (n / 4);
    return ptr;
}

static void build_transformer(Transformer *t, const char *path) {
    t->data = read_whole_file(path, &t->file_size);
    if (t->file_size < 256) { fprintf(stderr, "dosya cok kucuk (%lld bayt, baslik 256)\n", (long long)t->file_size); exit(EXIT_FAILURE); }
    const unsigned char *h = t->data;
    uint32_t magic; int version;
    memcpy(&magic, h, 4); memcpy(&version, h + 4, 4);
    if (magic != 0x616b3432) { fprintf(stderr, "Bad magic number\n"); exit(EXIT_FAILURE); }
    if (version != 3 && version != 4) { fprintf(stderr, "Bad version %d, need version 3/4 (ternary)\n", version); exit(EXIT_FAILURE); }
    t->version = version;
    memcpy(&t->config, h + 8, sizeof(Config));
    int shared = h[36], wfmt = h[37], scale_mode = h[39], efmt = h[40];
    t->act_quant = h[38];
    uint32_t layer_bytes, gs = 0, i8_bytes = 0;
    memcpy(&t->act_eps, h + 44, 4); memcpy(&layer_bytes, h + 48, 4);
    memset(t->lfmt, 0, sizeof(t->lfmt));
    if (version == 4) {
        int L4;
        memcpy(&gs, h + 52, 4); memcpy(&i8_bytes, h + 56, 4); memcpy(&L4, h + 16, 4);
        if (L4 <= 0 || L4 > 128 || (gs && (gs % 16 || gs > 65536))) { fprintf(stderr, "gecersiz v4 basligi\n"); exit(EXIT_FAILURE); }
        if ((scale_mode == 2) != (gs != 0)) { fprintf(stderr, "v4: scale_mode/group_size uyusmuyor\n"); exit(EXIT_FAILURE); }
        memcpy(t->lfmt, h + 128, L4);
        for (int l = 0; l < L4; l++) if (t->lfmt[l] > 1) { fprintf(stderr, "v4: gecersiz katman bicimi\n"); exit(EXIT_FAILURE); }
        t->scale_fp16 = h[41];
        if (t->scale_fp16 > 1 || (t->scale_fp16 && !gs)) { fprintf(stderr, "v4: gecersiz scale_dtype\n"); exit(EXIT_FAILURE); }
    } else {
        t->scale_fp16 = 0;
    }
    t->group_size = (int)gs;
    if (wfmt != 1 || efmt != 1 || t->act_quant > 1) {
        fprintf(stderr, "desteklenmeyen format: weight=%d emb=%d act=%d\n", wfmt, efmt, t->act_quant); exit(EXIT_FAILURE);
    }
    if (memcmp(h + 64, "smx1", 4)) { fprintf(stderr, "v3 header uzantisi (smx1) yok\n"); exit(EXIT_FAILURE); }
    memcpy(&t->rope_theta, h + 68, 4); memcpy(&t->norm_eps, h + 72, 4);
    if (!(t->rope_theta >= 1.0f) || t->rope_theta > 1e20f) { fprintf(stderr, "gecersiz rope_theta\n"); exit(EXIT_FAILURE); }

    Config *p = &t->config;
    if (p->dim <= 0 || p->n_heads <= 0 || p->n_kv_heads <= 0 || p->n_layers <= 0 || p->seq_len <= 0
        || p->hidden_dim <= 0 || p->vocab_size <= 0 || p->dim > 16384 || p->hidden_dim > 65536
        || p->n_layers > 256 || p->n_heads > p->dim || p->vocab_size > 262144 || p->seq_len > 131072
        || p->dim % p->n_heads || p->n_heads % p->n_kv_heads) {
        fprintf(stderr, "gecersiz v3 basligi (sinir disi boyut)\n"); exit(EXIT_FAILURE);
    }
    int head_size = p->dim / p->n_heads, kv_dim = p->n_kv_heads * head_size;
    if (p->dim % 16 || p->hidden_dim % 16) { fprintf(stderr, "dim/hidden_dim 16'nin kati olmali\n"); exit(EXIT_FAILURE); }
    if (p->dim > RUNT_MAX_IN || p->hidden_dim > RUNT_MAX_IN) { fprintf(stderr, "RUNT_MAX_IN kucuk\n"); exit(EXIT_FAILURE); }

    TransformerWeights *w = &t->weights;
    const unsigned char *ptr = h + 256;
    w->rms_att_weight = (const float *)ptr;   ptr += (size_t)p->n_layers * p->dim * 4;
    w->rms_ffn_weight = (const float *)ptr;   ptr += (size_t)p->n_layers * p->dim * 4;
    w->rms_final_weight = (const float *)ptr; ptr += (size_t)p->dim * 4;
    w->emb.q = (const int8_t *)ptr; ptr += (size_t)p->vocab_size * p->dim;
    w->emb.s = (const float *)ptr;  ptr += (size_t)p->vocab_size * 4;

    t->tt_all = calloc(7 * (size_t)p->n_layers, sizeof(TernaryTensor));
    TernaryTensor **mats[7] = {&w->wq, &w->wk, &w->wv, &w->wo, &w->w1, &w->w2, &w->w3};
    for (int m = 0; m < 7; m++) *mats[m] = t->tt_all + (size_t)m * p->n_layers;
    /* (out, in) sekilleri: dosyadaki sira wq wk wv wo w1 w2 w3 */
    int shp[7][2] = {{p->dim, p->dim}, {kv_dim, p->dim}, {kv_dim, p->dim}, {p->dim, p->dim},
                     {p->hidden_dim, p->dim}, {p->dim, p->hidden_dim}, {p->hidden_dim, p->dim}};
    const unsigned char *layers_start = ptr;
    t->n_int8 = 0;
    for (int l = 0; l < p->n_layers; l++) {
        const unsigned char *ls = ptr;
        if (LFMT(t, l)) {   /* v4 int8 katman: her matris s[out] fp32, q[out][in] int8 */
            for (int m = 0; m < 7; m++) {
                TernaryTensor *tt = *mats[m] + l;
                tt->s = (const float *)ptr; ptr += (size_t)shp[m][0] * 4;
                tt->q = (const int8_t *)ptr; ptr += (size_t)shp[m][0] * shp[m][1];
            }
            t->n_int8++;
            if ((size_t)(ptr - ls) != i8_bytes) { fprintf(stderr, "int8_layer_bytes uyusmuyor\n"); exit(EXIT_FAILURE); }
            continue;
        }
        if (gs == 0) {
            for (int m = 0; m < 7; m++) ptr = map_ternary(*mats[m] + l, ptr, shp[m][0], shp[m][1]);
        } else {            /* v4 grup: s[out][ng] fp32 (ya da fp16, 4 bayta dolgulu), p[out][in/4] */
            for (int m = 0; m < 7; m++) {
                TernaryTensor *tt = *mats[m] + l;
                int ng = (shp[m][1] + (int)gs - 1) / (int)gs;
                if (t->scale_fp16) {
                    tt->sh = (const uint16_t *)ptr; ptr += ((size_t)shp[m][0] * ng * 2 + 3) & ~(size_t)3;
                } else {
                    tt->s = (const float *)ptr; ptr += (size_t)shp[m][0] * ng * 4;
                }
                tt->p = (const uint8_t *)ptr; ptr += (size_t)shp[m][0] * (shp[m][1] / 4);
                tt->gs = (int)gs;
            }
        }
        if ((size_t)(ptr - ls) != layer_bytes) { fprintf(stderr, "layer_bytes uyusmuyor\n"); exit(EXIT_FAILURE); }
    }
    const unsigned char *layers_end = ptr;
    if (shared) w->cls = w->emb;
    else {
        w->cls.q = (const int8_t *)ptr; ptr += (size_t)p->vocab_size * p->dim;
        w->cls.s = (const float *)ptr;  ptr += (size_t)p->vocab_size * 4;
    }
    /* boyut kontrolu trit taramasindan ONCE: kisa dosyada tampon disi okuma olmasin */
    if (ptr - h != t->file_size) {
        fprintf(stderr, "dosya boyutu %ld, beklenen %ld (format uyusmuyor)\n", t->file_size, (long)(ptr - h));
        exit(EXIT_FAILURE);
    }
    /* gecersiz kod (11b) kontrolu: bir baytta herhangi bir 2-bit alanin iki biti de 1 mi? */
    long n_bad = 0;
    for (int l = 0; l < p->n_layers; l++)
        for (int m = 0; m < 7; m++) {
            const TernaryTensor *tt = *mats[m] + l;
            if (!tt->p) continue;   /* int8 katman */
            size_t nb = (size_t)shp[m][0] * (shp[m][1] / 4);
            for (size_t i = 0; i < nb; i++) n_bad += ((tt->p[i] & (tt->p[i] >> 1)) & 0x55) != 0;
        }
    if (n_bad) { fprintf(stderr, "%ld baytta gecersiz trit kodu (11b)\n", n_bad); exit(EXIT_FAILURE); }
    init_trit_lut();
    malloc_run_state(&t->state, p);
    /* RoPE frekanslari bir kez (HF: inv_freq = 1 / theta^(2j/head_size), fp32) */
    for (int j = 0; j < head_size / 2; j++)
        t->state.inv_freq[j] = llm_inv_pow(t->rope_theta, (float)(2 * j) / (float)head_size);
    if (version == 4)
        fprintf(stderr, "v4: grup=%d (%s olcek), int8 katman %d/%d\n", t->group_size,
                t->scale_fp16 ? "fp16" : "fp32", t->n_int8, p->n_layers);
    fprintf(stderr, "v%d ternary: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d "
            "shared_cls=%d act=%s scale=%s rope_theta=%g eps=%g | agirlik %.2f MiB (katmanlar %.2f, emb %.2f), "
            "calisma blogu %.2f MiB\n",
            version, p->dim, p->hidden_dim, p->n_layers, p->n_heads, p->n_kv_heads, p->vocab_size, p->seq_len, shared,
            t->act_quant ? "int8" : "fp32", scale_mode == 2 ? "group" : scale_mode ? "tensor" : "row",
            t->rope_theta, t->norm_eps,
            t->file_size / 1048576.0, (double)(layers_end - layers_start) / 1048576.0,
            (double)((const unsigned char *)layers_start - (const unsigned char *)w->emb.q) / 1048576.0,
            t->state.block_bytes / 1048576.0);
}

/* ------------------------------------------------------------------------- */
/* Cekirdekler                                                                */

static void rmsnorm(float *o, const float *x, const float *weight, int size, float eps) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    ss += eps;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = llm_expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

/*
 * Token basi int8 aktivasyon kuantizasyonu (train/ternary.py act_quant_int8):
 *   x_s = max(max|x| / 127, eps);  q = clamp(rint(x / x_s), -128, 127)
 * Donus: x_s. (Tum vektor icin TEK olcek; runq.c'deki 64'luk gruplar degil.)
 */
static float quantize_act(int8_t *q, const float *x, int n, float eps) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float s = amax / 127.0f;
    if (s < eps) s = eps;
    for (int i = 0; i < n; i++) {
        float v = rintf(x[i] / s);            /* yarim -> cift, torch.round ile ayni */
        if (v > 127.0f) v = 127.0f;
        if (v < -128.0f) v = -128.0f;
        q[i] = (int8_t)v;
    }
    return s;
}

/*
 * int8 x ternary matris-vektor carpimi:  xout (d,) = W (d,n) @ x (n,)
 *
 *   acc_i = sum_j X_q[j] * T[i][j]      int32, TAM (|acc| <= 128 * n < 2^24, kayip yok)
 *   y_i   = (float)acc_i * (x_s * w_s[i])
 *
 * Olceklerin sirasi: once tamsayi toplam bitirilir, en sonda satir basina TEK
 * fp32 carpma (x_s * w_s[i]) uygulanir. Python ayni degeri (X_q*x_s)@(T*w_s)^T
 * olarak fp32 toplamla hesaplar: matematiksel olarak ayni, yalnizca fp32 toplama
 * yuvarlamasi kadar fark (C tarafi tamsayi toplamdan dolayi daha "kesin").
 * Ic dongu: 1 bayt = 4 trit; LUT'tan 4 int8 okunur, 4 carp-topla.
 * (T in {-1,0,1} oldugu icin carpma yerine topla/cikar da olur; ESP PIE'de
 *  bunun vektor karsiligi icin rapordaki notlara bakin.)
 */
static void matmul_ternary(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int d) {
    int nb = n / 4;
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        int32_t acc = 0;
#if RUNT_MATMUL == 0
        for (int b = 0; b < nb; b++) {
            const int8_t *t = TRIT_LUT[row[b]];
            const int8_t *x = xq + 4 * b;
            acc += (int32_t)x[0] * t[0] + (int32_t)x[1] * t[1] + (int32_t)x[2] * t[2] + (int32_t)x[3] * t[3];
        }
#else
        /* 1) cozme: her bayt -> 4 int8 trit (LUT'tan 4 baytlik kopya)
         * 2) int8 x int8 nokta carpim: runq.c'deki ic donguyle ayni bicim; derleyici
         *    (PC'de SSE/AVX) ve ileride ESP PIE vektor komutlari bunu hizlandirabilir. */
        int8_t tb[RUNT_MAX_IN];
        for (int b = 0; b < nb; b++) memcpy(tb + 4 * b, TRIT_LUT[row[b]], 4);
        for (int j = 0; j < n; j++) acc += (int32_t)xq[j] * (int32_t)tb[j];
#endif
        xout[i] = (float)acc * (xs * w->s[i]);
    }
}

/* act_quant = none: fp32 aktivasyon x ternary (yalnizca topla/cikar), sonra * w_s */
static void matmul_ternary_f32(float *xout, const float *x, const TernaryTensor *w, int n, int d) {
    int nb = n / 4;
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8_t *t = TRIT_LUT[row[b]];
            for (int k = 0; k < 4; k++) acc += t[k] * x[4 * b + k];
        }
        xout[i] = acc * w->s[i];
    }
}

/*
 * v4 grup olcegi (int8 aktivasyon): satir i, grup g = sutunlar [g*gs, min((g+1)*gs, n))
 *   acc_g = sum_{j in g} X_q[j] * T[i][j]           int32, TAM
 *   sum = 0; g = 0..ng-1 SIRAYLA: sum += (float)acc_g * w_s[i][g];   y_i = sum * x_s
 * Bu sira firmware llm.c ve eval/test_ternary_kernel.py ile AYNI (bit-bit).
 */
static void matmul_ternary_grp(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int d) {
    int nb = n / 4, gb = w->gs / 4, ng = (n + w->gs - 1) / w->gs;
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        size_t k0 = (size_t)i * ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int b0 = g * gb, b1 = b0 + gb < nb ? b0 + gb : nb;
            int32_t acc = 0;
            for (int b = b0; b < b1; b++) {
                const int8_t *t = TRIT_LUT[row[b]];
                const int8_t *x = xq + 4 * b;
                acc += (int32_t)x[0] * t[0] + (int32_t)x[1] * t[1] + (int32_t)x[2] * t[2] + (int32_t)x[3] * t[3];
            }
            sum += (float)acc * grp_scale(w, k0 + g);
        }
        xout[i] = sum * xs;
    }
}

/* v4 grup olcegi, fp32 aktivasyon: grup ici fp32 toplam (j sirayla), sonra ayni grup sirasi */
static void matmul_ternary_grp_f32(float *xout, const float *x, const TernaryTensor *w, int n, int d) {
    int nb = n / 4, gb = w->gs / 4, ng = (n + w->gs - 1) / w->gs;
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        size_t k0 = (size_t)i * ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int b0 = g * gb, b1 = b0 + gb < nb ? b0 + gb : nb;
            float acc = 0.0f;
            for (int b = b0; b < b1; b++) {
                const int8_t *t = TRIT_LUT[row[b]];
                for (int k = 0; k < 4; k++) acc += t[k] * x[4 * b + k];
            }
            sum += acc * grp_scale(w, k0 + g);
        }
        xout[i] = sum;
    }
}

/* v4 int8 katman: y_i = (float)(sum_j X_q[j] * Q[i][j]) * (x_s * w_s[i])
 * |acc| <= 128*127*n < 2^31 (n <= RUNT_MAX_IN); acc > 2^24 olabilir: (float)acc tek yuvarlama,
 * Python referansi da ayni donusumu yapar. */
static void matmul_int8(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int d) {
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const int8_t *q = w->q + (size_t)i * n;
        int32_t acc = 0;
        for (int j = 0; j < n; j++) acc += (int32_t)xq[j] * (int32_t)q[j];
        xout[i] = (float)acc * (xs * w->s[i]);
    }
}

/* v4 int8 katman, fp32 aktivasyon: acc = sum_j x[j] * Q[i][j] (fp32, j sirayla); y_i = acc * w_s[i] */
static void matmul_int8_f32(float *xout, const float *x, const TernaryTensor *w, int n, int d) {
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const int8_t *q = w->q + (size_t)i * n;
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += x[j] * (float)q[j];
        xout[i] = acc * w->s[i];
    }
}

/* matris tipine gore cekirdek (v3: her zaman ternary satir olcegi = eski yol) */
static void matvec_q(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int d) {
    if (w->q) matmul_int8(xout, xq, xs, w, n, d);
    else if (w->gs) matmul_ternary_grp(xout, xq, xs, w, n, d);
    else matmul_ternary(xout, xq, xs, w, n, d);
}

static void matvec_f(float *xout, const float *x, const TernaryTensor *w, int n, int d) {
    if (w->q) matmul_int8_f32(xout, x, w, n, d);
    else if (w->gs) matmul_ternary_grp_f32(xout, x, w, n, d);
    else matmul_ternary_f32(xout, x, w, n, d);
}

/* BitLinear: (aktivasyon kuantize ise) x -> int8 bir kez, ayni girdiyi paylasan
 * matrisler (q,k,v ve w1,w3) icin tekrar kuantize edilmez (Python'da her
 * BitLinear ayni x'i ayni fonksiyonla kuantize eder -> ayni sonuc). */
typedef struct { const float *x; float xs; } ActIn;

static ActIn act_in(Transformer *t, const float *x, int n) {
    ActIn a = {x, 0.0f};
    if (t->act_quant) a.xs = quantize_act(t->state.xq, x, n, t->act_eps);
    return a;
}

static void bitlinear(Transformer *t, float *out, ActIn a, const TernaryTensor *w, int n, int d) {
    if (t->act_quant) matvec_q(out, t->state.xq, a.xs, w, n, d);
    else matvec_f(out, a.x, w, n, d);
}

/* siniflandirici (tied embedding, int8): logits[v] = s[v] * sum_j x[j]*q[v][j]
 * Aktivasyon fp32 kalir: Python'da lm_head BitLinear degil (ternary.TARGETS disinda). */
static void classifier(float *logits, const float *x, const RowInt8 *w, int dim, int vocab) {
    int v;
    #pragma omp parallel for private(v)
    for (v = 0; v < vocab; v++) {
        const int8_t *q = w->q + (size_t)v * dim;
        float acc = 0.0f;
        for (int j = 0; j < dim; j++) acc += x[j] * (float)q[j];
        logits[v] = acc * w->s[v];
    }
}

static float *forward(void *model, int token, int pos) {
    Transformer *t = model;
    Config *p = &t->config;
    TransformerWeights *w = &t->weights;
    RunState *s = &t->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    float eps = t->norm_eps;

    /* embedding satiri: x = q[token] * s[token] (int8 -> fp32) */
    {
        const int8_t *q = w->emb.q + (size_t)token * dim;
        float sc = w->emb.s[token];
        for (int i = 0; i < dim; i++) x[i] = (float)q[i] * sc;
    }
    /* bu pozisyonun RoPE cos/sin'i: tum katmanlar ve head'ler icin bir kez */
    for (int j = 0; j < head_size / 2; j++) {
        float ang = (float)pos * s->inv_freq[j];
        s->rope_cs[2 * j] = llm_cosf(ang);
        s->rope_cs[2 * j + 1] = llm_sinf(ang);
    }

    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + (size_t)l * dim, dim, eps);
        ActIn a = act_in(t, s->xb, dim);
        bitlinear(t, s->q, a, w->wq + l, dim, dim);
        bitlinear(t, s->k, a, w->wk + l, dim, kv_dim);
        bitlinear(t, s->v, a, w->wv + l, dim, kv_dim);

        /* RoPE (ardisik ciftler; export q/k satirlarini buna gore permute etti) */
        for (int i = 0; i < dim; i += 2) {
            int j = (i % head_size) / 2;
            float fcr = s->rope_cs[2 * j], fci = s->rope_cs[2 * j + 1];
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        size_t loff = (size_t)l * p->seq_len * kv_dim;
        memcpy(s->key_cache + loff + (size_t)pos * kv_dim, s->k, kv_dim * sizeof(float));
        memcpy(s->value_cache + loff + (size_t)pos * kv_dim, s->v, kv_dim * sizeof(float));

        for (int h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * head_size;
            float *att = s->att + h * p->seq_len;
            for (int tt = 0; tt <= pos; tt++) {
                float *k = s->key_cache + loff + (size_t)tt * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * k[i];
                att[tt] = score / sqrtf((float)head_size);
            }
            softmax(att, pos + 1);
            float *xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int tt = 0; tt <= pos; tt++) {
                float *v = s->value_cache + loff + (size_t)tt * kv_dim + (h / kv_mul) * head_size;
                float aw = att[tt];
                for (int i = 0; i < head_size; i++) xb[i] += aw * v[i];
            }
        }

        bitlinear(t, s->xb2, act_in(t, s->xb, dim), w->wo + l, dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm(s->xb, x, w->rms_ffn_weight + (size_t)l * dim, dim, eps);
        a = act_in(t, s->xb, dim);
        bitlinear(t, s->hb, a, w->w1 + l, dim, hidden_dim);
        bitlinear(t, s->hb2, a, w->w3 + l, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + llm_expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }
        bitlinear(t, s->xb, act_in(t, s->hb, hidden_dim), w->w2 + l, hidden_dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm(x, x, w->rms_final_weight, dim, eps);
    classifier(s->logits, x, &w->cls, dim, p->vocab_size);
    return s->logits;
}

#ifndef RUNT_NO_MAIN  /* test_ternary_kernel.c cekirdekleri dogrudan cagirmak icin */
int main(int argc, char **argv) {
    set_binary_stdout();
    Args a = parse_args(argc, argv);
    Transformer t;
    build_transformer(&t, a.model_path);
    Tokenizer tok;
    build_tokenizer(&tok, a.tok_path, t.config.vocab_size);
    generate(&t, forward, t.config.vocab_size, t.config.seq_len, &a, &tok);
    free_tokenizer(&tok);
    free(t.state.block); free(t.tt_all); free(t.data);
    return 0;
}
#endif
