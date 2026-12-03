/*
 * llm.c - llama2.c run.c'nin ESP32-P4 / PC icin tasinabilir portu (fp32).
 *
 * Kaynak: https://github.com/karpathy/llama2.c  (run.c, commit 350e04fe35433e6d2941dce5a1f53308f87058eb)
 * Copyright (c) 2023 Andrej Karpathy
 * MIT License - tam metin: ../third_party/llama2c/LICENSE
 *
 * Degisiklikler (c) 2026 proje ekibi, ayni MIT lisansi altinda. Ayrintilar llm.h'de.
 * ONEMLI: forward()/matmul/softmax/rmsnorm/RoPE icindeki islem SIRASI orijinal ile
 * aynidir; float toplama sirasini degistirmek (orn. SIMD, dongu acma) greedy
 * ciktinin PC referansindan sapmasina yol acabilir. Hizlandirma (hafta 10) yapilirken
 * karsilastirma testi tekrar calistirilmalidir.
 */
#include "llm.h"
#include "constrained.h"
#include "llm_math.h" // deterministik expf/sinf/cosf/pow (ternary yolu; bkz. dosya basi)

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#endif

// Ternary matris-vektor cekirdekleri. Hepsi tam tamsayi toplar -> sonuc bit-bit aynidir,
// yalnizca hiz farkli:
//   0 = LUT4 (bayt -> 4 trit, 4 carp-topla; runt.c RUNT_MATMUL=0 ile ayni)
//   1 = TMAC (4'lu grup toplam tablosu, bayt basina 1 tablo okuma)
//   2 = PIE  (ESP32-P4 SIMD: 16 baytlik agirlik blogu 4 duzleme acilir, int8 x int8 vektor
//             carp-topla; PC'de ayni algoritmanin skaler referansi)
// LLM_TERNARY_KERNEL varsayilan cekirdek; calisma aninda llm_set_kernel ile degistirilebilir.
#define LLM_K_LUT4 0
#define LLM_K_TMAC 1
#define LLM_K_PIE  2
#ifndef LLM_TERNARY_KERNEL
#if defined(CONFIG_LLM_TERNARY_KERNEL_LUT4) && CONFIG_LLM_TERNARY_KERNEL_LUT4
#define LLM_TERNARY_KERNEL LLM_K_LUT4
#elif defined(CONFIG_LLM_TERNARY_KERNEL_PIE) && CONFIG_LLM_TERNARY_KERNEL_PIE
#define LLM_TERNARY_KERNEL LLM_K_PIE
#else
#define LLM_TERNARY_KERNEL LLM_K_TMAC
#endif
#endif
// TMAC tablosu (192 KiB) yalnizca TMAC varsayilansa ya da ESP'de karsilastirma secenegi aciksa
// ayrilir; PC'de her zaman var.
#ifndef LLM_HAVE_TMAC // (PC testi icin -DLLM_HAVE_TMAC=0 ile ezilebilir)
#if !defined(ESP_PLATFORM) || LLM_TERNARY_KERNEL == 1 || (defined(CONFIG_LLM_KERNEL_COMPARE) && CONFIG_LLM_KERNEL_COMPARE)
#define LLM_HAVE_TMAC 1
#else
#define LLM_HAVE_TMAC 0
#endif
#endif
// PIE komutlari (esp.vld.128.ip, esp.vmulas.s8.xacc ...) yalnizca ESP32-P4 derlemesinde; PC'de ve
// -DLLM_PIE_FORCE_REF ile ayni algoritmanin skaler referansi derlenir.
#if defined(ESP_PLATFORM) && defined(CONFIG_SOC_CPU_HAS_PIE) && CONFIG_SOC_CPU_HAS_PIE && !defined(LLM_PIE_FORCE_REF)
#define LLM_PIE_ASM 1
#else
#define LLM_PIE_ASM 0
#endif

// Calisma zamani cekirdek secimi. PIE ilk kullanimda acilis kendi kendine sinamasindan gecer
// (g_pie_state: 0 sinanmadi, 1 gecti, -1 kaldi); kalirsa LUT4'e dusulur (sonuc yine ayni).
static int g_kernel = LLM_TERNARY_KERNEL;
static int g_pie_state = 0;
static int g_pie_c1 = 0;    // sina cekirdek 1 iscisinde de kosuldu mu
int llm_pie_force_fail = 0; // yalnizca test: sinamayi basarisiz say (dusme yolunu denemek icin)

static inline int eff_kernel(void) { return (g_kernel == LLM_K_PIE && g_pie_state < 0) ? LLM_K_LUT4 : g_kernel; }
int llm_get_kernel(void) { return g_kernel; }
int llm_set_kernel(int k) {
    if (k < LLM_K_LUT4 || k > LLM_K_PIE || (k == LLM_K_TMAC && !LLM_HAVE_TMAC)) return g_kernel;
    g_kernel = k;
    return g_kernel;
}
int llm_kernel_available(int k) { return k == LLM_K_LUT4 || k == LLM_K_PIE || (k == LLM_K_TMAC && LLM_HAVE_TMAC); }
int llm_pie_status(void) { return g_pie_state; }
const char *llm_ternary_kernel_name(void) {
    switch (g_kernel) {
    case LLM_K_LUT4: return "lut4";
    case LLM_K_TMAC: return "tmac";
    default:
        if (g_pie_state < 0) return LLM_PIE_ASM ? "pie(sinama HATA->lut4)" : "pie_ref(sinama HATA->lut4)";
        return LLM_PIE_ASM ? "pie" : "pie_ref";
    }
}

// ----------------------------------------------------------------------------
// Platform kancalari

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_timer.h"

void *llm_alloc_large(size_t size) {
    // Buyuk tamponlar PSRAM'e. PSRAM yoksa/doluysa herhangi bir yere.
    void *p = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p) p = heap_caps_malloc(size, MALLOC_CAP_8BIT);
    return p;
}
void *llm_alloc_fast(size_t size) {
    // Kucuk, sik erisilen aktivasyonlar dahili SRAM'e (cache'siz, en hizli).
    void *p = heap_caps_malloc(size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!p) p = heap_caps_malloc(size, MALLOC_CAP_8BIT);
    return p;
}
void llm_free(void *p) { heap_caps_free(p); }
size_t llm_large_free_block(void) { return heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM); }
int64_t llm_time_us(void) { return esp_timer_get_time(); }
#else // PC (test/host_main.c)
void *llm_alloc_large(size_t size) { return malloc(size); }
void *llm_alloc_fast(size_t size) { return malloc(size); }
void llm_free(void *p) { free(p); }
size_t llm_large_free_block(void) { return (size_t)-1; }
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
int64_t llm_time_us(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (int64_t)(c.QuadPart * 1000000.0 / f.QuadPart);
}
#else
#include <time.h>
int64_t llm_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}
#endif
#endif

// Agirlik baytlarini 32 bit okuma: memcpy(&x, p, 4) derleyicide hizasiz varsayilip 4 bayt okuma + 4 bayt
// yazma + lw'ye (yigin uzerinden) dusuyordu. Ternary agirlik isaretcileri 4 bayt hizalidir
// (dosya duzeni 4'un kati; build_ternary hizayi dogrular, degilse yuklemeyi reddeder) -> tek lw.
typedef uint32_t __attribute__((may_alias, aligned(4))) llm_u32a;
static inline uint32_t ld32(const uint8_t *p) { return *(const llm_u32a *)p; }

static void *calloc_fast(size_t n, size_t sz) {
    void *p = llm_alloc_fast(n * sz);
    if (p) memset(p, 0, n * sz);
    return p;
}
static void *calloc_large(size_t n, size_t sz) {
    void *p = llm_alloc_large(n * sz);
    if (p) memset(p, 0, n * sz);
    return p;
}

// ----------------------------------------------------------------------------
// Transformer modeli

static int malloc_run_state(RunState *s, const Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    memset(s, 0, sizeof(*s));
    s->x = calloc_fast(p->dim, sizeof(float));
    s->xb = calloc_fast(p->dim, sizeof(float));
    s->xb2 = calloc_fast(p->dim, sizeof(float));
    s->hb = calloc_fast(p->hidden_dim, sizeof(float));
    s->hb2 = calloc_fast(p->hidden_dim, sizeof(float));
    s->q = calloc_fast(p->dim, sizeof(float));
    s->att = calloc_fast((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc_fast(p->vocab_size, sizeof(float));
    // KV cache buyuk (135M modelde katman*seq_len*kv_dim*2*4 bayt) -> PSRAM
    s->key_cache = calloc_large((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc_large((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
        || !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "malloc_run_state: bellek yetersiz\n");
        return -1;
    }
    return 0;
}

static void free_run_state(RunState *s) {
    llm_free(s->x); llm_free(s->xb); llm_free(s->xb2);
    llm_free(s->hb); llm_free(s->hb2); llm_free(s->q);
    llm_free(s->att); llm_free(s->logits);
    llm_free(s->key_cache); llm_free(s->value_cache);
    llm_free(s->kbuf); llm_free(s->vbuf); llm_free(s->xq);
    llm_free(s->inv_freq); llm_free(s->rope_cs); llm_free(s->tmac);
    llm_free(s->pie_raw); llm_free(s->pie_sum);
    memset(s, 0, sizeof(*s));
}

// Orijinaldeki memory_map_weights: isaretcileri dosya icindeki ofsetlere bagla.
static size_t memory_map_weights(TransformerWeights *w, const Config *p, const float *ptr, int shared_weights) {
    const float *start = ptr;
    int head_size = p->dim / p->n_heads;
    unsigned long long n_layers = p->n_layers;
    w->token_embedding_table = ptr;
    ptr += (size_t)p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2; // eski freq_cis_real (RoPE) - atlanir
    ptr += p->seq_len * head_size / 2; // eski freq_cis_imag (RoPE) - atlanir
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
    if (!shared_weights) ptr += (size_t)p->vocab_size * p->dim;
    return (size_t)(ptr - start) * sizeof(float);
}

static int build_ternary(Transformer *t, const unsigned char *h, size_t size, const LoadOpts *o);

static int build_fp32(Transformer *t, const void *data, size_t size, const LoadOpts *o) {
    const void *base = data;
    size_t limit = o->copy_limit;
    if (o->copy_reserve) {
        size_t fb = llm_large_free_block();
        size_t avail = fb > o->copy_reserve ? fb - o->copy_reserve : 0;
        if (avail < limit) limit = avail;
    }
    int copy = limit >= size; // v0'da kismi kopya yok: ya hepsi ya hic
    if (copy) {
        // Agirliklari PSRAM'e kopyala. (Flash XIP'ten okumak da mumkun ama PSRAM
        // ESP32-P4'te ayri ve daha hizli bir MSPI veri yolunda.)
        void *dst = llm_alloc_large(size);
        if (!dst) { fprintf(stderr, "model icin %u bayt ayrilamadi\n", (unsigned)size); return -2; }
        memcpy(dst, data, size);
        t->owned_data = dst;
        t->copied_bytes = size;
        base = dst;
    }
    t->format = LLM_FMT_FP32;
    t->data_size = size;
    memcpy(&t->config, base, sizeof(Config));
    // negatif vocab_size: classifier agirliklari paylasilmiyor (llama2.c gelenegi)
    int shared_weights = t->config.vocab_size > 0 ? 1 : 0;
    t->config.vocab_size = abs(t->config.vocab_size);
    const Config *c = &t->config;
    if (c->dim <= 0 || c->n_heads <= 0 || c->n_kv_heads <= 0 || c->n_layers <= 0
        || c->seq_len <= 0 || c->hidden_dim <= 0 || c->dim % c->n_heads != 0) {
        fprintf(stderr, "gecersiz model basligi\n");
        free_transformer(t);
        return -3;
    }
    const float *weights_ptr = (const float *)((const char *)base + sizeof(Config));
    size_t need = sizeof(Config) + memory_map_weights(&t->weights, c, weights_ptr, shared_weights);
    if (need > size) {
        fprintf(stderr, "model dosyasi eksik: %u bayt gerekli, %u var\n", (unsigned)need, (unsigned)size);
        free_transformer(t);
        return -4;
    }
    t->file_seq_len = c->seq_len;
    if (o->seq_len_cap > 0 && o->seq_len_cap < c->seq_len) t->config.seq_len = o->seq_len_cap;
    if (malloc_run_state(&t->state, c) != 0) { free_transformer(t); return -5; }
    return 0;
}

int build_transformer_ex(Transformer *t, const void *data, size_t size, const LoadOpts *o) {
    memset(t, 0, sizeof(*t));
    if (size < sizeof(Config)) { fprintf(stderr, "model dosyasi cok kisa\n"); return -1; }
    if (o->read) {
        // okuyucu modu: yalnizca 256 baytlik baslik yerel tampona; agirliklar build_ternary'de
        static unsigned char hdr[256];
        if (size < sizeof(hdr) || o->read(o->read_ctx, 0, hdr, sizeof(hdr)) != 0) {
            fprintf(stderr, "model basligi okunamadi\n");
            return -1;
        }
        uint32_t mg;
        int ver;
        memcpy(&mg, hdr, 4);
        memcpy(&ver, hdr + 4, 4);
        if (mg == 0xffffffffu) { fprintf(stderr, "model alani bos (0xFF): model yuklenmemis\n"); return -7; }
        if (mg != 0x616b3432u || (ver != 3 && ver != 4)) {
            fprintf(stderr, "okuyucu modu yalnizca v3/v4 ternary destekler (magic %08x, surum %d)\n", (unsigned)mg, ver);
            return -6;
        }
        return build_ternary(t, hdr, size, o);
    }
    uint32_t magic;
    memcpy(&magic, data, 4);
    if (magic == 0x616b3432u) { // "ak42": export_llama2c.py --version 1/2/3 basligi
        int version;
        memcpy(&version, (const char *)data + 4, 4);
        if ((version == 3 || version == 4) && size >= 256) return build_ternary(t, data, size, o);
        fprintf(stderr, "desteklenmeyen model surumu %d (firmware: v0 fp32, v3/v4 ternary)\n", version);
        return -6;
    }
    if (magic == 0xffffffffu) { fprintf(stderr, "model alani bos (0xFF): model yuklenmemis\n"); return -7; }
    return build_fp32(t, data, size, o);
}

int build_transformer_from_buffer(Transformer *t, const void *data, size_t size, int copy) {
    LoadOpts o = { copy ? (size_t)-1 : 0, 0, 0, NULL, NULL };
    return build_transformer_ex(t, data, size, &o);
}

const char *llm_format_name(const Transformer *t) {
    if (t->format != LLM_FMT_TERNARY) return "v0 fp32";
    if (t->version == 4) {
        if (t->group_size && t->n_int8) return "v4 ternary (grup olcegi + int8 katmanlar, int8 emb)";
        if (t->group_size) return t->scale_fp16 ? "v4 ternary (fp16 grup olcegi, int8 emb)"
                                                : "v4 ternary (grup olcegi, int8 emb)";
        return t->n_int8 ? "v4 ternary (+ int8 katmanlar, int8 emb)" : "v4 ternary (2 bit/trit, int8 emb)";
    }
    return "v3 ternary (2 bit/trit, int8 emb)";
}


// Dosyayi (orn. /sdcard/model.bin) parca parca PSRAM'deki tek bir tampona oku.
static void *read_whole_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "acilamadi: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    char *buf = llm_alloc_large((size_t)sz);
    if (!buf) { fprintf(stderr, "%ld bayt ayrilamadi (%s)\n", sz, path); fclose(f); return NULL; }
    size_t off = 0;
    const size_t chunk = 64 * 1024;
    while (off < (size_t)sz) {
        size_t n = (size_t)sz - off < chunk ? (size_t)sz - off : chunk;
        size_t r = fread(buf + off, 1, n, f);
        if (r != n) { fprintf(stderr, "okuma hatasi: %s @%u\n", path, (unsigned)off); llm_free(buf); fclose(f); return NULL; }
        off += r;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

int build_transformer_from_file(Transformer *t, const char *path) {
    size_t size = 0;
    void *buf = read_whole_file(path, &size);
    if (!buf) return -1;
    int rc = build_transformer_from_buffer(t, buf, size, 0);
    if (rc != 0) { llm_free(buf); return rc; }
    t->owned_data = buf; // zaten PSRAM'de; free_transformer serbest birakir
    return 0;
}

void free_transformer(Transformer *t) {
    if (t->state.x) free_run_state(&t->state);
    if (t->owned_data) llm_free(t->owned_data);
    t->owned_data = NULL;
    free(t->tt_all);
    t->tt_all = NULL;
    llm_prefix_cache_clear(t);
}

// ----------------------------------------------------------------------------
// Sabit onek KV onbellegi (bkz. llm.h)

int llm_common_prefix(const int *a, int na, const int *b, int nb) {
    int n = na < nb ? na : nb, k = 0;
    while (k < n && a[k] == b[k]) k++;
    return k;
}

void llm_prefix_cache_clear(Transformer *t) {
    free(t->prefix_ids);
    t->prefix_ids = NULL;
    t->prefix_len = 0;
}

int llm_prefix_cache_build(Transformer *t, const int *ids, int n) {
    llm_prefix_cache_clear(t);
    if (n <= 0) return 0;
    if (n > t->config.seq_len - 1) return -1;
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= t->config.vocab_size) return -1;
    int *copy = malloc((size_t)n * sizeof(int));
    if (!copy) return -2;
    memcpy(copy, ids, (size_t)n * sizeof(int));
    for (int pos = 0; pos < n; pos++) forward(t, ids[pos], pos); // KV pos 0..n-1 dolar, logit atilir
    t->prefix_ids = copy;
    t->prefix_len = n;
    return 0;
}

// ----------------------------------------------------------------------------
// Sinir agi bloklari (orijinal ile ayni islem sirasi)

static void rmsnorm(float *o, const float *x, const float *weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

// Ternary yolu icin softmax: ayni islem sirasi, expf yerine platformdan bagimsiz llm_expf
static void softmax_det(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = llm_expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

// W (d,n) @ x (n,) -> xout (d,). Zamanin buyuk kismi burada gecer.
static void matmul(float *xout, const float *x, const float *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        const float *row = w + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            val += row[j] * x[j];
        }
        xout[i] = val;
    }
}

static float *forward_fp32(Transformer *transformer, int token, int pos) {
    Config *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    const float *content_row = w->token_embedding_table + (size_t)token * dim;
    memcpy(x, content_row, dim * sizeof(*x));

    for (unsigned long long l = 0; l < (unsigned long long)p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        size_t loff = l * p->seq_len * kv_dim;
        s->k = s->key_cache + loff + (size_t)pos * kv_dim;
        s->v = s->value_cache + loff + (size_t)pos * kv_dim;

        matmul(s->q, s->xb, w->wq + l * dim * dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim, dim, kv_dim);

        // RoPE
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->k;
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        // cok basli dikkat
        for (int h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * head_size;
            float *att = s->att + h * p->seq_len;
            for (int t = 0; t <= pos; t++) {
                float *k = s->key_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                att[t] = score;
            }
            softmax(att, pos + 1);
            float *xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v = s->value_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }

        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        matmul(s->hb, s->xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l * dim * hidden_dim, dim, hidden_dim);

        // SwiGLU
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

// ----------------------------------------------------------------------------
// Ternary v3 (BitNet b1.58) - export/c_ref/runt.c'nin portu
//
// Sayisal tanim (train/ternary.py BitLinear ve runt.c ile ayni):
//   W = T * w_s           T in {-1,0,+1}, w_s satir basi fp32
//   x_s = max(max|x| / 127, act_eps);  X_q = clamp(rint(x / x_s), -128, 127)
//   y_i = (float)acc_i * (x_s * w_s[i]),  acc_i = sum_j X_q[j] * T[i][j]  (int32, TAM)
// acc tamsayi oldugu icin toplama sirasi sonucu DEGISTIRMEZ: cekirdegi istedigimiz gibi
// hizlandirabiliriz (TMAC tablosu, dongu acma, ileride 2 cekirdege bolme), sonuc runt.c
// ile bit-bit ayni kalir. Kayan noktali kisimlar (rmsnorm, RoPE, attention, softmax,
// SwiGLU, siniflandirici) runt.c ile AYNI islem sirasindadir.
// v4 (export_llama2c.py TERNARY_V4_FORMAT) iki secenek ekler, v3 yolu degismez:
//   grup olcegi : y_i = x_s * (sum_g (float)acc_{i,g} * w_s[i][g]), g = 0..ng-1 SIRAYLA (fp32)
//                 (fp16 saklanmis olcek kullanimda half_to_float ile TAM fp32'ye cevrilir)
//   int8 katman : y_i = (float)(sum_j X_q[j] * Q[i][j]) * (x_s * w_s[i])   (katman basi bicim)

// LUT4 cekirdegi icin: TRIT_LUT[b][k] = ((b >> 2k) & 3) - 1  (256 x 4 int8 = 1 KiB)
static int8_t TRIT_LUT[256][4];

static void init_trit_lut(void) {
    for (int b = 0; b < 256; b++)
        for (int k = 0; k < 4; k++) TRIT_LUT[b][k] = (int8_t)(((b >> (2 * k)) & 3) - 1);
}

static int malloc_run_state_ternary(RunState *s, const Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int head_size = p->dim / p->n_heads;
    int maxd = p->dim > p->hidden_dim ? p->dim : p->hidden_dim;
    size_t kv = (size_t)p->n_layers * p->seq_len * kv_dim;
    memset(s, 0, sizeof(*s));
    s->x = calloc_fast(p->dim, sizeof(float));
    s->xb = calloc_fast(p->dim, sizeof(float));
    s->xb2 = calloc_fast(p->dim, sizeof(float));
    s->hb = calloc_fast(p->hidden_dim, sizeof(float));
    s->hb2 = calloc_fast(p->hidden_dim, sizeof(float));
    s->q = calloc_fast(p->dim, sizeof(float));
    s->kbuf = calloc_fast(kv_dim, sizeof(float));
    s->vbuf = calloc_fast(kv_dim, sizeof(float));
    s->att = calloc_fast((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc_fast(p->vocab_size, sizeof(float));
    s->xq = calloc_fast(maxd, sizeof(int8_t));
    s->inv_freq = calloc_fast(head_size / 2, sizeof(float));
    s->rope_cs = calloc_fast(head_size, sizeof(float));
    s->key_cache = calloc_large(kv, sizeof(float));
    s->value_cache = calloc_large(kv, sizeof(float));
    int ok = s->x && s->xb && s->xb2 && s->hb && s->hb2 && s->q && s->kbuf && s->vbuf && s->att
             && s->logits && s->xq && s->inv_freq && s->rope_cs && s->key_cache && s->value_cache;
    // PIE: girdi duzlemleri (16 bayt hizali) + grup toplamlari
    s->pie_raw = calloc_fast((size_t)maxd + 16, 1);
    s->pie_sum = calloc_fast((size_t)maxd / 16 + 2, sizeof(int32_t));
    ok = ok && s->pie_raw && s->pie_sum;
    if (s->pie_raw) s->pie_x = (int8_t *)(((uintptr_t)s->pie_raw + 15) & ~(uintptr_t)15);
#if LLM_HAVE_TMAC
    // (maxd/4) grup x 256 olasi bayt x int16: hidden 1536 icin 192 KiB. Dahili RAM tercih.
    s->tmac = calloc_fast((size_t)(maxd / 4) * 256, sizeof(int16_t));
    ok = ok && s->tmac;
#endif
    if (!ok) { fprintf(stderr, "malloc_run_state_ternary: bellek yetersiz\n"); return -1; }
    return 0;
}

// katman l'nin bicimi (0 ternary, 1 int8). Tablo yalnizca v4'te (n_layers <= LLM_V4_MAX_LAYERS);
// v3'te ve tablo disinda hep 0 -> v3 dosyalari her katman sayisinda eskisi gibi okunur.
static inline int layer_format(const Transformer *t, int l) {
    return (t->version == 4 && l < LLM_V4_MAX_LAYERS) ? t->layer_fmt[l] : 0;
}

// IEEE binary16 -> binary32, TAM (yuvarlama yok); runt.c half_to_float ile AYNI kod.
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, f;
    if (e == 0) {
        if (m == 0) f = sign;                         // +-0
        else {                                        // alt-normal: m * 2^-24 -> normalize et
            e = 113;                                  // 127 - 15 + 1
            while (!(m & 0x400u)) { m <<= 1; e--; }
            f = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) f = sign | 0x7f800000u | (m << 13); // inf / nan
    else f = sign | ((e + 112) << 23) | (m << 13);         // normal
    float r;
    memcpy(&r, &f, 4);
    return r;
}

// grup olcegi w_s[i][g]: fp16 saklanmissa kullanimda TAM cevrilir (ayni fp32 deger)
static inline float grp_scale(const TernaryTensor *w, size_t k) {
    return w->sh ? half_to_float(w->sh[k]) : w->s[k];
}

static int build_ternary(Transformer *t, const unsigned char *h, size_t size, const LoadOpts *o) {
    Config *p = &t->config;
    memcpy(p, h + 8, sizeof(Config));
    int shared = h[36], wfmt = h[37], efmt = h[40], scale_mode = h[39];
    int version;
    memcpy(&version, h + 4, 4);
    uint32_t layer_bytes, gs = 0, i8_bytes = 0;
    t->format = LLM_FMT_TERNARY;
    t->version = version;
    t->act_quant = h[38];
    t->shared_cls = shared;
    memcpy(&t->act_eps, h + 44, 4);
    memcpy(&layer_bytes, h + 48, 4);
    if (wfmt != 1 || efmt != 1 || t->act_quant > 1) {
        fprintf(stderr, "desteklenmeyen format: weight=%d emb=%d act=%d\n", wfmt, efmt, t->act_quant);
        return -3;
    }
    if (memcmp(h + 64, "smx1", 4)) { fprintf(stderr, "v3 header uzantisi (smx1) yok\n"); return -3; }
    memcpy(&t->rope_theta, h + 68, 4);
    memcpy(&t->norm_eps, h + 72, 4);
    if (!(t->rope_theta >= 1.0f) || t->rope_theta > 1e20f) { fprintf(stderr, "gecersiz rope_theta\n"); return -3; }
    // Ust sinirlar: bozuk/yanlis bir baslik 32-bit size_t hesaplarini tasirmasin (asagidaki
    // boyutlar ayrica uint64_t ile hesaplanip dosya/tampon boyutuyla karsilastirilir).
    if (p->dim <= 0 || p->n_heads <= 0 || p->n_kv_heads <= 0 || p->n_layers <= 0 || p->seq_len <= 0
        || p->hidden_dim <= 0 || p->vocab_size <= 0 || p->dim > 16384 || p->hidden_dim > 65536
        || p->n_layers > 256 || p->n_heads > p->dim || p->vocab_size > 262144 || p->seq_len > 131072
        || p->dim % p->n_heads || p->n_heads % p->n_kv_heads || p->dim % 16 || p->hidden_dim % 16) {
        fprintf(stderr, "gecersiz v3 basligi (sinir disi boyut ya da dim/hidden_dim 16'nin kati degil)\n");
        return -3;
    }
    int head_size = p->dim / p->n_heads, kv_dim = p->n_kv_heads * head_size;
    int L = p->n_layers;
    memset(t->layer_fmt, 0, sizeof(t->layer_fmt));
    if (version == 4) {
        // v4: 52 grup boyu, 56 int8 katman bayti, 128.. katman bicim tablosu (TERNARY_V4_FORMAT)
        memcpy(&gs, h + 52, 4);
        memcpy(&i8_bytes, h + 56, 4);
        if (L > LLM_V4_MAX_LAYERS || (gs && (gs % 16 || gs > 65536)) || (scale_mode == 2) != (gs != 0)) {
            fprintf(stderr, "gecersiz v4 basligi (katman %d, grup %u, olcek %d)\n", L, (unsigned)gs, scale_mode);
            return -3;
        }
        memcpy(t->layer_fmt, h + 128, (size_t)L);
        for (int l = 0; l < L; l++)
            if (t->layer_fmt[l] > 1) { fprintf(stderr, "v4: gecersiz katman bicimi %d\n", t->layer_fmt[l]); return -3; }
        t->scale_fp16 = h[41];
        if (t->scale_fp16 > 1 || (t->scale_fp16 && !gs)) { fprintf(stderr, "v4: gecersiz scale_dtype\n"); return -3; }
    } else {
        t->scale_fp16 = 0;
    }
    t->group_size = (int)gs;
    /* (out, in) sekilleri: dosyadaki sira wq wk wv wo w1 w2 w3 */
    int shp[7][2] = {{p->dim, p->dim}, {kv_dim, p->dim}, {kv_dim, p->dim}, {p->dim, p->dim},
                     {p->hidden_dim, p->dim}, {p->dim, p->hidden_dim}, {p->hidden_dim, p->dim}};
    // Tum boyut/ofset hesaplari uint64_t: 32-bit size_t'de tasma olmasin; sonra size ile sinanir.
    uint64_t lb64 = 0, i8b64 = 0;
    for (int m = 0; m < 7; m++) {
        uint64_t ng = gs ? ((uint64_t)shp[m][1] + gs - 1) / gs : 1;
        uint64_t sb = t->scale_fp16 ? ((uint64_t)shp[m][0] * 2 * ng + 3) / 4 * 4 : (uint64_t)shp[m][0] * 4 * ng;
        lb64 += sb + (uint64_t)shp[m][0] * (uint64_t)(shp[m][1] / 4);
        i8b64 += (uint64_t)shp[m][0] * 4 + (uint64_t)shp[m][0] * (uint64_t)shp[m][1];
    }
    if (lb64 != layer_bytes || (version == 4 && i8b64 != i8_bytes)) {
        fprintf(stderr, "layer_bytes uyusmuyor (%u != %llu)\n", (unsigned)layer_bytes, (unsigned long long)lb64);
        return -3;
    }
    t->n_int8 = 0;
    for (int l = 0; l < L; l++) t->n_int8 += layer_format(t, l);
    // katman l'nin dosyadaki boyutu (v3: hep lb64)
#define LBYTES(l_) (layer_format(t, l_) ? i8b64 : lb64)

    // dosya ofsetleri (TERNARY_FORMAT)
    uint64_t off = 256;
    uint64_t off_att = off;  off += (uint64_t)L * p->dim * 4;
    uint64_t off_ffn = off;  off += (uint64_t)L * p->dim * 4;
    uint64_t off_fin = off;  off += (uint64_t)p->dim * 4;
    uint64_t off_eq = off;   off += (uint64_t)p->vocab_size * p->dim;
    uint64_t off_es = off;   off += (uint64_t)p->vocab_size * 4;
    uint64_t off_layers = off;
    for (int l = 0; l < L; l++) off += LBYTES(l);
    uint64_t off_cq = 0, off_cs = 0;
    if (!shared) { off_cq = off; off += (uint64_t)p->vocab_size * p->dim; off_cs = off; off += (uint64_t)p->vocab_size * 4; }
    if (off > (uint64_t)size) {
        fprintf(stderr, "model eksik: %llu bayt gerekli, %llu var\n", (unsigned long long)off, (unsigned long long)size);
        return -4;
    }
    // buradan sonra her deger <= size, yani size_t'ye sigar
    size_t need = (size_t)off, lb = (size_t)lb64;
    t->data_size = need;
    t->layers_off = off_layers;
    t->layer_bytes = lb;

    t->file_seq_len = p->seq_len;
    if (o->seq_len_cap > 0 && o->seq_len_cap < p->seq_len) p->seq_len = o->seq_len_cap;
    if (malloc_run_state_ternary(&t->state, p) != 0) { free_transformer(t); return -5; }

    // PSRAM'e ne kadar kopyalanacak? Ya hepsi, ya da katman sinirinda biten en uzun on ek:
    // [baslik+normlar+embedding+ilk k katman] PSRAM'de, kalan katmanlar kaynakta (flash mmap).
    size_t limit = o->copy_limit;
    if (o->copy_reserve) {
        size_t fb = llm_large_free_block();
        size_t avail = fb > o->copy_reserve ? fb - o->copy_reserve : 0;
        if (avail < limit) limit = avail;
    }
    size_t n_copy = 0;
    if (limit >= need) n_copy = need;
    else {
        // katman sinirlari: b_k = off_layers + sum_{l<k} LBYTES(l); en buyuk b_k <= limit
        uint64_t b = off_layers;
        for (int k = 0; k <= L; k++) {
            if (b > limit) break;
            n_copy = (size_t)b;
            if (k < L) b += LBYTES(k);
        }
    }
    if (o->read && n_copy != need) {
        fprintf(stderr, "model PSRAM'e tam sigmiyor (%u / %u bayt yer): okuyucu modunda kismi kopya yok "
                "(kalan katmanlar flash mmap ister; 16 MB ustu eslenemez). seq_len ya da rezervi kucultun\n",
                (unsigned)limit, (unsigned)need);
        free_transformer(t);
        return -9;
    }
    unsigned char *cp = NULL;
    if (n_copy) {
        cp = llm_alloc_large(n_copy);
        if (!cp && o->read) {
            fprintf(stderr, "%u bayt PSRAM ayrilamadi\n", (unsigned)n_copy);
            free_transformer(t);
            return -9;
        }
        if (!cp) { fprintf(stderr, "uyari: %u bayt kopya ayrilamadi, kaynaktan okunacak\n", (unsigned)n_copy); n_copy = 0; }
        else if (o->read) {
            t->owned_data = cp;
            if (o->read(o->read_ctx, 0, cp, n_copy) != 0) { fprintf(stderr, "model okunamadi\n"); free_transformer(t); return -10; }
        } else {
            memcpy(cp, h, n_copy);
            t->owned_data = cp;
        }
    }
    t->copied_bytes = n_copy;
#define AT(o_) ((o_) < n_copy ? cp + (o_) : h + (o_))

    TernaryWeights *w = &t->tw;
    w->rms_att_weight = (const float *)AT(off_att);
    w->rms_ffn_weight = (const float *)AT(off_ffn);
    w->rms_final_weight = (const float *)AT(off_fin);
    w->emb.q = (const int8_t *)AT(off_eq);
    w->emb.s = (const float *)AT(off_es);
    if (shared) w->cls = w->emb;
    else { w->cls.q = (const int8_t *)AT(off_cq); w->cls.s = (const float *)AT(off_cs); }

    t->tt_all = calloc(7 * (size_t)L, sizeof(TernaryTensor)); // q = NULL, gs = 0 (v3)
    if (!t->tt_all) { free_transformer(t); return -5; }
    TernaryTensor **mats[7] = {&w->wq, &w->wk, &w->wv, &w->wo, &w->w1, &w->w2, &w->w3};
    for (int m = 0; m < 7; m++) *mats[m] = t->tt_all + (size_t)m * L;
    long n_bad = 0;
    size_t lo = off_layers;
    for (int l = 0; l < L; l++) {
        for (int m = 0; m < 7; m++) {
            TernaryTensor *tt = *mats[m] + l;
            if (layer_format(t, l)) { // v4 int8 katman: s[out] fp32, q[out][in] int8
                tt->s = (const float *)AT(lo); lo += (size_t)shp[m][0] * 4;
                tt->q = (const int8_t *)AT(lo); lo += (size_t)shp[m][0] * shp[m][1];
                continue;
            }
            size_t nb = (size_t)shp[m][0] * (shp[m][1] / 4);
            size_t ng = gs ? ((size_t)shp[m][1] + gs - 1) / gs : 1;
            tt->gs = (int)gs;
            if (t->scale_fp16) { // v4 fp16 grup olcekleri, blok 4 bayta dolgulu
                tt->sh = (const uint16_t *)AT(lo);
                lo += ((size_t)shp[m][0] * 2 * ng + 3) & ~(size_t)3;
            } else {
                tt->s = (const float *)AT(lo); lo += (size_t)shp[m][0] * 4 * ng;
            }
            tt->p = (const uint8_t *)AT(lo); lo += nb;
            if ((uintptr_t)tt->p & 3) { fprintf(stderr, "ternary agirlik 4 bayt hizali degil\n"); free_transformer(t); return -11; }
            // gecersiz kod (11b): bir 2-bit alanin iki biti de 1 mi?
            for (size_t i = 0; i < nb; i++) n_bad += ((tt->p[i] & (tt->p[i] >> 1)) & 0x55) != 0;
        }
    }
#undef AT
#undef LBYTES
    if (n_bad) { fprintf(stderr, "%ld baytta gecersiz trit kodu (11b)\n", n_bad); free_transformer(t); return -8; }
    init_trit_lut();
    // RoPE frekanslari bir kez (HF: inv_freq = 1 / theta^(2j/head_size), fp32)
    for (int j = 0; j < head_size / 2; j++)
        t->state.inv_freq[j] = llm_inv_pow(t->rope_theta, (float)(2 * j) / (float)head_size);
    return 0;
}

static void rmsnorm_eps(float *o, const float *x, const float *weight, int size, float eps) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    ss += eps;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

// Token basi int8 aktivasyon: x_s = max(max|x|/127, eps); q = clamp(rint(x/x_s)).
// rintf = yarim -> cift (torch.round ile ayni); 1/x_s ile carpma DEGIL, bolme (runt.c).
static float quantize_act(int8_t *q, const float *x, int n, float eps) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float s = amax / 127.0f;
    if (s < eps) s = eps;
    for (int i = 0; i < n; i++) {
        float v = rintf(x[i] / s);
        if (v > 127.0f) v = 127.0f;
        if (v < -128.0f) v = -128.0f;
        q[i] = (int8_t)v;
    }
    return s;
}

// ----------------------------------------------------------------------------
// 2 cekirdek: cikti satirlarini bolme (ESP32-P4'te 2 HP RISC-V cekirdegi)
//
// Is bolumu: bir matris-vektor carpiminin (ve siniflandiricinin, attention head'lerinin)
// cikti satirlari [0, mid) cekirdek 0'da (cagiran gorev), [mid, n) cekirdek 1'de (kalici
// isci gorevi) hesaplanir. Her satir HANGI cekirdekte olursa olsun AYNI fonksiyonla, ayni
// sirayla hesaplanir; satirlar arasi toplama yoktur. Bu yuzden sonuc bit-bit aynidir.
// Satirlar arasi indirgemeler (rmsnorm toplami, aktivasyon max'i, softmax, RoPE, artik
// toplama, SwiGLU) BOLUNMEZ: cekirdek 0'da, tek basina, eskisi gibi calisir.
//
// Esitleme: cagiran is tanimini (fn, ctx, aralik) yazar, release cit + gorev bildirimi
// (xTaskNotifyGive) ile isciyi uyandirir, kendi yarisini hesaplar, sonra iscinin "done"
// bayragini acquire ile bekler (kisa donen bekleme). Isci isi bitirince sonuclari yazdiktan
// SONRA done'u release ile yazar. ESP32-P4'te iki cekirdek L1 veri onbellegini, L2'yi ve
// PSRAM onbellegini paylasir (donanim tutarli); citler derleyici/islemci yeniden siralamasini
// engeller. Her is icin yeni gorev OLUSTURULMAZ.
#ifndef LLM_CORES
#if defined(ESP_PLATFORM) && defined(CONFIG_LLM_CORES) && !defined(CONFIG_FREERTOS_UNICORE)
#define LLM_CORES CONFIG_LLM_CORES
#else
#define LLM_CORES 1
#endif
#endif
// PC (test/host_ternary.c): LLM_CORES=2 iken 1 = gercek ikinci is parcacigi (pthread),
// 0 = ayni is parcaciginda iki yari sirayla (once ust yari, sonra alt yari).
#ifndef LLM_HOST_THREADS
#define LLM_HOST_THREADS 1
#endif
// Bu konumdan kisa dizilerde attention'i bolmeye degmez (sonuc her durumda ayni)
#define LLM_PAR_ATT_MIN_POS 8

typedef void (*par_fn)(void *ctx, int i0, int i1);

static int g_cores = LLM_CORES;
static LlmParStats g_ps;

int llm_cores_max(void) { return LLM_CORES; }
int llm_get_cores(void) { return g_cores; }
int llm_set_cores(int n) {
    g_cores = n < 1 ? 1 : (n > LLM_CORES ? LLM_CORES : n);
    return g_cores;
}
void llm_par_stats(LlmParStats *out) { *out = g_ps; }

#if LLM_CORES > 1
static struct {
    par_fn fn;
    void *ctx;
    int i0, i1;
    int64_t busy_us;          // iscinin toplam calisma suresi (cekirdek 1)
    volatile uint32_t done;   // isci -> cagiran (release/acquire)
    volatile uint32_t seq;    // cagiran -> isci (yalnizca PC is parcacigi)
    int state;                // 0: kurulmadi, 1: hazir, -1: kurulamadi
} g_w;

static void worker_run(void) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    int64_t t0 = llm_time_us();
    g_w.fn(g_w.ctx, g_w.i0, g_w.i1);
    g_w.busy_us += llm_time_us() - t0;
    __atomic_store_n(&g_w.done, 1, __ATOMIC_RELEASE);
}

#if defined(ESP_PLATFORM)
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
static TaskHandle_t g_worker;
static void worker_main(void *arg) {
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY); // is gelene kadar uyur (IDLE1 calisabilir)
        worker_run();
    }
}
static int worker_ready(void) {
    if (g_w.state == 0) {
        // cagiranla ayni oncelik; cekirdek 1'e sabit, tek seferlik kurulum
        BaseType_t ok = xTaskCreatePinnedToCore(worker_main, "llm_w1", 4096, NULL, uxTaskPriorityGet(NULL),
                                                &g_worker, 1);
        g_w.state = ok == pdPASS ? 1 : -1;
        if (ok != pdPASS) fprintf(stderr, "llm: cekirdek 1 iscisi kurulamadi, tek cekirdek\n");
    }
    if (g_w.state == 1) {
        // Isci her par_for'da cagiranin onceligini izler: daha yuksek oncelikli bir cagiran
        // isciyi hic calistirmadan done'u bekleyip kilitlenmesin. (Cagiran cekirdek 0'a sabit
        // olmali; app_main llm gorevini cekirdek 0'a sabitler.)
        static UBaseType_t last_pr = (UBaseType_t)-1;
        UBaseType_t pr = uxTaskPriorityGet(NULL);
        if (pr != last_pr) { vTaskPrioritySet(g_worker, pr); last_pr = pr; }
    }
    // cagiran cekirdek 1'deyse isciyle ayni cekirdegi paylasir: bolmenin anlami yok
    return g_w.state == 1 && xPortGetCoreID() == 0;
}
static void worker_kick(void) { xTaskNotifyGive(g_worker); }
static inline void cpu_relax(void) { __asm__ volatile("nop"); }
#elif LLM_HOST_THREADS
#include <pthread.h>
#include <sched.h>
static void *worker_main(void *arg) {
    (void)arg;
    uint32_t seen = 0;
    for (;;) {
        uint32_t s;
        while ((s = __atomic_load_n(&g_w.seq, __ATOMIC_ACQUIRE)) == seen) sched_yield();
        seen = s;
        worker_run();
    }
    return NULL;
}
static int worker_ready(void) {
    if (g_w.state == 0) {
        pthread_t th;
        g_w.state = pthread_create(&th, NULL, worker_main, NULL) == 0 ? 1 : -1;
        if (g_w.state == 1) pthread_detach(th);
    }
    return g_w.state == 1;
}
static void worker_kick(void) { __atomic_add_fetch(&g_w.seq, 1, __ATOMIC_RELEASE); }
static inline void cpu_relax(void) { sched_yield(); }
#else
// PC, is parcacigi yok: "isci" yarisini hemen, cagirandan ONCE calistir (sira bagimsizligini sinar)
static int worker_ready(void) { return 1; }
static void worker_kick(void) { worker_run(); }
static inline void cpu_relax(void) {}
#endif
#endif // LLM_CORES > 1

// fn(ctx, 0, n) ile ayni isi yapar; 2 cekirdekte [0,mid) burada, [mid,n) iscide.
// align: bolme noktasi bu katta (64 bayt onbellek satiri paylasilmasin diye).
// Cekirdek 1 gec uyandigi icin cekirdek 0 yukari yuvarlanmis yariyi alir.
static void par_for(par_fn fn, void *ctx, int n, int align) {
#if LLM_CORES > 1
    if (g_cores > 1 && n >= 2 * align && worker_ready()) {
        int mid = (n + 1) / 2;
        mid = (mid + align - 1) / align * align;
        if (mid >= n) { fn(ctx, 0, n); return; }
        int64_t t0 = llm_time_us();
        g_w.fn = fn; g_w.ctx = ctx; g_w.i0 = mid; g_w.i1 = n;
        __atomic_store_n(&g_w.done, 0, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE); // is tanimi + girdiler (TMAC tablosu, xq, x) isciye gorunur
        worker_kick();
        fn(ctx, 0, mid);
        int64_t t1 = llm_time_us();
        while (!__atomic_load_n(&g_w.done, __ATOMIC_ACQUIRE)) cpu_relax();
        int64_t t2 = llm_time_us();
        g_ps.par_us += t2 - t0;
        g_ps.wait_us += t2 - t1;
        g_ps.core1_us = g_w.busy_us;
        g_ps.n_dispatch++;
        return;
    }
#else
    (void)align;
#endif
    int64_t t0 = llm_time_us();
    fn(ctx, 0, n);
    g_ps.par_us += llm_time_us() - t0;
}

#if LLM_HAVE_TMAC
// TMAC tablosu: her 4'lu aktivasyon grubu g icin, bir agirlik baytinin alabilecegi 256
// degerin hepsinin kismi toplamini onceden hesapla:
//   tbl[g][b] = sum_k X_q[4g+k] * (((b >> 2k) & 3) - 1)
// Ikiye bolerek: b = lo | hi<<4, lo = c0|c1<<2 (x0,x1), hi = c2|c3<<2 (x2,x3)
//   tbl[g][b] = LO[lo] + HI[hi]   (16 + 16 cift toplami, sonra 256 toplama)
// |deger| <= 4*2*128 = 1024 -> int16 yeter. Maliyet n/4*~290 islem; tablo bir kez kurulur,
// ayni girdiyi paylasan tum matrislerde (q,k,v / w1,w3) yeniden kullanilir.
// Gruplar birbirinden bagimsiz (tamsayi): 2 cekirdekte grup araligi bolunur, tablo
// matris carpimlari baslamadan once TAMAMEN kurulmus olur (ayri par_for = bariyer).
static void tmac_build_range(int16_t *tbl, const int8_t *xq, int g0, int g1) {
    for (int g = g0; g < g1; g++) {
        const int8_t *x = xq + 4 * g;
        int16_t lo[16], hi[16];
        for (int c1 = 0; c1 < 4; c1++)
            for (int c0 = 0; c0 < 4; c0++) {
                lo[c0 | (c1 << 2)] = (int16_t)((c0 - 1) * x[0] + (c1 - 1) * x[1]);
                hi[c0 | (c1 << 2)] = (int16_t)((c0 - 1) * x[2] + (c1 - 1) * x[3]);
            }
        int16_t *tg = tbl + (size_t)g * 256;
        for (int hh = 0; hh < 16; hh++) {
            int16_t hv = hi[hh];
            int16_t *dst = tg + (hh << 4);
            for (int l = 0; l < 16; l++) dst[l] = (int16_t)(lo[l] + hv);
        }
    }
}

typedef struct { int16_t *tbl; const int8_t *xq; } TmacJob;
static void tmac_job(void *c, int g0, int g1) {
    TmacJob *j = c;
    tmac_build_range(j->tbl, j->xq, g0, g1);
}

// y_i = (float)acc_i * (x_s * w_s[i]),  acc_i = sum_g tbl[g][row_i[g]]   (i in [i0, i1))
// Ic dongu: 4 bayt (=16 agirlik) tek 32-bit okumayla; bayt basina 1 tablo okuma + 1 toplama.
// 4 ayri toplayici (bagimlilik zinciri kisa); tamsayi oldugu icin sira serbest.
static void matmul_ternary_tmac(float *xout, const int16_t *tbl, float xs, const TernaryTensor *w, int n, int i0,
                           int i1) {
    int nb = n / 4; // satir basi bayt (n % 16 == 0 -> nb % 4 == 0)
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        const int16_t *tb = tbl;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int b = 0; b < nb; b += 4, tb += 1024) {
            uint32_t wv;
            wv = ld32(row + b); // little-endian: bayt b -> bitler 0..7
            a0 += tb[wv & 0xff];
            a1 += tb[256 + ((wv >> 8) & 0xff)];
            a2 += tb[512 + ((wv >> 16) & 0xff)];
            a3 += tb[768 + (wv >> 24)];
        }
        xout[i] = (float)(a0 + a1 + a2 + a3) * (xs * w->s[i]);
    }
}

// v4 grup olcegi (TMAC): satir i, grup g = sutunlar [g*gs, min((g+1)*gs, n)) = baytlar [g*gs/4, ..)
//   acc_g = sum tbl[..] (int32, TAM; grup ici sira serbest)
//   sum = 0; g = 0..ng-1 SIRAYLA: sum += (float)acc_g * w_s[i][g];   y_i = sum * x_s
// Bu fp32 sira runt.c matmul_ternary_grp ile AYNI (bit-bit). gs % 16 == 0 -> grup 4 baytin kati.
static void matmul_ternary_grp_tmac(float *xout, const int16_t *tbl, float xs, const TernaryTensor *w, int n, int i0,
                               int i1) {
    int nb = n / 4, gb = w->gs / 4, ng = (n + w->gs - 1) / w->gs;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        size_t k0 = (size_t)i * ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int b0 = g * gb, b1 = b0 + gb < nb ? b0 + gb : nb;
            const int16_t *tb = tbl + (size_t)b0 * 256;
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int b = b0; b < b1; b += 4, tb += 1024) {
                uint32_t wv;
                wv = ld32(row + b);
                a0 += tb[wv & 0xff];
                a1 += tb[256 + ((wv >> 8) & 0xff)];
                a2 += tb[512 + ((wv >> 16) & 0xff)];
                a3 += tb[768 + (wv >> 24)];
            }
            sum += (float)(a0 + a1 + a2 + a3) * grp_scale(w, k0 + g);
        }
        xout[i] = sum * xs;
    }
}
#endif

// LUT4: bayt -> 4 trit (TRIT_LUT), 4 carp-topla (runt.c RUNT_MATMUL=0)
static void matmul_ternary_lut4(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int i0,
                           int i1) {
    int nb = n / 4;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        int32_t acc = 0;
        for (int b = 0; b < nb; b++) {
            const int8_t *tr = TRIT_LUT[row[b]];
            const int8_t *x = xq + 4 * b;
            acc += (int32_t)x[0] * tr[0] + (int32_t)x[1] * tr[1] + (int32_t)x[2] * tr[2] + (int32_t)x[3] * tr[3];
        }
        xout[i] = (float)acc * (xs * w->s[i]);
    }
}

// v4 grup olcegi (LUT4): runt.c matmul_ternary_grp ile ayni (bit-bit)
static void matmul_ternary_grp_lut4(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int i0,
                               int i1) {
    int nb = n / 4, gb = w->gs / 4, ng = (n + w->gs - 1) / w->gs;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        size_t k0 = (size_t)i * ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int b0 = g * gb, b1 = b0 + gb < nb ? b0 + gb : nb;
            int32_t acc = 0;
            for (int b = b0; b < b1; b++) {
                const int8_t *tr = TRIT_LUT[row[b]];
                const int8_t *x = xq + 4 * b;
                acc += (int32_t)x[0] * tr[0] + (int32_t)x[1] * tr[1] + (int32_t)x[2] * tr[2] + (int32_t)x[3] * tr[3];
            }
            sum += (float)acc * grp_scale(w, k0 + g);
        }
        xout[i] = sum * xs;
    }
}

// ---------------------------------------------------------------------------
// PIE cekirdegi (ESP32-P4 SIMD). Sayisal tanim LUT4/TMAC ile ayni tamsayi:
//   acc = sum_j X_q[j] * (c_j - 1),  c_j = (bayt >> 2*(j&3)) & 3 in {0,1,2}
//       = sum_j X_q[j] * c_j  -  sum_j X_q[j]
// Ilk terim vektorle, ikinci terim (girdinin toplami) girdi basina bir kez hesaplanir.
// Vektorlestirme: 16 agirlik baytinin (64 trit) k. duzlemi C_k[t] = (bayt[t] >> 2k) & 3
// sutun 4t+k'ya karsilik gelir. Girdiyi bir kez duzlemlere ayiririz (pie_planes) ki C_k ile
// P_k'nin ayni indisli 16 bayti dogrudan carpilabilsin.
// Her 16 bayt icin 4 vmulas (s8 x s8, 16 carpim, 40 bit XACC'ye toplanir): |toplam| <= 127*2*n,
// int32'ye sigar. Duzlemleri skaler (shift+and) aciyoruz; PIE yalnizca yukleme + carp-topla.
// Uygunluk: n % 64 == 0 ve grup olcegi G % 64 == 0 (G = 0: satir basi olcek). Degilse LUT4.

// X_q'yu duzlemlere ayir: her 64 girdilik blok (= 16 agirlik baytinin tuttugu sutunlar) icin
// 4 duzlem x 16 bayt ardisik: px[64m + 16k + t] = xq[64m + 4t + k]  (m: blok, k: duzlem, t: 0..15).
// Boylece asm tek isaretciyle 64 baytlik blogu 4 x vld.128 ile sirayla okur.
static void pie_planes(const int8_t *xq, int8_t *px, int n) {
    for (int m = 0; m < n / 64; m++) {
        const int8_t *x = xq + 64 * m;
        int8_t *p = px + 64 * m;
        for (int k = 0; k < 4; k++)
            for (int t = 0; t < 16; t++) p[16 * k + t] = x[4 * t + k];
    }
}

// Grup toplamlari ps[g] = sum_{j in grup g} X_q[j]  (gs = 0: tek grup = tum girdi)
static void pie_sums(const int8_t *xq, int32_t *ps, int n, int gs) {
    if (gs <= 0) gs = n;
    int ng = (n + gs - 1) / gs;
    for (int g = 0; g < ng; g++) {
        int j1 = (g + 1) * gs < n ? (g + 1) * gs : n;
        int32_t s = 0;
        for (int j = g * gs; j < j1; j++) s += xq[j];
        ps[g] = s;
    }
}

// xespv assembler'i esp.vld.128.ip adres yazmaci olarak yalnizca x8..x15 kabul eder (a6/a7/t1 "illegal
// operands"): asm operandlari a4/a5'e sabitlenir.
// sum_{b in [b0,b1)} sum_k P_k[b..b+15] * C_k(row[b..b+15])  -- b0, b1 16'nin kati, px 16 bayt hizali
#if LLM_PIE_ASM
static inline int32_t pie_dot(const uint8_t *row, const int8_t *px, int b0, int b1) {
    uint32_t cw[16] __attribute__((aligned(16))); // 4 duzlem x 16 bayt kod
    const int8_t *xp = px + 4 * b0; // blok m = b0/16 -> 64m = 4*b0
    int32_t r;
    __asm__ volatile("esp.zero.xacc" ::: "memory");
    for (int b = b0; b < b1; b += 16) {
        // 16 bayt = 4 kelime; duzlem k = (kelime >> 2k) & 0x03030303 (her bayttan k. kod); 16 depo + 12 shift
        const uint32_t m = 0x03030303u;
        uint32_t w0 = ld32(row + b), w1 = ld32(row + b + 4), w2 = ld32(row + b + 8), w3 = ld32(row + b + 12);
        cw[0] = w0 & m;          cw[1] = w1 & m;          cw[2] = w2 & m;          cw[3] = w3 & m;
        cw[4] = (w0 >> 2) & m;   cw[5] = (w1 >> 2) & m;   cw[6] = (w2 >> 2) & m;   cw[7] = (w3 >> 2) & m;
        cw[8] = (w0 >> 4) & m;   cw[9] = (w1 >> 4) & m;   cw[10] = (w2 >> 4) & m;  cw[11] = (w3 >> 4) & m;
        cw[12] = (w0 >> 6) & m;  cw[13] = (w1 >> 6) & m;  cw[14] = (w2 >> 6) & m;  cw[15] = (w3 >> 6) & m;
        register const uint32_t *cp __asm__("a4") = cw; // adres yazmaclari sabit (x8..x15: bkz. yukari)
        register const int8_t *xr __asm__("a5") = xp;
        __asm__ volatile(
            "esp.vld.128.ip q0, %[c], 16\n\t"
            "esp.vld.128.ip q1, %[x], 16\n\t"
            "esp.vmulas.s8.xacc q0, q1\n\t"
            "esp.vld.128.ip q2, %[c], 16\n\t"
            "esp.vld.128.ip q3, %[x], 16\n\t"
            "esp.vmulas.s8.xacc q2, q3\n\t"
            "esp.vld.128.ip q4, %[c], 16\n\t"
            "esp.vld.128.ip q5, %[x], 16\n\t"
            "esp.vmulas.s8.xacc q4, q5\n\t"
            "esp.vld.128.ip q6, %[c], 16\n\t"
            "esp.vld.128.ip q7, %[x], 16\n\t"
            "esp.vmulas.s8.xacc q6, q7\n\t"
            : [c] "+r"(cp), [x] "+r"(xr)
            :
            : "memory");
        xp = xr;
    }
    __asm__ volatile("esp.movx.r.xacc.l %0" : "=r"(r) :: "memory"); // XACC'nin dusuk 32 biti
    return r;
}
#else
// Skaler referans: vektor komutlariyla ayni toplam (duzlem duzlem, 16'lik bloklar)
static inline int32_t pie_dot(const uint8_t *row, const int8_t *px, int b0, int b1) {
    int32_t acc = 0;
    for (int b = b0; b < b1; b += 16)
        for (int k = 0; k < 4; k++)
            for (int t = 0; t < 16; t++) acc += (int32_t)px[4 * b + 16 * k + t] * ((row[b + t] >> (2 * k)) & 3);
    return acc;
}
#endif

static inline int pie_eligible(const Transformer *t, const TernaryTensor *w, int n) {
    return !w->q && w->p && n % 64 == 0 && w->gs == t->group_size && (w->gs == 0 || w->gs % 64 == 0);
}

// y_i = (float)acc_i * (x_s * w_s[i])  |  grup: sum = sum_g (float)acc_g * w_s[i][g] (g sirayla), y_i = sum * x_s
// (LUT4/TMAC ile ayni fp32 sirasi; acc = pie_dot - girdi toplami)
static void matmul_ternary_pie(float *xout, const RunState *s, float xs, const TernaryTensor *w, int n, int i0,
                               int i1) {
    int nb = n / 4;
    if (w->gs == 0) {
        for (int i = i0; i < i1; i++) {
            const uint8_t *row = w->p + (size_t)i * nb;
            int32_t acc = pie_dot(row, s->pie_x, 0, nb) - s->pie_sum[0];
            xout[i] = (float)acc * (xs * w->s[i]);
        }
        return;
    }
    int gb = w->gs / 4, ng = (n + w->gs - 1) / w->gs;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        size_t k0 = (size_t)i * ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int b0 = g * gb, b1 = b0 + gb < nb ? b0 + gb : nb;
            int32_t acc = pie_dot(row, s->pie_x, b0, b1) - s->pie_sum[g];
            sum += (float)acc * grp_scale(w, k0 + g);
        }
        xout[i] = sum * xs;
    }
}

// Acilis sinamasi: PIE yolu (duzlem ayirma + pie_dot) saf tanimla (sutun sirasinda dogrudan
// toplam) karsilastirilir; rastgele + uc degerler, farkli aralik/uzunluklar. Her cekirdekte
// (cagiran ve cekirdek 1 iscisi) ayri kosulur. Tek uyusmazlik -> PIE kullanilmaz (LUT4'e duser).
#define PIE_ST_N 1536
typedef struct { int ok[2]; } PieStCtx;
static int8_t st_xq[2][PIE_ST_N] __attribute__((aligned(16)));
static int8_t st_px[2][PIE_ST_N] __attribute__((aligned(16)));
static uint8_t st_row[2][PIE_ST_N / 4] __attribute__((aligned(16)));

static void pie_selftest_job(void *c, int i0, int i1) {
    PieStCtx *ctx = c;
    for (int id = i0; id < i1; id++) {
        uint32_t rng = 0x9e3779b9u + 7919u * (uint32_t)id;
        int ok = !llm_pie_force_fail;
        for (int trial = 0; trial < 6 && ok; trial++) {
            int n = trial < 3 ? 256 : PIE_ST_N, nb = n / 4;
            for (int j = 0; j < n; j++) {
                rng = rng * 1664525u + 1013904223u;
                int v = (int)((rng >> 16) % 256) - 128;
                if (trial == 2 || trial == 4) v = 127;          // en buyuk pozitif
                if (trial == 5) v = -128;                        // en buyuk negatif
                st_xq[id][j] = (int8_t)v;
            }
            for (int b = 0; b < nb; b++) {
                uint32_t byte = 0;
                for (int k = 0; k < 4; k++) {
                    rng = rng * 1664525u + 1013904223u;
                    uint32_t code = (trial >= 4) ? 2u : (rng >> 16) % 3u; // kodlar yalnizca 0..2
                    byte |= code << (2 * k);
                }
                st_row[id][b] = (uint8_t)byte;
            }
            pie_planes(st_xq[id], st_px[id], n);
            int ranges[3][2] = {{0, nb}, {16, nb - 16 > 16 ? nb - 16 : nb}, {nb - 16, nb}};
            for (int r = 0; r < 3 && ok; r++) {
                int b0 = ranges[r][0], b1 = ranges[r][1];
                int32_t want = 0;
                for (int b = b0; b < b1; b++)
                    for (int k = 0; k < 4; k++) want += (int32_t)st_xq[id][4 * b + k] * ((st_row[id][b] >> (2 * k)) & 3);
                if (pie_dot(st_row[id], st_px[id], b0, b1) != want) ok = 0;
            }
        }
        ctx->ok[id] = ok;
    }
}

static void pie_selftest_run(void) {
    PieStCtx ctx = {{0, 0}};
    int save = g_cores, two = 0;
#if LLM_CORES > 1
    g_cores = LLM_CORES; // 1 cekirdek modunda bile isci varsa sina (par_for bolsun)
    two = worker_ready();
    if (!two) g_cores = save;
#endif
    par_for(pie_selftest_job, &ctx, 2, 1);
    g_cores = save;
    int ok = ctx.ok[0] && (!two || ctx.ok[1]);
    g_pie_state = ok ? 1 : -1;
    g_pie_c1 = two;
    char c1[4] = "-";
    if (two) snprintf(c1, sizeof(c1), "%d", ctx.ok[1]);
    fprintf(stderr, "llm: PIE sinamasi %s (cekirdek0=%d cekirdek1=%s, %s)%c", ok ? "GECTI" : "BASARISIZ -> LUT4",
            ctx.ok[0], c1, LLM_PIE_ASM ? "PIE komutlari" : "skaler referans", 10);
}

// act_quant = 0: fp32 aktivasyon x ternary, sonra * w_s (runt.c matmul_ternary_f32, ayni sira).
// Satir ici float toplama sirasi satir basina sabit (j = 0..n-1); satirlar bolunebilir.
static void matmul_ternary_f32(float *xout, const float *x, const TernaryTensor *w, int n, int i0, int i1) {
    int nb = n / 4;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8_t *tr = TRIT_LUT[row[b]];
            for (int k = 0; k < 4; k++) acc += tr[k] * x[4 * b + k];
        }
        xout[i] = acc * w->s[i];
    }
}

// v4 grup olcegi, fp32 aktivasyon (runt.c matmul_ternary_grp_f32 ile ayni sira)
static void matmul_ternary_grp_f32(float *xout, const float *x, const TernaryTensor *w, int n, int i0, int i1) {
    int nb = n / 4, gb = w->gs / 4, ng = (n + w->gs - 1) / w->gs;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = w->p + (size_t)i * nb;
        size_t k0 = (size_t)i * ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int b0 = g * gb, b1 = b0 + gb < nb ? b0 + gb : nb;
            float acc = 0.0f;
            for (int b = b0; b < b1; b++) {
                const int8_t *tr = TRIT_LUT[row[b]];
                for (int k = 0; k < 4; k++) acc += tr[k] * x[4 * b + k];
            }
            sum += acc * grp_scale(w, k0 + g);
        }
        xout[i] = sum;
    }
}

// v4 int8 katman (karisik hassasiyet): y_i = (float)(sum_j X_q[j] * Q[i][j]) * (x_s * w_s[i])
// Tamsayi toplam -> sira serbest (4 toplayici); runt.c matmul_int8 ile bit-bit ayni.
static void matmul_int8(float *xout, const int8_t *xq, float xs, const TernaryTensor *w, int n, int i0, int i1) {
    for (int i = i0; i < i1; i++) {
        const int8_t *q = w->q + (size_t)i * n;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int j = 0; j < n; j += 4) { // n % 16 == 0
            a0 += (int32_t)xq[j] * q[j];
            a1 += (int32_t)xq[j + 1] * q[j + 1];
            a2 += (int32_t)xq[j + 2] * q[j + 2];
            a3 += (int32_t)xq[j + 3] * q[j + 3];
        }
        xout[i] = (float)(a0 + a1 + a2 + a3) * (xs * w->s[i]);
    }
}

// v4 int8 katman, fp32 aktivasyon: acc = sum_j x[j] * Q[i][j] (fp32, j sirayla); y_i = acc * w_s[i]
static void matmul_int8_f32(float *xout, const float *x, const TernaryTensor *w, int n, int i0, int i1) {
    for (int i = i0; i < i1; i++) {
        const int8_t *q = w->q + (size_t)i * n;
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += x[j] * (float)q[j];
        xout[i] = acc * w->s[i];
    }
}

// BitLinear girdisi: x bir kez int8'e cevrilir (+ TMAC tablosu kurulur); ayni girdiyi
// paylasan matrisler (q,k,v ve w1,w3) icin tekrar edilmez. quantize_act (max|x| indirgemesi)
// tek cekirdekte kalir; TMAC tablosu gruplara bolunerek 2 cekirdekte kurulur.
typedef struct { const float *x; float xs; } ActIn;

// tmac = 0: girdiyi yalnizca int8 matrisler (v4 int8 katman) kullanir, TMAC tablosu kurulmaz.
static ActIn act_in_ex(Transformer *t, const float *x, int n, int tmac) {
    ActIn a = {x, 0.0f};
    if (t->act_quant) {
        a.xs = quantize_act(t->state.xq, x, n, t->act_eps);
        if (g_kernel == LLM_K_PIE && (g_pie_state == 0 || (g_pie_state == 1 && !g_pie_c1 && g_cores > 1)))
            pie_selftest_run(); // sinanmadi ya da cekirdek 1 henuz sinanmadi
        int ek = eff_kernel();
        if (tmac) {
#if LLM_HAVE_TMAC
            if (ek == LLM_K_TMAC) {
                TmacJob j = {t->state.tmac, t->state.xq};
                par_for(tmac_job, &j, n / 4, 8); // 8 grup = 4 KiB tablo
            }
#endif
            if (ek == LLM_K_PIE && n % 64 == 0) { // uygun olmayan n: mv_job LUT4'e duser
                pie_planes(t->state.xq, t->state.pie_x, n);
                pie_sums(t->state.xq, t->state.pie_sum, n, t->group_size);
            }
        }
    }
    return a;
}

// Ayni girdiyi paylasan 1-3 matris tek is olarak: satir uzayi matrislerin art arda
// eklenmesi (q|k|v ya da w1|w3), bolme noktasi bu birlesik uzayda -> cekirdekler dengeli
// ve esitleme sayisi az (katman basina 5 + siniflandirici 1).
typedef struct { float *out; const TernaryTensor *w; int d; } MvOut;
typedef struct { Transformer *t; ActIn a; int n, nm; MvOut m[3]; } MvJob;

static void mv_job(void *c, int r0, int r1) {
    MvJob *j = c;
    Transformer *t = j->t;
    int base = 0;
    for (int k = 0; k < j->nm; k++) {
        const MvOut *m = &j->m[k];
        int i0 = r0 - base, i1 = r1 - base;
        if (i0 < 0) i0 = 0;
        if (i1 > m->d) i1 = m->d;
        if (i0 < i1) {
            if (m->w->q) { // v4 int8 katman
                if (t->act_quant) matmul_int8(m->out, t->state.xq, j->a.xs, m->w, j->n, i0, i1);
                else matmul_int8_f32(m->out, j->a.x, m->w, j->n, i0, i1);
            } else if (t->act_quant) {
                int ek = eff_kernel();
#if LLM_HAVE_TMAC
                if (ek == LLM_K_TMAC) {
                    if (m->w->gs) matmul_ternary_grp_tmac(m->out, t->state.tmac, j->a.xs, m->w, j->n, i0, i1);
                    else matmul_ternary_tmac(m->out, t->state.tmac, j->a.xs, m->w, j->n, i0, i1);
                } else
#endif
                if (ek == LLM_K_PIE && pie_eligible(t, m->w, j->n)) {
                    matmul_ternary_pie(m->out, &t->state, j->a.xs, m->w, j->n, i0, i1);
                } else if (m->w->gs) {
                    matmul_ternary_grp_lut4(m->out, t->state.xq, j->a.xs, m->w, j->n, i0, i1);
                } else {
                    matmul_ternary_lut4(m->out, t->state.xq, j->a.xs, m->w, j->n, i0, i1);
                }
            } else if (m->w->gs) {
                matmul_ternary_grp_f32(m->out, j->a.x, m->w, j->n, i0, i1);
            } else {
                matmul_ternary_f32(m->out, j->a.x, m->w, j->n, i0, i1);
            }
        }
        base += m->d;
    }
}

static void bitlinear_n(Transformer *t, ActIn a, int n, int nm, const MvOut *m) {
    MvJob j = {t, a, n, nm, {{0}}};
    int rows = 0;
    for (int k = 0; k < nm; k++) { j.m[k] = m[k]; rows += m[k].d; }
    par_for(mv_job, &j, rows, 16); // 16 satir x 4 bayt = 64 bayt cikti siniri
}

static void bitlinear(Transformer *t, float *out, ActIn a, const TernaryTensor *w, int n, int d) {
    MvOut m = {out, w, d};
    bitlinear_n(t, a, n, 1, &m);
}

// siniflandirici (int8 embedding, fp32 aktivasyon): logits[v] = s[v] * sum_j x[j]*q[v][j]
// (satir ici toplama sirasi sabit; satirlar = sozluk, cekirdeklere bolunur)
typedef struct { float *logits; const float *x; const RowInt8 *w; int dim; } ClsJob;
static void cls_job(void *c, int v0, int v1) {
    ClsJob *j = c;
    for (int v = v0; v < v1; v++) {
        const int8_t *q = j->w->q + (size_t)v * j->dim;
        float acc = 0.0f;
        for (int k = 0; k < j->dim; k++) acc += j->x[k] * (float)q[k];
        j->logits[v] = acc * j->w->s[v];
    }
}

// Attention: head'ler birbirinden bagimsiz (her head kendi att satirini, kendi softmax'ini
// ve kendi xb dilimini yazar) -> head araligi bolunur; head ici islem sirasi aynen kalir.
typedef struct { RunState *s; const Config *p; size_t loff; int pos, kv_dim, kv_mul, head_size; } AttJob;
static void att_job(void *c, int h0, int h1) {
    AttJob *j = c;
    RunState *s = j->s;
    int head_size = j->head_size, kv_dim = j->kv_dim, pos = j->pos;
    for (int h = h0; h < h1; h++) {
        float *q = s->q + h * head_size;
        float *att = s->att + h * j->p->seq_len;
        for (int tt = 0; tt <= pos; tt++) {
            float *k = s->key_cache + j->loff + (size_t)tt * kv_dim + (h / j->kv_mul) * head_size;
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) score += q[i] * k[i];
            att[tt] = score / sqrtf((float)head_size);
        }
        softmax_det(att, pos + 1);
        float *xb = s->xb + h * head_size;
        memset(xb, 0, head_size * sizeof(float));
        for (int tt = 0; tt <= pos; tt++) {
            float *v = s->value_cache + j->loff + (size_t)tt * kv_dim + (h / j->kv_mul) * head_size;
            float aw = att[tt];
            for (int i = 0; i < head_size; i++) xb[i] += aw * v[i];
        }
    }
}

static float *forward_ternary(Transformer *t, int token, int pos) {
    Config *p = &t->config;
    TernaryWeights *w = &t->tw;
    RunState *s = &t->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    float eps = t->norm_eps;

    // embedding satiri: x = q[token] * s[token] (int8 -> fp32)
    {
        const int8_t *q = w->emb.q + (size_t)token * dim;
        float sc = w->emb.s[token];
        for (int i = 0; i < dim; i++) x[i] = (float)q[i] * sc;
    }
    // bu pozisyonun RoPE cos/sin'i: tum katmanlar ve head'ler icin bir kez
    for (int j = 0; j < head_size / 2; j++) {
        float ang = (float)pos * s->inv_freq[j];
        s->rope_cs[2 * j] = llm_cosf(ang);
        s->rope_cs[2 * j + 1] = llm_sinf(ang);
    }

    for (int l = 0; l < p->n_layers; l++) {
        int tm = !layer_format(t, l); // v4 int8 katmanda TMAC tablosu gereksiz
        rmsnorm_eps(s->xb, x, w->rms_att_weight + (size_t)l * dim, dim, eps);
        ActIn a = act_in_ex(t, s->xb, dim, tm);
        MvOut qkv[3] = {{s->q, w->wq + l, dim}, {s->kbuf, w->wk + l, kv_dim}, {s->vbuf, w->wv + l, kv_dim}};
        bitlinear_n(t, a, dim, 3, qkv);

        // RoPE (ardisik ciftler; export q/k satirlarini buna gore permute etti)
        for (int i = 0; i < dim; i += 2) {
            int j = (i % head_size) / 2;
            float fcr = s->rope_cs[2 * j], fci = s->rope_cs[2 * j + 1];
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->kbuf;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        size_t loff = (size_t)l * p->seq_len * kv_dim;
        memcpy(s->key_cache + loff + (size_t)pos * kv_dim, s->kbuf, kv_dim * sizeof(float));
        memcpy(s->value_cache + loff + (size_t)pos * kv_dim, s->vbuf, kv_dim * sizeof(float));

        AttJob aj = {s, p, loff, pos, kv_dim, kv_mul, head_size};
        if (pos >= LLM_PAR_ATT_MIN_POS) par_for(att_job, &aj, p->n_heads, 1);
        else att_job(&aj, 0, p->n_heads);

        bitlinear(t, s->xb2, act_in_ex(t, s->xb, dim, tm), w->wo + l, dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm_eps(s->xb, x, w->rms_ffn_weight + (size_t)l * dim, dim, eps);
        a = act_in_ex(t, s->xb, dim, tm);
        MvOut ffn[2] = {{s->hb, w->w1 + l, hidden_dim}, {s->hb2, w->w3 + l, hidden_dim}};
        bitlinear_n(t, a, dim, 2, ffn);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + llm_expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }
        bitlinear(t, s->xb, act_in_ex(t, s->hb, hidden_dim, tm), w->w2 + l, hidden_dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm_eps(x, x, w->rms_final_weight, dim, eps);
    ClsJob cj = {s->logits, x, &w->cls, dim};
    par_for(cls_job, &cj, p->vocab_size, 16);
    return s->logits;
}

float *forward(Transformer *t, int token, int pos) {
    if (t->format == LLM_FMT_TERNARY) return forward_ternary(t, token, pos);
    return forward_fp32(t, token, pos);
}

// ----------------------------------------------------------------------------
// BPE tokenizer

static int compare_tokens(const void *a, const void *b) {
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

int build_tokenizer_from_buffer(Tokenizer *t, const void *data, size_t size, int vocab_size) {
    memset(t, 0, sizeof(*t));
    t->vocab_size = vocab_size;
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    const unsigned char *p = data, *end = p + size;
    if (size < 4) return -1;
    memcpy(&t->max_token_length, p, 4); p += 4;
    t->vocab = llm_alloc_large(vocab_size * sizeof(char *));
    t->vocab_scores = llm_alloc_large(vocab_size * sizeof(float));
    t->lens = llm_alloc_large(vocab_size * sizeof(int));
    t->arena = llm_alloc_large(size + vocab_size); // string'ler + '\0'lar icin yeterli
    if (!t->vocab || !t->vocab_scores || !t->lens || !t->arena) { free_tokenizer(t); return -2; }
    char *a = t->arena;
    for (int i = 0; i < vocab_size; i++) {
        int len;
        if (p + 8 > end) { fprintf(stderr, "tokenizer dosyasi eksik\n"); free_tokenizer(t); return -3; }
        memcpy(t->vocab_scores + i, p, 4); p += 4;
        memcpy(&len, p, 4); p += 4;
        if (len < 0 || p + len > end) { fprintf(stderr, "tokenizer dosyasi bozuk\n"); free_tokenizer(t); return -3; }
        memcpy(a, p, len); p += len;
        a[len] = '\0';
        t->vocab[i] = a;
        t->lens[i] = len;
        a += len + 1;
    }
    if (p != end) {
        // dosyada model vocab'indan fazla giris var: yanlis tokenizer (baska vocab boyutu)
        fprintf(stderr, "tokenizer giris sayisi model vocab'i (%d) ile uyusmuyor: %u bayt artti\n", vocab_size,
                (unsigned)(end - p));
        free_tokenizer(t);
        return -4;
    }
    return 0;
}

int build_tokenizer_from_file(Tokenizer *t, const char *path, int vocab_size) {
    size_t size = 0;
    void *buf = read_whole_file(path, &size);
    if (!buf) return -1;
    int rc = build_tokenizer_from_buffer(t, buf, size, vocab_size);
    llm_free(buf);
    return rc;
}

void free_tokenizer(Tokenizer *t) {
    llm_free(t->vocab); llm_free(t->vocab_scores);
    llm_free(t->arena); llm_free(t->sorted_vocab); llm_free(t->lens);
    t->vocab = NULL; t->vocab_scores = NULL; t->arena = NULL; t->sorted_vocab = NULL; t->lens = NULL;
}

const char *decode_bytes(const Tokenizer *t, int token, int *len) {
    if (token < 0 || token >= t->vocab_size) { *len = 0; return ""; }
    *len = t->lens[token];
    return t->vocab[token];
}

const char *decode(Tokenizer *t, int prev_token, int token) {
    const char *piece = t->vocab[token];
    // BOS (1) sonrasi sentencepiece bastaki boslugu atar
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // ham bayt token'lari: '<0x01>' gibi
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (const char *)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

int is_safe_piece(const char *piece) {
    if (piece == NULL || piece[0] == '\0') return 0;
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return 0;
    }
    return 1;
}

static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size) {
    TokenIndex tok = { .str = str };
    const TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

int encode(Tokenizer *t, const char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    if (text == NULL) { fprintf(stderr, "NULL metin encode edilemez\n"); return -1; }

    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = llm_alloc_large(t->vocab_size * sizeof(TokenIndex));
        if (!t->sorted_vocab) return -2;
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    char *str_buffer = malloc((t->max_token_length * 2 + 1 + 2) * sizeof(char));
    if (!str_buffer) return -2;
    size_t str_len = 0;
    *n_tokens = 0;

    if (bos) tokens[(*n_tokens)++] = 1;

    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // UTF-8 kod noktalarini tek tek isle (orijinal ile ayni)
    for (const char *c = text; *c != '\0'; c++) {
        if ((*c & 0xC0) != 0x80) {
            str_len = 0;
        }
        str_buffer[str_len++] = *c;
        str_buffer[str_len] = '\0';
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback: <unk>,<s>,</s> sonrasi bayt token'lari 3'ten baslar
            for (size_t i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;
    }

    // en yuksek skorlu ardisik cifti birlestir, birlestirilecek cift kalmayana dek
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;
        for (int i = 0; i < (*n_tokens - 1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--;
    }

    if (eos) tokens[(*n_tokens)++] = 2;
    free(str_buffer);
    return 0;
}

// ----------------------------------------------------------------------------
// Sampler

static int sample_argmax(const float *probabilities, int n) {
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

static int sample_mult(const float *probabilities, int n, float coin) {
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) return i;
    }
    return n - 1;
}

static int compare_prob(const void *a, const void *b) {
    const ProbIndex *a_ = a, *b_ = b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

static int sample_topp(const float *probabilities, int n, float topp, ProbIndex *probindex, float coin) {
    int n0 = 0;
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare_prob);
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1;
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break;
        }
    }
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) return probindex[i].index;
    }
    return probindex[last_idx].index;
}

int build_sampler(Sampler *s, int vocab_size, float temperature, float topp, unsigned long long seed) {
    s->vocab_size = vocab_size;
    s->temperature = temperature;
    s->topp = topp;
    s->rng_state = seed;
    s->probindex = llm_alloc_large(vocab_size * sizeof(ProbIndex));
    return s->probindex ? 0 : -1;
}

void free_sampler(Sampler *s) { llm_free(s->probindex); s->probindex = NULL; }

static unsigned int random_u32(unsigned long long *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
static float random_f32(unsigned long long *state) {
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler *sampler, float *logits) {
    int next;
    if (sampler->temperature == 0.0f) {
        // greedy: PC karsilastirma testi bu modu kullanir
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        for (int q = 0; q < sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        softmax(logits, sampler->vocab_size);
        float coin = random_f32(&sampler->rng_state);
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// Uretim dongusu (orijinal generate() ile ayni durum makinesi)

int generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, const char *prompt, int steps,
             int *out_tokens, int max_out, llm_token_cb cb, void *user, GenStats *stats) {
    if (prompt == NULL) prompt = "";
    memset(stats, 0, sizeof(*stats));
    if (steps <= 0 || steps > transformer->config.seq_len) steps = transformer->config.seq_len;

    int num_prompt_tokens = 0;
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int)); // +3: '\0', BOS, EOS
    if (!prompt_tokens) return -1;
    if (encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens) != 0 || num_prompt_tokens < 1) {
        fprintf(stderr, "prompt encode edilemedi\n");
        free(prompt_tokens);
        return -2;
    }
    stats->n_prompt_tokens = num_prompt_tokens;

    int64_t start = 0;
    int next;
    int token = prompt_tokens[0];
    int pos = 0;
    int n_out = 0;
    if (n_out < max_out) out_tokens[n_out++] = token;

    while (pos < steps) {
        int64_t f0 = llm_time_us();
        float *logits = forward(transformer, token, pos);
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(sampler, logits);
        }
        stats->t_forward_us += llm_time_us() - f0;
        pos++;

        if (next == 1) break; // BOS diziyi bitirir

        if (n_out < max_out) out_tokens[n_out++] = next;
        if (cb) cb(next, decode(tokenizer, token, next), user);
        token = next;

        if (start == 0) start = llm_time_us(); // ilk iterasyon (isinma) olcume girmez
    }
    int64_t end = llm_time_us();

    stats->n_tokens = n_out;
    stats->pos = pos;
    stats->t_start_us = start;
    stats->t_end_us = end;
    stats->tok_per_s = (pos > 1 && end > start) ? (pos - 1) / ((double)(end - start) / 1e6) : 0.0;
    free(prompt_tokens);
    return 0;
}

// ----------------------------------------------------------------------------
// Token id'leriyle uretim (export/c_ref/common.h generate() ile ayni durum makinesi)

int generate_ids(Transformer *t, const Tokenizer *tok, const void *grammar, const int *prompt, int n_prompt,
                 int steps, int stop_eos, int eos_id, int *gen, int *g_allowed, uint32_t *g_hash,
                 llm_token_cb cb, void *user, GenIdsStats *st) {
    const CGrammar *gr = grammar;
    int vocab_size = t->config.vocab_size, seq_len = t->config.seq_len;
    memset(st, 0, sizeof(*st));
    if (n_prompt < 1) { fprintf(stderr, "bos prompt\n"); return -1; }
    for (int i = 0; i < n_prompt; i++)
        if (prompt[i] < 0 || prompt[i] >= vocab_size) { fprintf(stderr, "id %d vocab disi\n", prompt[i]); return -1; }
    if (n_prompt + steps - 1 > seq_len) {
        steps = seq_len - n_prompt + 1;
        fprintf(stderr, "uyari: seq_len=%d, uretim %d token'a kisaltildi\n", seq_len, steps);
    }
    if (steps < 1) { fprintf(stderr, "uretilecek token yok\n"); return -2; }
    st->n_prompt = n_prompt;
    st->steps = steps;

    int n_gen = 0, token = prompt[0];
    int gstate = gr ? gr->start : 0;
    LlmParStats ps0, ps1;
    llm_par_stats(&ps0);
    st->cores = llm_get_cores();
    // onek onbellegi: prompt'un onbellekle eslesen basi atlanir. En az son prompt token'i
    // forward'a girmeli (ilk uretim logit'i ondan gelir): skip <= n_prompt-1.
    int skip = 0;
    st->prefix_len = t->prefix_len;
    if (t->prefix_len > 0) {
        skip = llm_common_prefix(prompt, n_prompt - 1, t->prefix_ids, t->prefix_len);
        token = prompt[skip];
        // pos >= skip yazilacak: onekten ayrilindiysa onbellekteki ayrilan girdiler artik gecersiz
        if (skip < t->prefix_len) t->prefix_len = skip;
    }
    st->n_skipped = skip;
    int64_t t0 = llm_time_us(), t_first = t0;
    for (int pos = skip;; pos++) {
        int64_t f0 = llm_time_us();
        float *logits = forward(t, token, pos);
        st->t_forward_us += llm_time_us() - f0;
        if (pos < n_prompt - 1) { token = prompt[pos + 1]; continue; } // prefill
        if (n_gen == 0) t_first = llm_time_us();
        if (gr && gstate != CG_DONE) {
            int64_t tm = llm_time_us();
            uint32_t hsh;
            int n_ok = cg_mask_logits(gr, gstate, (unsigned char *const *)tok->vocab, tok->lens, vocab_size,
                                      eos_id, logits, &hsh);
            st->mask_us += (double)(llm_time_us() - tm);
            if (g_allowed) g_allowed[st->n_masked] = n_ok;
            if (g_hash) g_hash[st->n_masked] = hsh;
            st->n_masked++;
            if (n_ok == 0) { fprintf(stderr, "gramer: izinli token yok (durum %d)\n", gstate); st->grammar_fail = 1; break; }
        }
        token = sample_argmax(logits, vocab_size); // esitlikte kucuk id (torch.argmax / common.h ile ayni)
        gen[n_gen++] = token;
        if (cb) { int len; const char *pc = decode_bytes(tok, token, &len); (void)len; cb(token, pc, user); }
        if (gr && gstate != CG_DONE)
            gstate = cg_advance(gr, gstate, token, (unsigned char *const *)tok->vocab, tok->lens, eos_id);
        if (n_gen >= steps) break;
        if (stop_eos && token == eos_id) break;
    }
    int64_t t1 = llm_time_us();
    st->n_gen = n_gen;
    llm_par_stats(&ps1);
    st->t_par_us = ps1.par_us - ps0.par_us;
    st->t_wait_us = ps1.wait_us - ps0.wait_us;
    st->t_core1_us = ps1.core1_us - ps0.core1_us;
    st->n_dispatch = ps1.n_dispatch - ps0.n_dispatch;
    st->t_prefill_us = t_first - t0;
    st->t_gen_us = t1 - t_first;
    st->tok_per_s = (n_gen > 1 && t1 > t_first) ? (n_gen - 1) / ((double)(t1 - t_first) / 1e6) : 0.0;
    return 0;
}
