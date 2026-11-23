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

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
int64_t llm_time_us(void) { return esp_timer_get_time(); }
#else // PC (test/host_main.c)
void *llm_alloc_large(size_t size) { return malloc(size); }
void *llm_alloc_fast(size_t size) { return malloc(size); }
void llm_free(void *p) { free(p); }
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

int build_transformer_from_buffer(Transformer *t, const void *data, size_t size, int copy) {
    memset(t, 0, sizeof(*t));
    if (size < sizeof(Config)) { fprintf(stderr, "model dosyasi cok kisa\n"); return -1; }
    const void *base = data;
    if (copy) {
        // Agirliklari PSRAM'e kopyala. (Flash XIP'ten okumak da mumkun ama PSRAM
        // ESP32-P4'te ayri ve daha hizli bir MSPI veri yolunda.)
        void *dst = llm_alloc_large(size);
        if (!dst) { fprintf(stderr, "model icin %u bayt ayrilamadi\n", (unsigned)size); return -2; }
        memcpy(dst, data, size);
        t->owned_data = dst;
        base = dst;
    }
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
    if (malloc_run_state(&t->state, c) != 0) { free_transformer(t); return -5; }
    return 0;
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

float *forward(Transformer *transformer, int token, int pos) {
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
    t->arena = llm_alloc_large(size + vocab_size); // string'ler + '\0'lar icin yeterli
    if (!t->vocab || !t->vocab_scores || !t->arena) { free_tokenizer(t); return -2; }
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
        a += len + 1;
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
    llm_free(t->arena); llm_free(t->sorted_vocab);
    t->vocab = NULL; t->vocab_scores = NULL; t->arena = NULL; t->sorted_vocab = NULL;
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
