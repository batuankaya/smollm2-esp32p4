/*
 * fp32 referans cikarim (legacy v0 .bin), PC'de derlenir.
 *
 * Karpathy llama2.c run.c'den turetilmistir (MIT lisansi, bkz. LICENSE_llama2c):
 *   https://github.com/karpathy/llama2.c/blob/master/run.c
 *
 * Orijinalden farklar:
 *  - RoPE: orijinal run.c theta=10000 ile cos/sin'i her adimda hesaplar ve
 *    dosyadaki freq_cis_real/imag tablolarini atlar. Biz bu tablolari
 *    KULLANIYORUZ. export_llama2c.py tablolari HF'nin rotary_emb modulunden
 *    (SmolLM2'nin gercek rope_theta degeriyle) yazar; eski legacy dosyalarda
 *    tablolar theta=10000 ile yazildigi icin bu degisiklik geriye uyumludur.
 *    Tablo sekli (seq_len, head_size/2): ayni head icindeki (2j, 2j+1)
 *    cifti, pos konumunda tablo[pos][j] ile dondurulur.
 *  - mmap yerine dosya tamamen bellege okunur (Windows/ESP icin tasinabilir).
 *  - Tokenizer decode-only, encode yok, sampler yok (greedy). Bkz. common.h.
 *  - RMSNorm eps = 1e-5 (llama2.c ile ayni; export bunu kontrol eder).
 */
#include <math.h>
#include <stdint.h>
#include "common.h"

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
} Config;

typedef struct {
    float *token_embedding_table; /* (vocab_size, dim) */
    float *rms_att_weight;        /* (layer, dim) */
    float *rms_ffn_weight;        /* (layer, dim) */
    float *wq, *wk, *wv, *wo;     /* (layer, out, in) */
    float *w1, *w2, *w3;
    float *rms_final_weight;      /* (dim,) */
    float *freq_cos, *freq_sin;   /* (seq_len, head_size/2) */
    float *wcls;                  /* (vocab_size, dim) */
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *key_cache, *value_cache; /* (layer, seq_len, kv_dim) */
} RunState;

typedef struct {
    Config config;
    TransformerWeights weights;
    RunState state;
    void *data;
    long file_size;
} Transformer;

static void malloc_run_state(RunState *s, Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->q = calloc(p->dim, sizeof(float));
    s->k = calloc(kv_dim, sizeof(float));
    s->v = calloc(kv_dim, sizeof(float));
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->key_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->k || !s->v ||
        !s->att || !s->logits || !s->key_cache || !s->value_cache) {
        fprintf(stderr, "malloc failed!\n"); exit(EXIT_FAILURE);
    }
}

static void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    size_t n_layers = p->n_layers;
    w->token_embedding_table = ptr; ptr += (size_t)p->vocab_size * p->dim;
    w->rms_att_weight = ptr;        ptr += n_layers * p->dim;
    w->wq = ptr;                    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;                    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;                    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;                    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;        ptr += n_layers * p->dim;
    w->w1 = ptr;                    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;                    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;                    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;      ptr += p->dim;
    w->freq_cos = ptr;              ptr += (size_t)p->seq_len * head_size / 2; /* freq_cis_real */
    w->freq_sin = ptr;              ptr += (size_t)p->seq_len * head_size / 2; /* freq_cis_imag */
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

static void build_transformer(Transformer *t, const char *path) {
    t->data = read_whole_file(path, &t->file_size);
    memcpy(&t->config, t->data, sizeof(Config));
    /* legacy konvansiyon: negatif vocab_size = paylasilmayan siniflandirici */
    int shared = t->config.vocab_size > 0;
    t->config.vocab_size = abs(t->config.vocab_size);
    Config *p = &t->config;
    int head_size = p->dim / p->n_heads;
    size_t expect = sizeof(Config) + sizeof(float) * (
        (size_t)p->vocab_size * p->dim * (shared ? 1 : 2) +
        (size_t)p->n_layers * (2 * p->dim + 2 * (size_t)p->dim * p->dim +
                               2 * (size_t)p->dim * (p->n_kv_heads * head_size) +
                               3 * (size_t)p->dim * p->hidden_dim) +
        p->dim + (size_t)p->seq_len * head_size);
    if ((size_t)t->file_size != expect) {
        fprintf(stderr, "dosya boyutu %ld, beklenen %zu (header/format uyusmuyor)\n", t->file_size, expect);
        exit(EXIT_FAILURE);
    }
    memory_map_weights(&t->weights, p, (float *)((char *)t->data + sizeof(Config)), shared);
    malloc_run_state(&t->state, p);
    fprintf(stderr, "v0 fp32: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d shared_cls=%d\n",
            p->dim, p->hidden_dim, p->n_layers, p->n_heads, p->n_kv_heads, p->vocab_size, p->seq_len, shared);
}

/* ------------------------------------------------------------------------- */
/* sinir agi bloklari (llama2.c ile ayni)                                    */

static void rmsnorm(float *o, float *x, float *weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

static void matmul(float *xout, float *x, float *w, int n, int d) {
    /* W (d,n) @ x (n,) -> xout (d,). Satirlar bagimsiz: OpenMP sonucu degistirmez. */
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) val += w[(size_t)i * n + j] * x[j];
        xout[i] = val;
    }
}

static float *forward(void *model, int token, int pos) {
    Transformer *transformer = model;
    Config *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; /* GQA: kac q head'i bir kv head'i paylasir */
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    memcpy(x, w->token_embedding_table + (size_t)token * dim, dim * sizeof(float));

    for (size_t l = 0; l < (size_t)p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        int loff = l * p->seq_len * kv_dim;
        s->k = s->key_cache + loff + pos * kv_dim;   /* k,v dogrudan cache'e yazilir */
        s->v = s->value_cache + loff + pos * kv_dim;

        matmul(s->q, s->xb, w->wq + l * dim * dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim, dim, kv_dim);

        /* RoPE: her head icinde ardisik (i, i+1) ciftini dondur. cos/sin
         * dosyadaki tablodan (gercek rope_theta ile hesaplanmis). */
        const float *fc = w->freq_cos + (size_t)pos * (head_size / 2);
        const float *fs = w->freq_sin + (size_t)pos * (head_size / 2);
        for (int i = 0; i < dim; i += 2) {
            int j = (i % head_size) / 2;
            float fcr = fc[j], fci = fs[j];
            int rotn = i < kv_dim ? 2 : 1; /* 2 = q ve k, 1 = yalnizca q */
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        for (int h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * head_size;
            float *att = s->att + h * p->seq_len;
            for (int t = 0; t <= pos; t++) {
                float *k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * k[i];
                att[t] = score / sqrtf(head_size);
            }
            softmax(att, pos + 1);
            float *xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
            }
        }

        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);
        matmul(s->hb, s->xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l * dim * hidden_dim, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {   /* SwiGLU */
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }
        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

int main(int argc, char **argv) {
    set_binary_stdout();
    Args a = parse_args(argc, argv);
    Transformer t;
    build_transformer(&t, a.model_path);
    Tokenizer tok;
    build_tokenizer(&tok, a.tok_path, t.config.vocab_size);
    generate(&t, forward, t.config.vocab_size, t.config.seq_len, &a, &tok);
    free_tokenizer(&tok);
    return 0;
}
