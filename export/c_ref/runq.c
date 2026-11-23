/*
 * int8 (Q8_0) referans cikarim (version2 .bin), PC'de derlenir.
 *
 * Karpathy llama2.c runq.c'den turetilmistir (MIT lisansi, bkz. LICENSE_llama2c):
 *   https://github.com/karpathy/llama2.c/blob/master/runq.c
 *
 * Orijinalden farklar:
 *  - Header uzantisi: 256 baytlik header'in dolgu alaninda, offset 64'te
 *    "smx1" magic + float32 rope_theta + float32 rms_norm_eps okunur.
 *    Magic yoksa llama2.c varsayilanlari (10000, 1e-5) kullanilir.
 *  - RoPE frekansi: 1 / rope_theta^(head_dim/head_size) (orijinalde 10000 sabit).
 *  - Embedding tablosu orijinalde acilista tamamen fp32'ye acilir
 *    (vocab*dim*4 bayt; 49152x576 icin ~113 MB). Burada yalnizca o anki
 *    token'in satiri anlik dequantize edilir: sonuc bit-bit ayni, bellek
 *    ihtiyaci ESP'ye uygun.
 *  - mmap yerine dosya bellege okunur; decode-only tokenizer, greedy.
 */
#include <math.h>
#include <stdint.h>
#include "common.h"

static int GS = 0; /* quantization grup boyutu */

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
} Config;

typedef struct {
    int8_t *q; /* quantize degerler */
    float *s;  /* grup olcekleri */
} QuantizedTensor;

typedef struct {
    QuantizedTensor *q_tokens; /* (vocab_size, dim) */
    float *rms_att_weight, *rms_ffn_weight, *rms_final_weight;
    QuantizedTensor *wq, *wk, *wv, *wo, *w1, *w2, *w3;
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2;
    QuantizedTensor xq, hq;
    float *q, *k, *v, *att, *logits;
    float *key_cache, *value_cache;
} RunState;

typedef struct {
    Config config;
    float rope_theta, norm_eps;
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
    s->xq = (QuantizedTensor){.q = calloc(p->dim, sizeof(int8_t)), .s = calloc(p->dim, sizeof(float))};
    s->hq = (QuantizedTensor){.q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim, sizeof(float))};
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

/* ------------------------------------------------------------------------- */
/* quantization (llama2.c ile ayni)                                           */

static void quantize(QuantizedTensor *qx, float *x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;
    for (int group = 0; group < num_groups; group++) {
        float wmax = 0.0f;
        for (int i = 0; i < GS; i++) {
            float val = fabsf(x[group * GS + i]);
            if (val > wmax) wmax = val;
        }
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale;
            qx->q[group * GS + i] = (int8_t)roundf(quant_value);
        }
    }
}

static QuantizedTensor *init_quantized_tensors(void **ptr, int n, size_t size_each) {
    void *p = *ptr;
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
    for (int i = 0; i < n; i++) {
        res[i].q = (int8_t *)p; p = (int8_t *)p + size_each;
        res[i].s = (float *)p;  p = (float *)p + size_each / GS;
    }
    *ptr = p;
    return res;
}

static void memory_map_weights(TransformerWeights *w, Config *p, void *ptr, uint8_t shared_classifier) {
    int head_size = p->dim / p->n_heads;
    float *fptr = (float *)ptr;
    w->rms_att_weight = fptr;   fptr += p->n_layers * p->dim;
    w->rms_ffn_weight = fptr;   fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr; fptr += p->dim;
    ptr = (void *)fptr;
    w->q_tokens = init_quantized_tensors(&ptr, 1, (size_t)p->vocab_size * p->dim);
    w->wq = init_quantized_tensors(&ptr, p->n_layers, (size_t)p->dim * (p->n_heads * head_size));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, (size_t)p->dim * (p->n_kv_heads * head_size));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, (size_t)p->dim * (p->n_kv_heads * head_size));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (size_t)(p->n_heads * head_size) * p->dim);
    w->w1 = init_quantized_tensors(&ptr, p->n_layers, (size_t)p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, (size_t)p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, (size_t)p->dim * p->hidden_dim);
    w->wcls = shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, (size_t)p->dim * p->vocab_size);
}

static void build_transformer(Transformer *t, const char *path) {
    t->data = read_whole_file(path, &t->file_size);
    unsigned char *h = t->data;
    uint32_t magic; int version;
    memcpy(&magic, h, 4); memcpy(&version, h + 4, 4);
    if (magic != 0x616b3432) { fprintf(stderr, "Bad magic number\n"); exit(EXIT_FAILURE); }
    if (version != 2) { fprintf(stderr, "Bad version %d, need version 2\n", version); exit(EXIT_FAILURE); }
    memcpy(&t->config, h + 8, sizeof(Config));
    uint8_t shared_classifier = h[8 + sizeof(Config)];
    memcpy(&GS, h + 8 + sizeof(Config) + 1, 4);
    /* bizim header uzantimiz (offset 64) */
    t->rope_theta = 10000.0f; t->norm_eps = 1e-5f;
    if (!memcmp(h + 64, "smx1", 4)) { memcpy(&t->rope_theta, h + 68, 4); memcpy(&t->norm_eps, h + 72, 4); }
    else fprintf(stderr, "uyari: header uzantisi yok, llama2.c varsayilanlari (theta=10000, eps=1e-5)\n");

    Config *p = &t->config;
    if (p->dim % GS || p->hidden_dim % GS) { fprintf(stderr, "dim/hidden_dim grup boyutuna bolunmuyor\n"); exit(EXIT_FAILURE); }
    memory_map_weights(&t->weights, p, h + 256, shared_classifier);
    /* dosya sonu kontrolu */
    QuantizedTensor *last = shared_classifier ? t->weights.w3 + p->n_layers - 1 : t->weights.wcls;
    size_t last_n = shared_classifier ? (size_t)p->dim * p->hidden_dim : (size_t)p->dim * p->vocab_size;
    unsigned char *end = (unsigned char *)(last->s + last_n / GS);
    if (end - h != t->file_size) {
        fprintf(stderr, "dosya boyutu %ld, beklenen %ld (format uyusmuyor)\n", t->file_size, (long)(end - h));
        exit(EXIT_FAILURE);
    }
    malloc_run_state(&t->state, p);
    fprintf(stderr, "v2 Q8_0: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d shared_cls=%d GS=%d rope_theta=%g eps=%g\n",
            p->dim, p->hidden_dim, p->n_layers, p->n_heads, p->n_kv_heads, p->vocab_size, p->seq_len,
            shared_classifier, GS, t->rope_theta, t->norm_eps);
}

/* ------------------------------------------------------------------------- */

static void rmsnorm(float *o, float *x, float *weight, int size, float eps) {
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
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

static void matmul(float *xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    /* W (d,n) @ x (n,) -> xout (d,); ikisi de Q8_0. Grup icinde int32 toplam,
     * sonra iki olcekle carpilip float'a eklenir. */
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        int32_t ival = 0;
        size_t in = (size_t)i * n;
        for (int j = 0; j <= n - GS; j += GS) {
            for (int k = 0; k < GS; k++) ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
            val += ((float)ival) * w->s[(in + j) / GS] * x->s[j / GS];
            ival = 0;
        }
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
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    float eps = transformer->norm_eps;

    /* embedding satirini anlik dequantize et */
    {
        size_t off = (size_t)token * dim;
        const int8_t *q = w->q_tokens->q + off;
        for (int i = 0; i < dim; i++) x[i] = q[i] * w->q_tokens->s[(off + i) / GS];
    }

    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim, eps);

        quantize(&s->xq, s->xb, dim);
        matmul(s->q, &s->xq, w->wq + l, dim, dim);
        matmul(s->k, &s->xq, w->wk + l, dim, kv_dim);
        matmul(s->v, &s->xq, w->wv + l, dim, kv_dim);

        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(transformer->rope_theta, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val), fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        int loff = l * p->seq_len * kv_dim;
        memcpy(s->key_cache + loff + pos * kv_dim, s->k, kv_dim * sizeof(float));
        memcpy(s->value_cache + loff + pos * kv_dim, s->v, kv_dim * sizeof(float));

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

        quantize(&s->xq, s->xb, dim);
        matmul(s->xb2, &s->xq, w->wo + l, dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim, eps);
        quantize(&s->xq, s->xb, dim);
        matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim);
        matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }
        quantize(&s->hq, s->hb, hidden_dim);
        matmul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm(x, x, w->rms_final_weight, dim, eps);
    quantize(&s->xq, x, dim);
    matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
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
