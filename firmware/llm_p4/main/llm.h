/*
 * llm.h - llama2.c (run.c) cikarim motorunun tasinabilir portu.
 *
 * Kaynak: https://github.com/karpathy/llama2.c  (run.c, commit 350e04f)
 * Copyright (c) 2023 Andrej Karpathy - MIT License (bkz. third_party/llama2c/LICENSE)
 *
 * Orijinal run.c'den farklar:
 *   - mmap yok: model bir bellek tamponundan (flash'a gomulu ya da SD karttan okunmus)
 *     yuklenir. Buyuk tamponlar (agirliklar, KV cache) PSRAM'e yerlestirilir.
 *   - exit() yerine hata kodu donulur (mikrodenetleyicide surec yok).
 *   - generate() metni dogrudan yazmaz; token dizisini ve zaman olcumlerini doner.
 * Matematik (forward, rmsnorm, softmax, RoPE, sampler, BPE encode) birebir aynidir;
 * boylece PC'deki orijinal run.c ile greedy modda ayni token'lar cikmalidir.
 *
 * Bu dosya hem ESP-IDF altinda hem de PC'de (test/host_main.c) derlenir.
 */
#ifndef LLM_H
#define LLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Model (llama2.c checkpoint formati, versiyon 0 / "legacy" fp32)

typedef struct {
    int dim;        // transformer boyutu
    int hidden_dim; // FFN ara boyutu
    int n_layers;   // katman sayisi
    int n_heads;    // query head sayisi
    int n_kv_heads; // key/value head sayisi (GQA/MQA icin < n_heads olabilir)
    int vocab_size; // sozluk boyutu (dosyada negatifse: paylasilmayan classifier)
    int seq_len;    // maksimum dizi uzunlugu
} Config;

typedef struct {
    const float *token_embedding_table; // (vocab_size, dim)
    const float *rms_att_weight;        // (layer, dim)
    const float *rms_ffn_weight;        // (layer, dim)
    const float *wq;                    // (layer, dim, n_heads * head_size)
    const float *wk;                    // (layer, dim, n_kv_heads * head_size)
    const float *wv;                    // (layer, dim, n_kv_heads * head_size)
    const float *wo;                    // (layer, n_heads * head_size, dim)
    const float *w1;                    // (layer, hidden_dim, dim)
    const float *w2;                    // (layer, dim, hidden_dim)
    const float *w3;                    // (layer, hidden_dim, dim)
    const float *rms_final_weight;      // (dim,)
    const float *wcls;                  // (vocab_size, dim) - paylasimliysa embedding ile ayni
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2;  // (dim,)
    float *hb, *hb2;      // (hidden_dim,)
    float *q;             // (dim,)
    float *k, *v;         // KV cache icine isaretci
    float *att;           // (n_heads, seq_len)
    float *logits;        // (vocab_size,)
    float *key_cache;     // (layer, seq_len, kv_dim)
    float *value_cache;   // (layer, seq_len, kv_dim)
} RunState;

typedef struct {
    Config config;
    TransformerWeights weights;
    RunState state;
    void *owned_data;     // biz ayirdiysak (PSRAM kopyasi) burada; yoksa NULL
    size_t data_size;
} Transformer;

// ---------------------------------------------------------------------------
// BPE tokenizer (llama2.c tokenizer.bin formati)

typedef struct {
    const char *str;
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    float *vocab_scores;
    TokenIndex *sorted_vocab;
    char *arena;               // tum token string'leri tek blokta
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512];
} Tokenizer;

// ---------------------------------------------------------------------------
// Sampler

typedef struct {
    float prob;
    int index;
} ProbIndex;

typedef struct {
    int vocab_size;
    ProbIndex *probindex;
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

// ---------------------------------------------------------------------------
// Uretim istatistikleri

typedef struct {
    int n_prompt_tokens;    // BOS dahil prompt token sayisi
    int n_tokens;           // out_tokens'a yazilan toplam token (BOS dahil)
    int pos;                // calistirilan forward() sayisi
    int64_t t_start_us;     // ilk forward'tan SONRA (orijinal run.c gibi)
    int64_t t_end_us;
    int64_t t_forward_us;   // sadece forward() icinde gecen toplam sure
    double tok_per_s;       // (pos-1) / (t_end - t_start), orijinal run.c tanimi
} GenStats;

// Her yeni token icin cagrilabilen (opsiyonel) geri cagirma. piece: decode edilmis metin.
typedef void (*llm_token_cb)(int token, const char *piece, void *user);

// Platform kancalari (llm.c icinde ESP_PLATFORM'a gore tanimli)
void   *llm_alloc_large(size_t size);   // PSRAM tercih edilir (agirliklar, KV cache)
void   *llm_alloc_fast(size_t size);    // dahili RAM tercih edilir (aktivasyonlar)
void    llm_free(void *p);
int64_t llm_time_us(void);

// Yukleme. Donus: 0 = basarili, <0 = hata.
// copy: 1 ise veri PSRAM'e kopyalanir, 0 ise tampon dogrudan kullanilir (orn. flash mmap).
int  build_transformer_from_buffer(Transformer *t, const void *data, size_t size, int copy);
int  build_transformer_from_file(Transformer *t, const char *path);
void free_transformer(Transformer *t);

int  build_tokenizer_from_buffer(Tokenizer *t, const void *data, size_t size, int vocab_size);
int  build_tokenizer_from_file(Tokenizer *t, const char *path, int vocab_size);
void free_tokenizer(Tokenizer *t);

int  build_sampler(Sampler *s, int vocab_size, float temperature, float topp, unsigned long long seed);
void free_sampler(Sampler *s);

float      *forward(Transformer *t, int token, int pos);
const char *decode(Tokenizer *t, int prev_token, int token);
int         encode(Tokenizer *t, const char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens);
int         sample(Sampler *s, float *logits);
int         is_safe_piece(const char *piece); // orijinal safe_printf'in filtresi

// Orijinal run.c generate() dongusu. out_tokens: [prompt_tokens[0], next1, next2, ...]
// (max_out en az steps+1 olmali). cb NULL olabilir.
int generate(Transformer *t, Tokenizer *tok, Sampler *s, const char *prompt, int steps,
             int *out_tokens, int max_out, llm_token_cb cb, void *user, GenStats *stats);

#ifdef __cplusplus
}
#endif
#endif // LLM_H
