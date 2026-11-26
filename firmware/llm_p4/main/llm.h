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
 * Ek format: ternary v3 (export/c_ref/runt.c'nin portu). Format dosya basligindan
 * secilir ("ak42" magic + version 3; magic yoksa legacy v0 fp32). Ternary yolunun
 * forward()'u runt.c ile bit-bit ayni sonucu verir (test/check_ternary_pc.py).
 *
 * Bu dosya hem ESP-IDF altinda hem de PC'de (test/host_main.c, test/host_ternary.c) derlenir.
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

// ---------------------------------------------------------------------------
// Ternary (v3, BitNet b1.58) model: export/export_llama2c.py --version 3, PC referansi
// export/c_ref/runt.c. Agirlik W = T * w_s (T in {-1,0,+1}, w_s satir basi fp32);
// 2 bit/trit (kod = t+1), sutun j -> bayt p[i][j>>2], bitler 2*(j&3).

// v4 (export_llama2c.py TERNARY_V4_FORMAT): gs > 0 ise s (d, ng) grup olcekleri (G'lik giris
// gruplari, ng = ceil(n/G)); q != NULL ise int8 katman matrisi (p = NULL, s satir basi).
typedef struct {
    const float *s;   // (d,)      satir basi olcek w_s  | v4 grup: (d, ng)
    const uint8_t *p; // (d, n/4)  paketli trit'ler: 4 trit/bayt (int8 katmanda NULL)
    const int8_t *q;  // v4 int8 katman: (d, n) int8; ternary'de NULL
    int gs;           // v4 grup boyu G (0: satir basi olcek, v3 ile ayni)
    const uint16_t *sh; // v4 fp16 grup olcekleri (d, ng); NULL ise fp32 (s)
} TernaryTensor;

typedef struct {
    const int8_t *q;  // (rows, dim) int8
    const float *s;   // (rows,)     satir basi olcek
} RowInt8;

typedef struct {
    const float *rms_att_weight, *rms_ffn_weight, *rms_final_weight;
    RowInt8 emb, cls;                                // cls paylasimliysa emb ile ayni
    TernaryTensor *wq, *wk, *wv, *wo, *w1, *w2, *w3; // her biri n_layers eleman
} TernaryWeights;

#define LLM_FMT_FP32    0   // llama2.c legacy (version 0) fp32
#define LLM_FMT_TERNARY 3   // "ak42" magic, version 3 ya da 4 (v4: grup olcegi / int8 katmanlar)
#define LLM_V4_MAX_LAYERS 128

typedef struct {
    float *x, *xb, *xb2;  // (dim,)
    float *hb, *hb2;      // (hidden_dim,)
    float *q;             // (dim,)
    float *k, *v;         // KV cache icine isaretci
    float *att;           // (n_heads, seq_len)
    float *logits;        // (vocab_size,)
    float *key_cache;     // (layer, seq_len, kv_dim)
    float *value_cache;   // (layer, seq_len, kv_dim)
    // yalnizca ternary:
    float *kbuf, *vbuf;   // (kv_dim,) runt.c gibi once ayri tampona, sonra KV cache'e kopya
    int8_t *xq;           // (max(dim, hidden_dim),) int8 aktivasyon
    float *inv_freq;      // (head_size/2,) RoPE frekanslari
    float *rope_cs;       // (head_size,) bu pozisyonun cos/sin'i
    int16_t *tmac;        // (max(dim,hidden_dim)/4 * 256,) 4'lu grup toplam tablosu (TMAC cekirdegi)
    void *pie_raw;        // PIE cekirdegi: hizalanmamis tampon (serbest birakmak icin)
    int8_t *pie_x;        // (max(dim,hidden_dim),) girdinin 4 duzlemi, 16 bayt hizali: px[64m+16k+t] = xq[64m+4t+k] (m: 64'luk blok, k: duzlem, t: 0..15)
    int32_t *pie_sum;     // girdi grup toplamlari (grup basina; gs=0: tek toplam)
} RunState;

typedef struct {
    Config config;
    int format;           // LLM_FMT_FP32 | LLM_FMT_TERNARY (dosya basligindan)
    int file_seq_len;     // dosyadaki seq_len (config.seq_len kisitlanmis olabilir)
    TransformerWeights weights;   // fp32
    TernaryWeights tw;            // ternary
    TernaryTensor *tt_all;        // 7*n_layers TernaryTensor (tek blok)
    float rope_theta, norm_eps, act_eps;
    int act_quant;        // ternary: 1 = int8 token basi aktivasyon, 0 = fp32 aktivasyon
    int shared_cls;
    size_t layers_off, layer_bytes; // ternary: katman blogunun dosya ofseti / (ternary) katman basi bayt
    int version;          // ternary dosya surumu: 3 ya da 4
    int group_size;       // v4: grup olcegi boyu G (0: satir basi)
    int n_int8;           // v4: int8 katman sayisi
    uint8_t layer_fmt[LLM_V4_MAX_LAYERS]; // v4: katman l bicimi (0 ternary, 1 int8); v3'te kullanilmaz
    int scale_fp16;       // v4: grup olcekleri fp16 (baslik bayti 41)
    RunState state;
    void *owned_data;     // biz ayirdiysak (PSRAM kopyasi) burada; yoksa NULL
    size_t data_size;     // modelin dosya boyutu (tampon daha buyuk olabilir: flash bolumu)
    size_t copied_bytes;  // dosyanin ilk copied_bytes bayti owned_data'da (PSRAM), gerisi kaynakta
    int *prefix_ids;      // sabit onek KV onbellegi: KV'si pos 0..prefix_len-1'de hazir token'lar (NULL: yok)
    int prefix_len;
} Transformer;

// Yukleme secenekleri (build_transformer_ex)
typedef struct {
    size_t copy_limit;    // PSRAM'e en fazla bu kadar bayt kopyala (0: hic, SIZE_MAX: hepsi)
    size_t copy_reserve;  // >0: kopya sonrasi buyuk-bellekte (PSRAM) en az bu kadar bos kalsin
    int seq_len_cap;      // >0: seq_len = min(dosya, cap) -> KV cache kuculur
    // Istege bagli okuyucu (yalnizca ternary): verilirse model 'data' isaretcisinden degil
    // read(read_ctx, ofset, hedef, n) ile okunur ve TAMAMI PSRAM'e kopyalanmak zorundadir
    // (kismi kopya kalan katmanlari kaynaktan isaretciyle okur; okuyucu modunda bu yok -> hata).
    // ESP: esp_partition_read (32 MB flash'ta 16 MB ustu mmap ile eslenemez). data NULL olabilir.
    int (*read)(void *read_ctx, size_t off, void *dst, size_t n); // 0 = basarili
    void *read_ctx;
} LoadOpts;

// ---------------------------------------------------------------------------
// BPE tokenizer (llama2.c tokenizer.bin formati)

typedef struct {
    const char *str;
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    int *lens;                 // token bayt uzunluklari (byte-level BPE: '\0' icerebilir)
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
size_t  llm_large_free_block(void);     // en buyuk bos PSRAM blogu (PC: SIZE_MAX)
void    llm_free(void *p);
int64_t llm_time_us(void);

// Yukleme. Donus: 0 = basarili, <0 = hata.
// copy: 1 ise veri PSRAM'e kopyalanir, 0 ise tampon dogrudan kullanilir (orn. flash mmap).
int  build_transformer_from_buffer(Transformer *t, const void *data, size_t size, int copy);
int  build_transformer_from_file(Transformer *t, const char *path);
// Genel yukleyici: format basliktan secilir (v0 fp32 / v3 ternary). size: tampon boyutu
// (flash bolumu dosyadan buyuk olabilir). Ternary'de kopya katman sinirlarinda kismi
// olabilir: dosyanin ilk N bayti PSRAM'e, kalan katmanlar kaynaktan (flash mmap) okunur.
int  build_transformer_ex(Transformer *t, const void *data, size_t size, const LoadOpts *o);
const char *llm_format_name(const Transformer *t);
const char *llm_ternary_kernel_name(void);
// Ternary matvec cekirdegi: 0 = LUT4, 1 = TMAC (tablo ayrildiysa), 2 = PIE (ESP32-P4 SIMD; PC'de
// skaler referans). Hepsi bit-bit ayni sonucu verir. PIE ilk kullanimda kendi kendini sinar;
// kalirsa LUT4'e duser (llm_pie_status: 0 sinanmadi, 1 gecti, -1 kaldi).
int  llm_get_kernel(void);
int  llm_set_kernel(int k);            // gecerli cekirdegi dondurur (istenen yoksa degismez)
int  llm_kernel_available(int k);
int  llm_pie_status(void);
extern int llm_pie_force_fail;         // yalnizca test

// 2 cekirdek (ternary yolu): matris-vektor cikti satirlari, siniflandirici satirlari, TMAC
// tablo gruplari ve attention head'leri cekirdek 0 / cekirdek 1 (kalici isci gorevi) arasinda
// bolunur. Sonuc cekirdek sayisindan bagimsiz, bit-bit aynidir. Derleme ust siniri:
// ESP'de CONFIG_LLM_CORES, PC'de -DLLM_CORES=2. llm_set_cores ile calisirken 1'e inilebilir.
typedef struct {
    int64_t par_us;       // bolunebilir bolgelerde (matvec, TMAC, attention, siniflandirici) gecen sure, cekirdek 0
    int64_t wait_us;      // cekirdek 0'in kendi yarisini bitirip cekirdek 1'i bekledigi sure
    int64_t core1_us;     // cekirdek 1 iscisinin toplam calisma suresi
    uint32_t n_dispatch;  // cekirdek 1'e gonderilen is sayisi
} LlmParStats;
int  llm_cores_max(void);
int  llm_get_cores(void);
int  llm_set_cores(int n);           // 1..llm_cores_max(); donus: gecerli deger
void llm_par_stats(LlmParStats *out); // birikimli sayaclar (fark alarak kullanin)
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
// byte-level BPE (SmolLM2) icin: token'in ham baytlari (llama2.c sentencepiece kurallari YOK)
const char *decode_bytes(const Tokenizer *t, int token, int *len);

// Orijinal run.c generate() dongusu. out_tokens: [prompt_tokens[0], next1, next2, ...]
// (max_out en az steps+1 olmali). cb NULL olabilir.
int generate(Transformer *t, Tokenizer *tok, Sampler *s, const char *prompt, int steps,
             int *out_tokens, int max_out, llm_token_cb cb, void *user, GenStats *stats);

// ---------------------------------------------------------------------------
// Token id'leriyle uretim (export/c_ref/common.h generate() ile ayni dongu): prompt
// PC'de HF tokenizer ile id'lere cevrilir. Prefill, sonra her adimda (gramer varsa
// maske) + argmax. steps: uretilecek en fazla token; n_prompt+steps-1 > seq_len ise kisalir.

typedef struct {
    int n_prompt, n_gen, steps;   // steps: (kisaltilmis) adim siniri
    int grammar_fail;             // gramer: izinli token kalmadi
    int64_t t_prefill_us, t_gen_us, t_forward_us;
    double tok_per_s;             // (n_gen-1) / uretim suresi (common.h tanimi)
    double mask_us;               // gramer maskesi toplam suresi
    int n_masked;
    int cores;                    // kullanilan cekirdek sayisi (llm_get_cores)
    int64_t t_par_us, t_wait_us, t_core1_us; // LlmParStats farki (bu cagri icin)
    uint32_t n_dispatch;
    int prefix_len;               // onek onbellegindeki token sayisi (0: onbellek yok)
    int n_skipped;                // bu uretimde onbellekten gelen (forward'i atlanan) prompt token'i
} GenIdsStats;

// Sabit onek KV onbellegi: her komut prompt'u ayni sohbet sablonu oneki ile baslar. KV girdisi
// yalnizca (pos, o pozisyona kadarki token'lar)'a bagli oldugundan onek bir kez islenir; sonraki
// generate_ids cagrilari prompt'un onbellekle eslesen basini atlayip pos'u o noktadan baslatir.
// forward() yalnizca kendi pos'unun KV'sini yazdigi icin onek girdilerine dokunulmaz (kopya yok).
// Eslesme calisma aninda dogrulanir: prompt onekle baslamiyorsa ya da onekten kisaysa yalnizca
// eslesen kisim kullanilir (en kotu durumda 0 -> onbelleksiz ile ayni).
// Prompt onekten ayrilirsa (skip < prefix_len) ustune yazilan girdiler gecersiz olur: prefix_len skip'e
// duser (onek kalici olarak kisalir; tamamini geri kazanmak icin llm_prefix_cache_build tekrar cagrilmali). Sonuc bit-bit aynidir.
int  llm_prefix_cache_build(Transformer *t, const int *ids, int n); // 0: basarili; n <= seq_len-1
void llm_prefix_cache_clear(Transformer *t);
int  llm_common_prefix(const int *a, int na, const int *b, int nb);  // ortak bas uzunlugu

// grammar: NULL ya da (const CGrammar *) (constrained.h). g_allowed/g_hash NULL olabilir.
int generate_ids(Transformer *t, const Tokenizer *tok, const void *grammar, const int *prompt, int n_prompt,
                 int steps, int stop_eos, int eos_id, int *gen, int *g_allowed, uint32_t *g_hash,
                 llm_token_cb cb, void *user, GenIdsStats *st);

#ifdef __cplusplus
}
#endif
#endif // LLM_H
