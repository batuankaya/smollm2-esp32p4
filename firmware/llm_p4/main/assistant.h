/*
 * assistant.h - interaktif "asistan" modunun platformdan bagimsiz parcalari
 * (ESP'de app_interactive.c, PC'de test/host_assistant.c kullanir):
 *   - sohbet prompt'u: egitimdeki sablonla ayni (eval/eval_commands.py prompt_text):
 *       <|im_start|>system\nConvert the command to JSON.<|im_end|>\n
 *       <|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n
 *     Ozel token'lar id olarak eklenir, aradaki metin bpe_encode ile kodlanir (HF de ozel
 *     token'larda boler, parcalari ayri kodlar).
 *   - modelin cikti metni (EOS'a kadar token baytlari, bastaki/sondaki bosluk kirpilmis)
 *   - sunucuya giden istek govdesi (cJSON):
 *       {"source":"esp32p4","text":...,"json":"<ham model ciktisi>",
 *        "stats":{"n_tokens":int,"ms":float,"tok_s":float,"cores":int}}
 */
#ifndef ASSISTANT_H
#define ASSISTANT_H

#include <stddef.h>
#include "bpe_encode.h"
#include "llm.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ASST_SYSTEM "Convert the command to JSON."
#define ASST_MAX_TEXT 512   // kullanici cumlesi en fazla bu kadar bayt (fazlasi kesilir)

// text'i yerinde temizler (kontrol karakterleri -> bosluk, bas/son bosluk kirpilir) ve prompt'u
// kurar. Prompt max_prompt token'i asarsa cumle sondan kelime kelime kisaltilir (*truncated=1).
// Donus: prompt token sayisi; <0 hata (bos cumle: -1, kodlama: -2).
int asst_build_prompt(const BpeEncoder *e, char *text, int *ids, int max_prompt, int *truncated);

// Sabit onek (KV onbellegi icin): iki farkli ornek komutun prompt'larinin ortak basi = sohbet sablonu
// (system ... <|im_start|>user + satir sonu). ids ve tmp en az max_prompt eleman olmali; onek ids'e yazilir.
// Donus: onek uzunlugu (hata: 0). generate_ids her komutta prompt-onek eslesmesini yine dogrular.
int asst_prefix_ids(const BpeEncoder *e, int max_prompt, int *ids, int *tmp);

// gen[0..n_gen) (eos dahil olabilir) -> out (NUL ile biter, kirpilmis). Donus: uzunluk.
int asst_output_text(const Tokenizer *tok, const int *gen, int n_gen, int eos_id, char *out, size_t cap);

typedef struct {
    int n_tokens;   // uretilen token (EOS dahil, generate_ids n_gen)
    double ms;      // prefill + uretim duvar saati
    double tok_s;   // generate_ids tok_per_s
    int cores;
} AsstStats;

// istek govdesi (cJSON_PrintUnformatted); cJSON_free() ile birakin. Hata: NULL.
char *asst_request_body(const char *text, const char *json, const AsstStats *st);

// Sunucu yaniti {"reply": ...}: reply string ise o, degilse JSON metni out'a. Donus: 0 bulundu.
int asst_parse_reply(const char *resp, char *out, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
