/*
 * bpe_encode.h - SmolLM2 (GPT-2 tarzi byte-level BPE) encoder'i, cihazda metin -> token id.
 *
 * HF tokenizers ile ayni iki adim:
 *  1) On bolme (ByteLevel pre-tokenizer, GPT-2 regex'i):
 *       's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
 *     Regex motoru yok: alternatifler her konumda sirayla elle denenir. ASCII disi karakterlerin
 *     Unicode sinifi (harf/rakam/bosluk/diger) kucuk bir aralik tablosuyla yaklasik bulunur
 *     (komutlar Ingilizce; Turkce harfler, yaygin noktalama ve emoji dogru siniftadir).
 *  2) Her parcada BPE: baytlar tek-bayt token'lara, sonra komsu ciftlerden merge rank'i en
 *     kucuk olan birlestirilir (esitlikte en soldaki), birlestirilecek cift kalmayana kadar.
 *     Merge tablosu export/export_bpe_merges.py'nin "BPE1" dosyasi (id ciftleri, sirali).
 * Vocab'ta olmayan bayt (kucultulmus vocab) HF'deki gibi atlanir.
 * Dogrulama: test/check_interactive_pc.py (HF tokenizer ile birebir karsilastirma).
 */
#ifndef BPE_ENCODE_H
#define BPE_ENCODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const uint8_t *entries; // n_merges * 8 bayt: uint32 key (a<<16|b), uint16 rank, uint16 result
    int n_merges, vocab_size, im_start, im_end;
    int16_t byte_id[256];
} BpeEncoder;

// data tamponu encoder kullanildigi surece yasamali. 0 = basarili.
int bpe_load(BpeEncoder *e, const void *data, size_t size);

// text[0..len) -> out (en fazla cap id). Donus: id sayisi; cap asilirsa -1.
int bpe_encode(const BpeEncoder *e, const char *text, size_t len, int *out, int cap);

#ifdef __cplusplus
}
#endif
#endif
