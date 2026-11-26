"""HF tokenizer'ini llama2.c tokenizer.bin formatina yazar (yalnizca DECODE icin).

Dosya formati (llama2.c ile ayni, boylece build_tokenizer() aynen okuyabilir):
    int32  max_token_length
    vocab_size kez:  float32 score, int32 len, len bayt
vocab_size dosyaya yazilmaz (llama2.c konvansiyonu); C tarafi model
header'indaki vocab_size'i kullanir.

Tasarim: encode PC'de (Python, HF tokenizer), C tarafinda yalnizca decode
------------------------------------------------------------------------
* SmolLM2 GPT-2 tarzi byte-level BPE kullanir: once bir regex ile metin
  parcalara bolunur (harf/rakam/bosluk siniflari, Unicode kategorileri),
  sonra her parca icinde merge sirasina (rank) gore birlestirme yapilir.
  llama2.c'nin encode'u ise SentencePiece mantigiyla tum dizide "en yuksek
  skorlu cifti birlestir" yapar ve regex on-bolmesi yoktur. Bunu birebir HF
  ile ayni yapmak icin C'de Unicode kategori tablolari + regex motoru gerekir:
  hem ESP icin agir hem de hataya acik. Hata olursa model "egitimde hic
  gormedigi" token dizileri alir ve sessizce kotu calisir.
* Decode ise trivial: her token id -> sabit bir bayt dizisi. Byte-level BPE'de
  token string'leri bytes_to_unicode() ile kodlanmis karakterlerdir
  (or. bosluk -> 'G' benzeri 'Ġ'); burada bu eslemeyi Python'da tersine cevirip
  ham UTF-8 baytlarini yaziyoruz. C sadece baytlari art arda basar. Bir token
  yarim UTF-8 karakter olabilir; baytlar birlestirilince metin dogru cikar.
* Ozel token'lar (<|im_start|>, <|im_end|>, <|endoftext|> ...) "added token"
  oldugu icin byte-level kodlu degildir; icerikleri dogrudan UTF-8 yazilir.
* Score alani decode'da kullanilmaz. Yine de anlamli olsun diye
  score = -(merge rank) (merge ile olusan token'lar), digerleri 0 yazilir.
* Komut cihazda klavyeden/sunucudan metin olarak gelirse ileride basit bir
  encoder gerekecek; ancak o zaman bile dogrulama bu hatta yapilir
  (PC encode -> C decode ile ayni metin).

Kullanim:
  python export/export_tokenizer.py --out checkpoints/export/tokenizer.bin
"""
import argparse
import json
import os
import struct

from transformers import AutoConfig, AutoTokenizer


def bytes_to_unicode():
    """GPT-2'nin bayt -> unicode karakter eslemesi (openai/gpt-2 encoder.py)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def token_bytes_table(tok, vocab_size):
    byte_dec = {c: b for b, c in bytes_to_unicode().items()}
    added = {i: t.content for i, t in tok.added_tokens_decoder.items()}
    out = []
    for i in range(vocab_size):
        if i in added:
            out.append(added[i].encode("utf-8"))
            continue
        s = tok.convert_ids_to_tokens(i)
        if s is None:
            out.append(b"")
            continue
        try:
            out.append(bytes(byte_dec[c] for c in s))
        except KeyError as e:
            raise SystemExit(f"token {i} ({s!r}) byte-level eslemede yok: {e}")
    return out


def merge_scores(tok, vocab_size):
    scores = [0.0] * vocab_size
    try:
        model = json.loads(tok.backend_tokenizer.to_str())["model"]
    except Exception:
        return scores
    vocab = model.get("vocab", {})
    for rank, m in enumerate(model.get("merges", [])):
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        i = vocab.get(a + b)
        if i is not None and i < vocab_size:
            scores[i] = -float(rank + 1)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf)
    vocab_size = AutoConfig.from_pretrained(args.hf).vocab_size  # model ile ayni olmali
    print(f"len(tokenizer)={len(tok)}, model vocab_size={vocab_size}")

    table = token_bytes_table(tok, vocab_size)
    scores = merge_scores(tok, vocab_size)
    max_len = max(len(b) for b in table)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<i", max_len))
        for b, s in zip(table, scores):
            f.write(struct.pack("<fi", s, len(b)))
            f.write(b)

    # --- dogrulama ---
    # 1) tam UTF-8 olan her token icin HF decode ile ayni metin
    n_full, n_bad = 0, 0
    for i, b in enumerate(table):
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        n_full += 1
        if s != tok.decode([i], clean_up_tokenization_spaces=False):
            n_bad += 1
    # 2) ornek cumleler: encode -> bayt birlestir -> HF decode ile ayni
    samples = [
        "Set an alarm for 7 am",
        "Işığı kapat, yarın sabah 07:30'da uyandır. Çok teşekkürler!",
        '{"intent": "set_timer", "minutes": 15}',
        "emoji 🙂 ve 中文 karakterler\n\tsekme",
    ]
    if tok.chat_template:  # base (sohbet sablonsuz) modellerde atla
        msgs = [{"role": "user", "content": samples[0]}]
        samples.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    n_sample_ok = 0
    for s in samples:
        ids = tok.encode(s, add_special_tokens=False)
        ok = b"".join(table[i] for i in ids).decode("utf-8") == s
        n_sample_ok += ok
    specials = {t: table[tok.convert_tokens_to_ids(t)] for t in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]}
    print(f"yazildi: {args.out} ({os.path.getsize(args.out)} bayt), max_token_length={max_len}")
    print(f"tek token kontrolu: {n_full} tam-UTF8 token, HF decode'dan farkli olan: {n_bad}")
    print(f"ornek cumle round-trip: {n_sample_ok}/{len(samples)} dogru")
    print("ozel tokenlar:", specials)
    if n_bad or n_sample_ok != len(samples):
        raise SystemExit("DOGRULAMA BASARISIZ")


if __name__ == "__main__":
    main()
