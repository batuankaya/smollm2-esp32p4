"""HF byte-level BPE tokenizer'inin merge tablosunu cihazdaki encoder icin ikili dosyaya yazar.

Neden: export_tokenizer.py yalnizca decode icin (token -> bayt). Interaktif modda cihaz
kullanicinin cumlesini kendisi token'a cevirmeli. GPT-2 tarzi BPE'de birlestirme kurali
"cift (a, b) -> rank"tir; token string'inden geriye rank cikarmak (llama2.c score'u) her
zaman ayni sonucu vermez (bir token iki farkli ciftten olusabilir). Bu yuzden merge listesi
oldugu gibi, id cifti olarak yazilir.

Dosya formati "BPE1" (little-endian):
    char[4]  "BPE1"
    int32    vocab_size, n_merges, im_start_id, im_end_id
    int16    byte_id[256]       ham bayt -> tek-bayt token id'si (-1: vocab'ta yok, HF atlar)
    n_merges kez, (a<<16 | b) anahtarina gore SIRALI:
        uint32 key, uint16 rank, uint16 result_id
Cihaz anahtari ikili aramayla bulur (bsearch), rank'i en kucuk cifti birlestirir.

Kullanim:
  python export/export_bpe_merges.py --hf checkpoints/qat/QA_v8k_L24/best --out firmware/llm_p4/models/bpe_v8k.bin
"""
import argparse
import json
import os
import struct


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def write_merges(hf_dir, out):
    with open(os.path.join(hf_dir, "tokenizer.json"), encoding="utf-8") as f:
        j = json.load(f)
    m = j["model"]
    assert m["type"] == "BPE", m["type"]
    assert not m.get("byte_fallback") and not m.get("ignore_merges"), "desteklenmeyen BPE secenegi"
    pre = j.get("pre_tokenizer") or {}
    assert pre.get("type") == "ByteLevel" and pre.get("use_regex", True) and not pre.get("add_prefix_space"), \
        f"cihaz encoder'i yalnizca ByteLevel(regex, add_prefix_space=False) destekler: {pre}"
    assert j.get("normalizer") is None, "normalizer desteklenmiyor"
    vocab = m["vocab"]
    added = {a["content"]: a["id"] for a in j["added_tokens"]}
    V = max(max(vocab.values()), max(added.values())) + 1
    b2u = bytes_to_unicode()
    byte_id = [vocab.get(b2u[b], -1) for b in range(256)]
    entries = []
    for rank, mm in enumerate(m["merges"]):
        a, b = mm.split(" ", 1) if isinstance(mm, str) else mm
        ia, ib, ir = vocab[a], vocab[b], vocab[a + b]
        assert max(ia, ib, ir) < 65536 and rank < 65536
        entries.append(((ia << 16) | ib, rank, ir))
    keys = [e[0] for e in entries]
    assert len(set(keys)) == len(keys), "ayni cift iki kez"
    entries.sort()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"BPE1")
        f.write(struct.pack("<4i", V, len(entries), added["<|im_start|>"], added["<|im_end|>"]))
        f.write(struct.pack("<256h", *byte_id))
        for k, r, i in entries:
            f.write(struct.pack("<IHH", k, r, i))
    return dict(vocab_size=V, n_merges=len(entries), missing_bytes=sum(x < 0 for x in byte_id),
                bytes=os.path.getsize(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="tokenizer.json iceren klasor")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    info = write_merges(a.hf, a.out)
    print(f"yazildi: {a.out} {info}")


if __name__ == "__main__":
    main()
