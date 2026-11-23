"""SmolLM2-135M-Instruct (öğrenci) için bellek bütçesi tablosu.

Çıktı: results/memory_budget.csv

Tüm boyutlar gerçek modelin ağırlık tensörlerinden okunur (shape'ler elle yazılmaz).
Gövde katmanlarının hepsi aynı şekle sahip olduğu doğrulanır; budanmış modelde
katman sayısı L' = L - silinen olur. Vocab küçültme yalnızca embedding satır sayısını
değiştirir (V -> V').

Tanımlar (MiB = 2^20 bayt; total_MB MiB cinsindendir):
  V  : vocab boyutu (49152, 32768, 16384, 8192)
  d  : hidden_size,  L' : kalan katman sayısı
  Gövde matrisleri (katman başına): q,k,v,o (attn) ve gate,up,down (mlp).
  Her matris W şekli [out, in], numel = out*in.
  Norm ağırlıkları: katman başına 2 adet [d] + son norm [d]; HER FORMATTA fp32 (4 bayt).
  lm_head embedding'e bağlı (tie_word_embeddings=True ve aynı bellek) -> ayrıca sayılmaz.
  Embedding: [V, d].

Formatlar:
  fp16    : bayt = 2 * numel                       (embedding ve gövde)
  int8    : bayt = 1 * numel + 2 * out             (satır başına fp16 ölçek; embedding'de satır = token)
  int4    : bayt = numel / 2 + 2 * (numel / 32)    (32'lik grup başına fp16 ölçek; gruplar satır içinde)
  ternary : gövde  bayt = ceil(numel / 4) + 4      (2 bit/ağırlık, 4 ağırlık/bayt + tensör başına fp32 ölçek)
            embedding bayt = 1 * V*d + 2 * V       (int8, satır başına fp16 ölçek)
  ternary teorik (total_MB_ternary_theoretical): gövde log2(3) ≈ 1.585 bit/ağırlık,
            yani bayt = numel * log2(3) / 8 + 4; embedding ve norm aynı.

  other_bytes = norm ağırlıkları (fp32) = 4 * d * (2*L' + 1)
  total = embedding_bytes + body_bytes + other_bytes

KV cache (fp16, bağlam T=2048):
  kv_bytes = 2 (K ve V) * L' * T * n_kv_heads * head_dim * 2 bayt

fits_psram_32MB: yalnızca ağırlıklar, total <= 32 MiB.
fits_psram_32MB_with_kv2048: total + kv_cache (T=2048) <= 32 MiB.
  İkisinde de aktivasyon tamponları, logits (V float) ve firmware'in kendi PSRAM
  kullanımı DAHİL DEĞİLDİR; sınırda kalan satırlar pratikte sığmayabilir.

Kullanım:
    python eval/memory_budget.py
"""
import argparse
import csv
import math
import os

import torch
from transformers import AutoConfig, AutoModelForCausalLM

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
VOCABS = [49152, 32768, 16384, 8192]
DROPPED = [0, 6, 10, 15]
FORMATS = ["fp16", "int8", "int4", "ternary"]
CTX = 2048
PSRAM_BYTES = 32 * 2**20
MiB = 2**20
INT4_GROUP = 32

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_shapes():
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    tied = bool(cfg.tie_word_embeddings) and emb.data_ptr() == head.data_ptr()
    assert tied, "lm_head embedding'e bağlı değil; lm_head ayrıca sayılmalı!"
    assert emb.shape[0] == cfg.vocab_size and emb.shape[1] == cfg.hidden_size

    layers = model.model.layers
    assert len(layers) == cfg.num_hidden_layers

    def layer_shapes(layer):
        lin, norms = [], []
        for n, p in layer.named_parameters():
            (lin if p.dim() == 2 else norms).append((n, tuple(p.shape)))
        return lin, norms

    lin0, norm0 = layer_shapes(layers[0])
    for l in layers[1:]:
        assert layer_shapes(l) == (lin0, norm0), "katmanlar aynı şekle sahip değil"
    final_norm = tuple(model.model.norm.weight.shape)

    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    for n, (out, inp) in lin0:
        assert inp % INT4_GROUP == 0, f"{n}: in={inp} 32'ye bölünmüyor"
    return cfg, hd, lin0, norm0, final_norm, tied


def mat_bytes(fmt, out, inp, theoretical=False):
    n = out * inp
    if fmt == "fp16":
        return 2 * n
    if fmt == "int8":
        return n + 2 * out
    if fmt == "int4":
        return n // 2 + 2 * (n // INT4_GROUP)
    if fmt == "ternary":
        if theoretical:
            return n * math.log2(3) / 8 + 4
        return math.ceil(n / 4) + 4
    raise ValueError(fmt)


def emb_bytes(fmt, V, d):
    # ternary'de embedding int8 (satır başı fp16 ölçek) tutulur
    return mat_bytes("int8" if fmt == "ternary" else fmt, V, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "memory_budget.csv"))
    args = ap.parse_args()

    cfg, hd, lin0, norm0, final_norm, tied = load_shapes()
    d = cfg.hidden_size
    L = cfg.num_hidden_layers
    print(f"{MODEL_ID}: L={L} d={d} intermediate={cfg.intermediate_size} "
          f"kv_heads={cfg.num_key_value_heads} head_dim={hd} vocab={cfg.vocab_size} tied={tied}")
    print("katman başına matrisler:", ", ".join(f"{n.split('.')[-2]}{s}" for n, s in lin0))
    norm_params_per_layer = sum(math.prod(s) for _, s in norm0)
    final_norm_params = math.prod(final_norm)

    rows = []
    for V in VOCABS:
        for drop in DROPPED:
            Lp = L - drop
            kv = 2 * Lp * CTX * cfg.num_key_value_heads * hd * 2
            other = 4 * (Lp * norm_params_per_layer + final_norm_params)
            for fmt in FORMATS:
                e = emb_bytes(fmt, V, d)
                body = Lp * sum(mat_bytes(fmt, o, i) for _, (o, i) in lin0)
                total = e + body + other
                theo = ""
                if fmt == "ternary":
                    body_t = Lp * sum(mat_bytes(fmt, o, i, theoretical=True) for _, (o, i) in lin0)
                    theo = round((e + body_t + other) / MiB, 3)
                rows.append({
                    "vocab": V,
                    "n_layers": Lp,
                    "format": fmt,
                    "embedding_bytes": e,
                    "body_bytes": body,
                    "other_bytes": other,
                    "total_MB": round(total / MiB, 3),
                    "total_MB_ternary_theoretical": theo,
                    "kv_cache_MB_ctx2048": round(kv / MiB, 3),
                    "fits_psram_32MB": total <= PSRAM_BYTES,
                    "fits_psram_32MB_with_kv2048": (total + kv) <= PSRAM_BYTES,
                })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Kontrol: fp16, tam model -> param sayısı * 2 + norm farkı ile tutarlı mı
    n_params = sum(p for p in [cfg.vocab_size * d,
                               L * sum(o * i for _, (o, i) in lin0),
                               L * norm_params_per_layer + final_norm_params])
    print(f"kontrol: tam modelin tekil param sayısı = {n_params:,}")

    hdr = f"{'vocab':>6} {'L':>3} {'format':>8} {'emb_MB':>8} {'body_MB':>8} {'total_MB':>9} {'theo_MB':>8} {'kv_MB':>7} fits fits+kv"
    print(hdr)
    for r in rows:
        print(f"{r['vocab']:>6} {r['n_layers']:>3} {r['format']:>8} {r['embedding_bytes']/MiB:>8.2f} "
              f"{r['body_bytes']/MiB:>8.2f} {r['total_MB']:>9.2f} {str(r['total_MB_ternary_theoretical']):>8} "
              f"{r['kv_cache_MB_ctx2048']:>7.2f} {r['fits_psram_32MB']!s:>5} {r['fits_psram_32MB_with_kv2048']}")
    print(f"\n{len(rows)} satır yazıldı -> {args.out}")


if __name__ == "__main__":
    main()
