"""v3 ternary dosya boyutu + calisma bellegi (vocab x katman) -> results/ternary_size.csv

Boyutlar export/export_llama2c.py'deki v3_sizes() formulunden HESAPLANIR (export ile ayni
kod) ve verilen gercek .bin dosyalariyla dogrulanir (--verify). Model sekli
(dim, hidden, head'ler) SmolLM2-135M config'inden okunur; budama yalnizca katman sayisini,
vocab kucultme yalnizca embedding satirlarini degistirir.

Sutunlar (bayt; *_MiB = 2^20 bayt):
  file_t2       : v3 dosyasi (2 bit/trit, 4 trit/bayt) = header + normlar + emb(int8+olcek) + katmanlar
  body_t2       : yalnizca ternary katmanlar (paketli trit'ler + satir basi fp32 olcek)
  body_b3       : AYNI katmanlar 5 trit/bayt (taban-3) paketlenseydi (satir basina ceil(in/5) bayt + olcek)
  file_b3       : taban-3 ile toplam dosya
  file_q80      : ayni model v2 Q8_0 (runq) dosyasi (karsilastirma)
  kv_fp32_S     : KV cache, fp32, seq_len=S  (2 * L * S * kv_dim * 4)
  runstate_S    : runt.c'nin tek calisma blogu (aktivasyonlar + logits + KV, seq_len=S), malloc_run_state ile ayni formul
  fits_32MiB_weights      : file_t2 <= 32 MiB (yalnizca agirliklar PSRAM'de)
  fits_32MiB_total_S      : file_t2 + runstate_S <= 32 MiB (firmware'in kendi PSRAM kullanimi HARIC)

  python eval/ternary_size.py --verify checkpoints/export/ptq_A2_v8k_L20_row_t2.bin \
      checkpoints/export/ptq_A2_v16k_L30_row_t2.bin
"""
import argparse
import csv
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "export"))
from export_llama2c import v3_sizes  # noqa: E402

MiB = 2 ** 20
PSRAM = 32 * MiB


def a16(n):
    return (n + 15) // 16 * 16


def runstate_bytes(dim, hidden, L, n_heads, n_kv, V, S):
    """runt.c malloc_run_state ile ayni (16 bayt hizali parcalar)."""
    hs = dim // n_heads
    kv_dim = n_kv * hs
    kv = L * S * kv_dim
    parts = [dim * 4] * 3 + [hidden * 4] * 2 + [dim * 4, kv_dim * 4, kv_dim * 4, n_heads * S * 4, V * 4,
                                                 kv * 4, kv * 4, max(dim, hidden), hs // 2 * 4, hs * 4]
    return sum(a16(p) for p in parts)


def b3_body(dim, hidden, L, n_heads, n_kv):
    hs = dim // n_heads
    kv_dim = n_kv * hs
    shapes = [(dim, dim), (kv_dim, dim), (kv_dim, dim), (dim, dim), (hidden, dim), (dim, hidden), (hidden, dim)]
    return L * sum(4 * o + o * math.ceil(i / 5) for o, i in shapes)


def q80_file(dim, hidden, L, n_heads, n_kv, V, gs=64):
    hs = dim // n_heads
    kv_dim = n_kv * hs
    mats = [V * dim] + L * [dim * dim, kv_dim * dim, kv_dim * dim, dim * dim, hidden * dim, dim * hidden, hidden * dim]
    return 256 + 4 * (2 * L * dim + dim) + sum(n + 4 * (n // gs) for n in mats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--vocabs", default="16384,8192")
    ap.add_argument("--layers", default="30,24,20")
    ap.add_argument("--seq_lens", default="128,256,512")
    ap.add_argument("--verify", nargs="*", default=[], help="gercek v3/v2 .bin dosyalari (yaninda .json)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/ternary_size.csv"))
    args = ap.parse_args()
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(args.hf)
    dim, hidden, H, KV = c.hidden_size, c.intermediate_size, c.num_attention_heads, c.num_key_value_heads
    seqs = [int(s) for s in args.seq_lens.split(",")]

    rows = []
    for V in map(int, args.vocabs.split(",")):
        for L in map(int, args.layers.split(",")):
            sz = v3_sizes(dim, hidden, L, H, KV, V, True)
            b3 = b3_body(dim, hidden, L, H, KV)
            r = dict(vocab=V, n_layers=L, file_t2=sz["total"], file_t2_MiB=round(sz["total"] / MiB, 3),
                     body_t2=sz["layers"], emb_int8=sz["emb"], norms=sz["norms"],
                     body_b3=b3, file_b3=sz["total"] - sz["layers"] + b3,
                     file_b3_MiB=round((sz["total"] - sz["layers"] + b3) / MiB, 3),
                     b3_saving_MiB=round((sz["layers"] - b3) / MiB, 3),
                     file_q80=q80_file(dim, hidden, L, H, KV, V),
                     file_q80_MiB=round(q80_file(dim, hidden, L, H, KV, V) / MiB, 3))
            for S in seqs:
                kv = 2 * L * S * KV * (dim // H) * 4
                rs = runstate_bytes(dim, hidden, L, H, KV, V, S)
                r[f"kv_fp32_{S}_MiB"] = round(kv / MiB, 3)
                r[f"runstate_{S}_MiB"] = round(rs / MiB, 3)
            r["fits_32MiB_weights"] = sz["total"] <= PSRAM
            for S in seqs:
                r[f"fits_32MiB_total_{S}"] = sz["total"] + runstate_bytes(dim, hidden, L, H, KV, V, S) <= PSRAM
            r["verified_file"] = ""
            rows.append(r)

    for path in args.verify:
        meta = json.load(open(path + ".json", encoding="utf-8"))
        actual = os.path.getsize(path)
        r = next(x for x in rows if x["vocab"] == meta["vocab_size"] and x["n_layers"] == meta["n_layers"])
        key = "file_t2" if meta["version"] == 3 else "file_q80"
        ok = actual == r[key]
        print(f"dogrulama {os.path.basename(path)}: gercek {actual} bayt, formul ({key}) {r[key]} -> {'ESIT' if ok else 'FARKLI'}")
        if not ok:
            raise SystemExit("formul gercek dosyayla uyusmuyor")
        r["verified_file"] = (r["verified_file"] + ";" if r["verified_file"] else "") + f"{os.path.basename(path)}={actual}"

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{'V':>6} {'L':>3} {'t2_MiB':>8} {'b3_MiB':>8} {'q80_MiB':>8} " +
          " ".join(f"rs{S:<4}" for S in seqs) + "  sigar(agirlik) " + " ".join(f"sigar(+rs{S})" for S in seqs))
    for r in rows:
        print(f"{r['vocab']:>6} {r['n_layers']:>3} {r['file_t2_MiB']:>8} {r['file_b3_MiB']:>8} {r['file_q80_MiB']:>8} " +
              " ".join(f"{r[f'runstate_{S}_MiB']:<6}" for S in seqs) + f"  {r['fits_32MiB_weights']!s:>14} " +
              " ".join(f"{r[f'fits_32MiB_total_{S}']!s:>11}" for S in seqs))
    print(f"yazildi: {args.out}")


if __name__ == "__main__":
    main()
