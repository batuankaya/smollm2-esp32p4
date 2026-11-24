"""WikiText-2 (raw, test) uzerinde bits-per-byte (bpb) olcumu.

Her sikistirma adimindan sonra ayni script calistirilir; sonuc --out CSV'sine
bir satir olarak eklenir.

Tasarim kararlari
-----------------
* Metin: Salesforce/wikitext, wikitext-2-raw-v1, test split. Satirlar "\n" ile
  birlestirilir ("\n".join). Veri setindeki satirlar zaten kendi "\n"'lerini
  tasidigi icin bu, orijinal dosyaya en yakin metni verir. (HF perplexity
  rehberi "\n\n".join kullanir; o secim fazladan bos satirlar ekler.)
* Tokenizasyon: add_special_tokens=False ile tum metin tek seferde tokenize
  edilir. Script, decode(ids) == metin oldugunu kontrol eder; boylece puanlanan
  tokenlar tam olarak metnin tum UTF-8 baytlarina karsilik gelir.
* Ilk token: Basa bir "onek" token (varsayilan <|endoftext|>, id 0; SmolLM2
  on-egitiminde belge ayiricisi) eklenir. Bu onek token hedef olarak
  PUANLANMAZ, yalnizca kosul olarak kullanilir. Boylece metnin ILK tokeni dahil
  butun tokenlar puanlanir ve bpb paydasi = metnin tam UTF-8 bayt sayisi olur.
  (--prefix_token -1 verilirse onek eklenmez; o zaman ilk token puanlanamaz ve
  paydadan o tokenin baytlari cikarilir.)
* Kayan pencere: dizi (onek dahil) uzerinde pencere baslangiclari 0, stride,
  2*stride, ...; her pencere en fazla ctx token. Her pencerede yalnizca daha
  once puanlanmamis tokenlar hedef alinir, yani her token tam bir kez puanlanir;
  ilk pencere disindaki tokenlar en az (ctx - stride) tokenlik baglam gorur.
* NLL, logitler fp32'ye cevrilerek hesaplanir (bf16 modelde de).
* bpb = toplam_NLL_nat / (ln2 * n_bytes); token_ppl = exp(toplam_NLL / n_tokens).
  token_ppl vocab'a bagli oldugu icin yalnizca bilgi amaclidir.
"""
import argparse
import csv
import math
import os
import time
from datetime import datetime

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

CSV_COLUMNS = [
    "timestamp", "tag", "model", "dtype", "ctx", "stride", "n_tokens", "n_bytes",
    "nll_nats_total", "bpb", "token_ppl", "vocab_size", "n_params", "seconds",
]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _load_qat(model, path):
    """Ternary QAT/PTQ klasörü ise (qat_config.json) ternary + int8 aktivasyonla çalıştır."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    from ternary import load_qat_if_any
    return load_qat_if_any(model, path)


def load_text(sep: str = "\n") -> str:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return sep.join(ds["text"])


@torch.no_grad()
def sliding_window_nll(model, ids: torch.Tensor, ctx: int, stride: int,
                       device, max_windows=None):
    """ids: 1-D tensor (onek dahil). ids[0] hic hedef olmaz.
    Dondurur: (toplam NLL nat, puanlanan token sayisi, son puanlanan pozisyon+1)."""
    seq_len = ids.size(0)
    total_nll = 0.0
    n_scored = 0
    prev_end = 1  # pozisyon 0 (onek / ilk token) hedef degil
    n_windows = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + ctx, seq_len)
        if end <= prev_end:
            break
        window = ids[begin:end].unsqueeze(0).to(device)
        logits = model(window).logits[0].float()  # [L, V]
        # pozisyon p'deki token, p-1'deki logitle tahmin edilir
        tgt_start = prev_end - begin  # pencere icindeki ilk hedef indeksi (>=1)
        pred = logits[tgt_start - 1:-1]
        tgt = window[0, tgt_start:]
        total_nll += F.cross_entropy(pred, tgt, reduction="sum").item()
        n_scored += tgt.numel()
        prev_end = end
        n_windows += 1
        if max_windows is not None and n_windows >= max_windows:
            break
        if end == seq_len:
            break
    return total_nll, n_scored, prev_end, n_windows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id veya yerel checkpoint yolu")
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=1024)
    ap.add_argument("--tag", required=True, help="sikistirma adimi etiketi, or. baseline")
    ap.add_argument("--out", default="results/baseline.csv")
    ap.add_argument("--max_windows", type=int, default=None, help="hizli deneme icin")
    ap.add_argument("--prefix_token", type=int, default=0,
                    help="basa eklenen kosul tokeni id'si (varsayilan 0=<|endoftext|>); -1 = onek yok")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert 0 < args.stride <= args.ctx, "stride 1..ctx araliginda olmali"

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPES[args.dtype])
    model = _load_qat(model, args.model)
    model.to(args.device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    vocab_size = model.get_input_embeddings().weight.shape[0]

    text = load_text("\n")
    text_ids = tok(text, add_special_tokens=False).input_ids
    if tok.decode(text_ids) != text:
        raise RuntimeError("decode(encode(metin)) != metin; bayt sayimi tokenlarla tutarsiz olur")

    if args.prefix_token >= 0:
        ids = [args.prefix_token] + text_ids
        n_prefix = 1      # ids[0] onek, metnin tum tokenlari puanlanir
    else:
        ids = text_ids
        n_prefix = 0      # ids[0] metnin ilk tokeni, puanlanamaz
    ids = torch.tensor(ids, dtype=torch.long)

    nll, n_tokens, end, n_windows = sliding_window_nll(
        model, ids, args.ctx, args.stride, args.device, args.max_windows)

    # Puanlanan metin = ids[1:end] tokenlarinin karsiligi. Bayt sayisi bu tokenlarin
    # decode edilmis metninden degil, metnin onekleri farkindan hesaplanir
    # (BPE tokenlari tek basina decode edilince UTF-8 karakteri bolunebilir).
    first_scored = 1 - n_prefix          # text_ids icindeki ilk puanlanan indeks
    last_scored = end - n_prefix         # text_ids icinde puanlanan son indeks + 1
    if last_scored == len(text_ids):
        scored_upto = len(text.encode("utf-8"))
    else:
        scored_upto = len(tok.decode(text_ids[:last_scored]).encode("utf-8"))
    skipped = len(tok.decode(text_ids[:first_scored]).encode("utf-8")) if first_scored else 0
    n_bytes = scored_upto - skipped
    assert n_tokens == last_scored - first_scored

    bpb = nll / (math.log(2) * n_bytes)
    token_ppl = math.exp(nll / n_tokens)
    seconds = time.time() - t0

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tag": args.tag, "model": args.model, "dtype": args.dtype,
        "ctx": args.ctx, "stride": args.stride,
        "n_tokens": n_tokens, "n_bytes": n_bytes,
        "nll_nats_total": f"{nll:.4f}", "bpb": f"{bpb:.6f}",
        "token_ppl": f"{token_ppl:.4f}", "vocab_size": vocab_size,
        "n_params": n_params, "seconds": f"{seconds:.1f}",
    }
    print(f"windows={n_windows}  text_tokens_total={len(text_ids)}  "
          f"text_bytes_total={len(text.encode('utf-8'))}")
    for k in CSV_COLUMNS:
        print(f"{k:>15}: {row[k]}")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    write_header = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
