"""Neden QAT gerekli?  fp | PTQ int8 | PTQ int4 (satır / grup 64) | PTQ ternary | QAT ternary yan yana
-> results/ptq_bits.csv.

Hepsi eğitimsiz (QAT hariç) ve AYNI fp32 checkpoint'ten; yalnızca blok içi lineer ağırlıkları
(q/k/v/o/gate/up/down, train/ternary.py TARGETS) sahte-kuantize edilir. Simetrik kuantizasyon:
  int8 satır   : s = max|w_satır| / 127,  q = round(w/s) clamp [-127,127] (255 seviye)
  int4 satır   : s = max|w_satır| / 7,    q = round(w/s) clamp [-7,7]   (simetrik, 15 seviye; -8 kullanılmaz)
  int4 grup64  : aynısı, her satırın 64'lük giriş grubu başına ayrı s (Q4_0 benzeri)
  ternary      : train/ternary.py BitLinear (absmean, satır ölçeği); aktivasyon int8 ('t_row_a8', dağıtım
                 biçimi) ya da fp ('t_row')
Aktivasyonlar fp32 (ternary 't_row_a8' ve QAT hariç: onlarda token başı int8). Embedding (= bağlı lm_head)
HER satırda fp32 bırakılır: tek değişken blok ağırlıkları olsun; export'ta embedding zaten satır başı int8
ve bu ~%0 fark yaratır (CSV 'embed' sütunu = fp32). QAT satırı: aynı kaynaktan QAT'lı checkpoint
(load_qat_if_any ile: ternary + int8 aktivasyon, embedding fp32 olarak değerlendirilir).

Hat A: exact_match/json_valid/intent_acc/slot_f1 (eval_commands.evaluate), iki test seti
       (test_draft = qat.csv'deki 206'lık; test_v3 = held-out, yalnızca değerlendirme).
Hat B: WikiText-2 test bpb (ctx 1024, stride 512, önek <|endoftext|>; bpb.py varsayılanı 2048/1024, burada lineB_bpb_ctx1024.csv ile aynı protokol; CSV ctx/stride sütunu içermez).

    python eval/ptq_bits.py --line A --src checkpoints/distill/A2_v8k_L24/best --qat checkpoints/qat_v4/QA4_v8k_L24_e16/best --name A_v8k_L24
    python eval/ptq_bits.py --line B --src checkpoints/distill/B_v8k_L24/best --qat checkpoints/qat/QB_v8k_L24/best --name B_v8k_L24
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import ternary as TQ  # noqa: E402

FIELDS = ["timestamp", "line", "name", "src", "config", "weight", "granularity", "act", "embed",
          "test_set", "n", "exact_match", "json_valid", "intent_acc", "slot_f1", "answer_ce",
          "bpb", "token_ppl", "seconds"]
CONFIGS = ["fp", "int8_row", "int4_row", "int4_g64", "t_row", "t_row_a8", "qat"]
META = {  # weight, granularity, act
    "fp": ("fp32", "-", "fp32"), "int8_row": ("int8", "row", "fp32"),
    "int4_row": ("int4", "row", "fp32"), "int4_g64": ("int4", "g64", "fp32"),
    "t_row": ("ternary", "row", "fp32"), "t_row_a8": ("ternary", "row", "int8"),
    "qat": ("ternary_qat", "row", "int8"),
}
TEST_SETS = {"test_draft": "data/commands/test_draft.jsonl", "test_v3": "data/commands/test_v3.jsonl"}


def fake_quant(w, bits, group=0):
    """Simetrik sahte kuantizasyon: W_q = round(W/s)*s, s = absmax/qmax (satır ya da satır×grup başı)."""
    qmax = 2 ** (bits - 1) - 1
    out_f, in_f = w.shape
    if group:
        assert in_f % group == 0, (in_f, group)
        wg = w.reshape(out_f, in_f // group, group)
    else:
        wg = w.reshape(out_f, 1, in_f)
    s = (wg.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-8)
    q = (wg / s).round().clamp(-qmax, qmax)   # simetrik: |w/s| <= qmax, -qmax-1 zaten ölü seviyeydi
    return (q * s).reshape(out_f, in_f)


def quantize_blocks(model, bits, group=0):
    n = 0
    with torch.no_grad():
        for _, _, _, lin in TQ._target_linears(model):
            lin.weight.copy_(fake_quant(lin.weight.float(), bits, group))
            n += 1
    return n


def build(base, cfg):
    m = copy.deepcopy(base)
    if cfg == "int8_row":
        quantize_blocks(m, 8)
    elif cfg == "int4_row":
        quantize_blocks(m, 4)
    elif cfg == "int4_g64":
        quantize_blocks(m, 4, 64)
    elif cfg in ("t_row", "t_row_a8"):
        TQ.apply_ternary(m, "row", "int8" if cfg == "t_row_a8" else "none")
    return m


def eval_A(model, tok, ex, args):
    from eval_commands import evaluate
    from sft import encode_example, val_loss
    s, _, _ = evaluate(model, tok, ex, batch_size=32, max_new_tokens=64)
    enc = [encode_example(tok, e, 128)[:2] for e in ex]
    ce = val_loss(model, enc, 32, tok.convert_tokens_to_ids("<|im_end|>"), args.device, False)
    model.eval()
    return {"n": s["n"], "exact_match": s["exact_match"], "json_valid": s["json_valid"],
            "intent_acc": s["intent_acc"], "slot_f1": s["slot_f1"], "answer_ce": ce}


_IDS_CACHE = {}


def text_ids_for(tk, text):
    """Metni VERİLEN tokenizer ile kodla (QAT modeli --src'den farklı vocab'a sahip olabilir); bpb.py gibi
    decode(encode(metin)) == metin doğrulaması."""
    key = id(tk)
    if key not in _IDS_CACHE:
        ids = tk(text, add_special_tokens=False).input_ids
        if tk.decode(ids) != text:
            raise RuntimeError("decode(encode(metin)) != metin; bayt sayimi tokenlarla tutarsiz olur")
        _IDS_CACHE[key] = ids
    return _IDS_CACHE[key]


def eval_B(model, tk, text, args):
    from bpb import sliding_window_nll
    text_ids = text_ids_for(tk, text)
    ids = torch.tensor([0] + text_ids, dtype=torch.long)
    nll, n_tok, end, _ = sliding_window_nll(model, ids, 1024, 512, args.device)
    assert end - 1 == len(text_ids), "tüm metin puanlanmalı"
    return {"n": n_tok, "bpb": nll / (math.log(2) * len(text.encode("utf-8"))),
            "token_ppl": math.exp(nll / n_tok)}


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", choices=["A", "B"], required=True)
    ap.add_argument("--src", required=True, help="fp32 distill checkpoint (PTQ kaynağı)")
    ap.add_argument("--qat", default="", help="aynı hattın QAT'lı checkpoint'i (config 'qat' için)")
    ap.add_argument("--name", required=True, help="CSV 'name' sütunu, ör. A_v8k_L24")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/ptq_bits.csv"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_n", type=int, default=0, help="duman testi: test örneği sayısı sınırı")
    ap.add_argument("--no_write", action="store_true")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def load(path):
        tok = AutoTokenizer.from_pretrained(path)
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        return tok, m

    tok, base = load(args.src)
    if args.line == "A":
        sets = {}
        for k, p in TEST_SETS.items():
            with open(os.path.join(ROOT, p), encoding="utf-8") as f:
                sets[k] = [json.loads(l) for l in f if l.strip()][: args.max_n or None]
    else:
        from bpb import load_text
        text = load_text("\n")
        if args.max_n:   # duman testi: metnin ilk max_n karakteri
            text = text[: args.max_n]
        sets = {"wikitext2_test": None}

    for cfg in args.configs.split(","):
        t0 = time.time()
        if cfg == "qat":
            if not args.qat:
                print("qat atlandı (--qat yok)")
                continue
            tk, m = load(args.qat)
            m = TQ.load_qat_if_any(m, args.qat)
            src = args.qat
        else:
            tk, m, src = tok, build(base, cfg), args.src
        m.to(args.device).eval()
        w, g, a = META[cfg]
        if cfg == "qat":   # ölçek/aktivasyon bilgisi QAT checkpoint'inin qat_config.json'undan
            with open(os.path.join(args.qat, TQ.QAT_CONFIG), encoding="utf-8") as f:
                qc = json.load(f)
            g, a = qc["scale"] + (f"_g{qc['group']}" if qc.get("group") else ""), qc["act_quant"]
        for sname, ex in sets.items():
            t1 = time.time()
            with torch.no_grad():
                r = eval_A(m, tk, ex, args) if args.line == "A" else eval_B(m, tk, text, args)
            row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "line": args.line, "name": args.name,
                   "src": src.replace("\\", "/"), "config": cfg, "weight": w, "granularity": g, "act": a,
                   "embed": "fp32", "test_set": sname, "seconds": f"{time.time() - t1:.1f}"}
            row.update({k: fmt(v) for k, v in r.items()})
            if not args.no_write:
                new = not os.path.exists(args.out)
                with open(args.out, "a", newline="", encoding="utf-8") as f:
                    wr = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        del m
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


def _selftest():
    w = torch.randn(8, 128)
    for bits, grp in ((8, 0), (4, 0), (4, 64)):
        q = fake_quant(w, bits, grp)
        err = (q - w).abs().max().item()
        lv = len(torch.unique(q[0, :64] if grp else q[0]))
        qmax = 2 ** (bits - 1) - 1
        assert lv <= 2 * qmax + 1, lv   # simetrik: int4 en çok 15, int8 en çok 255 seviye
        print(f"selftest int{bits} grup={grp}: max hata {err:.4f}, satırda {lv} seviye")
    big = torch.randn(64, 4096)   # 4096 örnek/satır: tüm [-7,7] seviyeleri dolar, -8 asla çıkmaz
    s4 = big.abs().amax(dim=-1, keepdim=True) / 7
    q4 = (fake_quant(big, 4) / s4).round()
    assert q4.min() == -7 and q4.max() == 7, (q4.min(), q4.max())
    assert len(torch.unique(q4)) == 15, len(torch.unique(q4))
    assert (fake_quant(w, 4, 64) - w).abs().mean() < (fake_quant(w, 4) - w).abs().mean()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        _selftest()
    else:
        main()
