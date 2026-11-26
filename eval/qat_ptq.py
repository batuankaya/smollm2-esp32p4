"""PTQ referansı: EĞİTİMSİZ ternary (yalnızca kuantize) modelin kalitesi -> results/qat.csv.

"QAT olmadan ne kaybediyoruz?" sorusunun cevabı. Aynı fp checkpoint, aynı script,
aynı dtype (fp32) ile: fp (kuantizasyonsuz) ve ternary varyantları ölçülür:
  ölçek {row, tensor} × aktivasyon {int8, none}
Kuantizasyon train/ternary.py'deki AYNI BitLinear ile (QAT'ın 0. adımı ile birebir).

    python eval/qat_ptq.py --line A --src checkpoints/distill/A2_v16k_L30/best
    python eval/qat_ptq.py --line B --src checkpoints/vocab16384/base135

Hat A metriği: test seti (data/commands/test_draft.jsonl) exact match (+json_valid, intent, slot_f1).
Hat B metriği: WikiText-2 TEST bpb (eval/bpb.py ile aynı ayar: ctx 2048, stride 1024, önek <|endoftext|>).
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

FIELDS = ["timestamp", "kind", "line", "src", "scale", "act_quant", "dtype", "metric", "value",
          "n", "zero_frac", "extra", "seconds"]


def append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def parse_cfg(cfg):
    """'row:int8' | 'tensor:none' | 'group128:int8' | 'group128h:int8' (h = fp16 grup ölçeği)
    | ...':i8=0-23' (int8 kalacak bloklar, '-' ile). -> (scale, act, apply_ternary kwargs)."""
    parts = cfg.split(":")
    if len(parts) < 2:
        raise SystemExit(f"--configs {cfg!r}: 'ölçek:aktivasyon[:i8=0-23]' bekleniyor")
    sc, act, kw = parts[0], parts[1], {}
    if sc.startswith("group"):
        g = sc[5:]
        kw["scale_fp16"] = g.endswith("h")
        g = g.rstrip("h")
        if not g.isdigit():
            raise SystemExit(f"--configs {cfg!r}: grup boyu yok (ör. group128 ya da group128h)")
        kw["group"], sc = int(g), "group"
    elif sc not in ("row", "tensor"):
        raise SystemExit(f"--configs {cfg!r}: ölçek row|tensor|groupG[h] olmalı")
    for extra in parts[2:]:
        if not extra.startswith("i8="):
            raise SystemExit(f"--configs {cfg!r}: bilinmeyen ek {extra!r} (yalnızca i8=0-23)")
        kw["int8_layers"] = [int(x) for x in extra[3:].split("-") if x]
    return sc, act, kw


def zero_frac(model):
    z = n = 0
    for _, m in TQ.bitlinears(model):
        if m.weight_format != "ternary":
            continue
        t, _ = m.quant_parts()
        z += int((t == 0).sum())
        n += t.numel()
    return z / n if n else float("nan")


def eval_A(model, tok, args):
    from eval_commands import evaluate
    with open(args.test, encoding="utf-8") as f:
        ex = [json.loads(l) for l in f if l.strip()]
    s, _, _ = evaluate(model, tok, ex, batch_size=32, max_new_tokens=64)
    extra = {k: round(s[k], 4) for k in ("json_valid", "intent_acc", "slot_f1")}
    # sürekli metrik: test setinde doğru cevap token'larının CE'si (teacher forcing; EM 0'a
    # düştüğünde bile "ne kadar uzak" bilgisini verir)
    from sft import encode_example, val_loss
    enc = [encode_example(tok, e, 128)[:2] for e in ex]
    extra["answer_ce"] = round(val_loss(model, enc, 32, tok.convert_tokens_to_ids("<|im_end|>"), args.device, False), 4)
    model.eval()
    return "exact_match", s["exact_match"], s["n"], extra


def eval_B(model, tok, args):
    from bpb import load_text, sliding_window_nll
    text = load_text("\n")
    text_ids = tok(text, add_special_tokens=False).input_ids
    ids = torch.tensor([0] + text_ids, dtype=torch.long)
    nll, n_tok, end, _ = sliding_window_nll(model, ids, 2048, 1024, args.device)
    assert end - 1 == len(text_ids), "tüm metin puanlanmalı"
    n_bytes = len(text.encode("utf-8"))
    return "bpb", nll / (math.log(2) * n_bytes), n_tok, {"n_bytes": n_bytes, "token_ppl": round(math.exp(nll / n_tok), 3)}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", choices=["A", "B"], required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--configs", default="fp,row:int8,row:none,tensor:int8,tensor:none",
                    help="virgülle: fp | row:int8 | group128:int8 | group128h:int8 (fp16 ölçek) | row:int8:i8=0-23")
    ap.add_argument("--test", default=os.path.join(ROOT, "data/commands/test_draft.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/qat.csv"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gpu_mem_frac", type=float, default=0.22, help="GPU paylaşımı: bu süreç için üst sınır")
    args = ap.parse_args()
    if args.device.startswith("cuda") and args.gpu_mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src)
    base = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.float32).eval()
    fn = eval_A if args.line == "A" else eval_B
    for cfg in args.configs.split(","):
        t0 = time.time()
        m = copy.deepcopy(base)
        scale, act = ("-", "-") if cfg == "fp" else cfg.split(":")[:2]
        if cfg != "fp":
            sc, act, kw = parse_cfg(cfg)
            try:
                TQ.apply_ternary(m, sc, act, **kw)
            except ValueError as e:
                raise SystemExit(f"--configs {cfg!r}: {e}")
            if kw:   # CSV 'scale' sütunu: seçenekler dahil (ör. group128h+i8=0-23)
                scale = cfg.split(":")[0] + "".join("+" + x for x in cfg.split(":")[2:])
        m.to(args.device).eval()
        zf = zero_frac(m) if cfg != "fp" else ""
        with torch.no_grad():
            metric, val, n, extra = fn(m, tok, args)
        row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "fp" if cfg == "fp" else "ptq",
               "line": args.line, "src": args.src.replace("\\", "/"), "scale": scale, "act_quant": act,
               "dtype": "fp32", "metric": metric, "value": f"{val:.4f}", "n": n,
               "zero_frac": f"{zf:.4f}" if zf != "" else "", "extra": json.dumps(extra),
               "seconds": f"{time.time() - t0:.1f}"}
        append(args.out, row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del m
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
