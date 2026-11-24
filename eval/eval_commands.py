"""Komut -> JSON görevinde model değerlendirmesi.

Kullanım:
    python eval/eval_commands.py --model HuggingFaceTB/SmolLM2-135M-Instruct --tag pre_sft
    python eval/eval_commands.py --model checkpoints/sft/smol135 --tag sft_135

Akış
----
* Her test cümlesi SFT'deki sohbet şablonuyla prompt'a çevrilir
  (train/command_schema.md, "Sohbet şablonu"):
      <|im_start|>system\\nConvert the command to JSON.<|im_end|>\\n
      <|im_start|>user\\n{cümle}<|im_end|>\\n<|im_start|>assistant\\n
  Prompt ve cevap token'ları SFT'de AYRI tokenize edilip birleştirildiği için
  burada da prompt tek başına tokenize edilir (sınırda aynı token'lar).
* Greedy decoding, max_new_tokens=64, <|im_end|> (id 2) üretilince durur.
  Batch'li üretim: kısa prompt'lar SOLDAN pad'lenir, böylece her satırın son
  token'ı aynı konumda olur ve yeni token'lar hizalı üretilir.
* Model çıktısı <|im_end|>'e kadar kesilir, baş/son boşluk atılır.

Metrikler (hepsi test seti üzerinde oran, 0..1)
-----------------------------------------------
* json_valid   : çıktı json.loads ile parse edilebiliyor.
* schema_valid : parse edilen nesne train/schema.validate'ten geçiyor.
* exact_match  : çıktı string'i altın compact JSON string'iyle birebir aynı
                 (anahtar sırası ve boşluk dahil; ESP'de sunucuya giden string bu).
* intent_acc   : tahmin edilen "intent" altınla aynı (parse edilemeyen = yanlış).
* slot_f1      : slot (anahtar, değer) çiftleri + missing listesindeki her
                 eleman ("missing", ad) çifti üzerinden MİKRO F1. Tüm test
                 setindeki TP/FP/FN toplanır, sonra P, R, F1 hesaplanır.
                 Parse edilemeyen çıktı 0 çift tahmin etmiş sayılır (hepsi FN).
                 Değerler json.dumps ile karşılaştırılır (22 ile 22.0 farklı, "22" farklı).
* unknown_acc  : altın intent'i "unknown" olan örneklerde intent_acc.
Kırılım: intent ve difficulty bazında n, json_valid, exact_match, intent_acc,
slot_f1 -> results/task_eval_breakdown.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
from schema import validate  # noqa: E402  (train/schema.py, veri ajanına ait)

SYSTEM = "Convert the command to JSON."
IM_END = "<|im_end|>"

MAIN_FIELDS = ["timestamp", "tag", "model", "test", "n", "json_valid", "schema_valid",
               "exact_match", "intent_acc", "slot_f1", "slot_p", "slot_r",
               "unknown_acc", "n_unknown", "dtype", "batch_size", "max_new_tokens",
               "seconds"]
BREAK_FIELDS = ["timestamp", "tag", "group_by", "group", "n", "json_valid",
                "schema_valid", "exact_match", "intent_acc", "slot_f1"]


# ---------------------------------------------------------------- şablon
def prompt_text(text: str) -> str:
    """Sohbet şablonunun cevaptan önceki kısmı (add_generation_prompt=True ile aynı)."""
    return (f"<|im_start|>system\n{SYSTEM}{IM_END}\n"
            f"<|im_start|>user\n{text}{IM_END}\n"
            f"<|im_start|>assistant\n")


def encode_prompt(tok, text: str) -> list[int]:
    return tok(prompt_text(text), add_special_tokens=False).input_ids


# ---------------------------------------------------------------- üretim
@torch.no_grad()
def generate(model, tok, texts: list[str], batch_size: int = 32,
             max_new_tokens: int = 64) -> list[str]:
    """Greedy, sol pad'li batch üretim. <|im_end|>'e kadar kesilmiş çıktıları döndürür."""
    device = next(model.parameters()).device
    im_end = tok.convert_tokens_to_ids(IM_END)
    pad = tok.pad_token_id if tok.pad_token_id is not None else im_end
    outs = []
    for i in range(0, len(texts), batch_size):
        ids = [encode_prompt(tok, t) for t in texts[i:i + batch_size]]
        L = max(len(x) for x in ids)
        input_ids = torch.tensor([[pad] * (L - len(x)) + x for x in ids], device=device)
        attn = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device=device)
        gen = model.generate(input_ids=input_ids, attention_mask=attn,
                             max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=im_end, pad_token_id=pad)
        for row in gen[:, L:].tolist():
            if im_end in row:
                row = row[:row.index(im_end)]
            outs.append(tok.decode(row, skip_special_tokens=False).strip())
    return outs


# ---------------------------------------------------------------- metrikler
def slot_pairs(obj) -> set:
    """Bir JSON nesnesinden (anahtar, değer) çiftleri; missing elemanları da dahil."""
    pairs = set()
    if not isinstance(obj, dict):
        return pairs
    slots = obj.get("slots")
    if isinstance(slots, dict):
        for k, v in slots.items():
            pairs.add((str(k), json.dumps(v, sort_keys=True)))
    miss = obj.get("missing")
    if isinstance(miss, list):
        for m in miss:
            pairs.add(("missing", json.dumps(m)))
    return pairs


def score_one(pred: str, gold: str) -> dict:
    gold_obj = json.loads(gold)
    try:
        obj = json.loads(pred)
        jv = True
    except Exception:  # noqa: BLE001
        obj, jv = None, False
    sv = bool(jv and validate(obj)[0])
    p_int = obj.get("intent") if isinstance(obj, dict) else None
    gp, pp = slot_pairs(gold_obj), slot_pairs(obj)
    return {"json_valid": jv, "schema_valid": sv, "exact_match": pred == gold,
            "intent_ok": p_int == gold_obj["intent"], "pred_intent": p_int,
            "tp": len(gp & pp), "fp": len(pp - gp), "fn": len(gp - pp)}


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r_ / (p + r_) if p + r_ else 0.0
    # Ne altında ne tahminde hiç çift yoksa (ör. yalnızca unknown grubu, doğru
    # tahmin) F1 tanımsızdır -> boş bırakılır (1.0 yazmak yanıltıcı olurdu).
    if tp + fp + fn == 0:
        p = r_ = f1 = ""
    return {"n": n,
            "json_valid": sum(r["json_valid"] for r in rows) / n,
            "schema_valid": sum(r["schema_valid"] for r in rows) / n,
            "exact_match": sum(r["exact_match"] for r in rows) / n,
            "intent_acc": sum(r["intent_ok"] for r in rows) / n,
            "slot_p": p, "slot_r": r_, "slot_f1": f1}


def evaluate(model, tok, examples: list[dict], batch_size=32, max_new_tokens=64):
    """examples: {"text","json",...}. (özet, kırılım, ayrıntılı satırlar) döndürür."""
    preds = generate(model, tok, [e["text"] for e in examples], batch_size, max_new_tokens)
    rows = []
    for e, p in zip(examples, preds):
        s = score_one(p, e["json"])
        s.update({"id": e.get("id"), "text": e["text"], "gold": e["json"], "pred": p,
                  "intent": e.get("intent") or json.loads(e["json"])["intent"],
                  "difficulty": e.get("difficulty", "")})
        rows.append(s)
    summary = aggregate(rows)
    unk = [r for r in rows if r["intent"] == "unknown"]
    summary["n_unknown"] = len(unk)
    summary["unknown_acc"] = (sum(r["intent_ok"] for r in unk) / len(unk)) if unk else ""
    breakdown = []
    for key in ("intent", "difficulty"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        for g in sorted(groups):
            a = aggregate(groups[g])
            a.update({"group_by": key, "group": g})
            breakdown.append(a)
    return summary, breakdown, rows


# ---------------------------------------------------------------- CLI
def append_csv(path, fields, rows):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id ya da yerel checkpoint klasörü")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--test", default=os.path.join(ROOT, "data/commands/test_draft.jsonl"))
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help=">0 ise ilk N örnek")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/task_eval.csv"))
    ap.add_argument("--preds_dir", default=os.path.join(ROOT, "results/preds"))
    args = ap.parse_args()

    with open(args.test, encoding="utf-8") as f:
        examples = [json.loads(l) for l in f if l.strip()]
    if args.limit > 0:
        examples = examples[:args.limit]

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    from ternary import load_qat_if_any   # train/ternary.py: QAT/PTQ klasörü ise ternary + int8 aktivasyon
    model = load_qat_if_any(model, args.model).to(args.device).eval()

    t0 = time.time()
    summary, breakdown, rows = evaluate(model, tok, examples, args.batch_size,
                                        args.max_new_tokens)
    secs = time.time() - t0
    ts = datetime.now().isoformat(timespec="seconds")

    summary.update({"timestamp": ts, "tag": args.tag, "model": args.model,
                    "test": os.path.relpath(args.test, ROOT).replace("\\", "/"),
                    "dtype": args.dtype, "batch_size": args.batch_size,
                    "max_new_tokens": args.max_new_tokens, "seconds": f"{secs:.1f}"})
    append_csv(args.out, MAIN_FIELDS, [{k: fmt(v) for k, v in summary.items()}])
    for b in breakdown:
        b.update({"timestamp": ts, "tag": args.tag})
    append_csv(os.path.join(os.path.dirname(args.out), "task_eval_breakdown.csv"),
               BREAK_FIELDS, [{k: fmt(v) for k, v in b.items()} for b in breakdown])

    os.makedirs(args.preds_dir, exist_ok=True)
    # results/preds/<tag>__<model adı>.jsonl (aynı tag'le iki model birbirini ezmesin)
    mname = os.path.basename(os.path.normpath(args.model))
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{args.tag}__{mname}")
    preds_path = os.path.join(args.preds_dir, f"{safe}.jsonl")
    with open(preds_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "intent", "difficulty", "text",
                                                  "gold", "pred", "json_valid",
                                                  "schema_valid", "exact_match", "intent_ok",
                                                  "pred_intent", "tp", "fp", "fn")},
                               ensure_ascii=False) + "\n")

    print(f"== {args.tag} | {args.model} | n={summary['n']} | {secs:.1f}s -> {preds_path}")
    for k in ("json_valid", "schema_valid", "exact_match", "intent_acc", "slot_f1",
              "slot_p", "slot_r", "unknown_acc"):
        print(f"  {k:13s} {fmt(summary[k])}")
    print("  -- kırılım --")
    for b in breakdown:
        print(f"  {b['group_by']:10s} {b['group']:11s} n={b['n']:3d} "
              f"json={b['json_valid']:.2f} em={b['exact_match']:.2f} "
              f"intent={b['intent_acc']:.2f} slotF1={fmt(b['slot_f1']) or '-'}")
    print("  örnek çıktılar:")
    for r in rows[:3]:
        print(f"    {r['text']!r} -> {r['pred'][:120]!r}")


if __name__ == "__main__":
    main()
