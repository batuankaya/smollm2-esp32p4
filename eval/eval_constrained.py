"""eval_commands.py'yi DEĞİŞTİRMEDEN kısıtlı çözümlemeyle değerlendiren sarmalayıcı.

Kullanım:
    python eval/eval_constrained.py --model checkpoints/sft/smol135 --tag sft_constrained \
        --schema git:3ade1cc --device cpu --dtype fp32
    python eval/eval_constrained.py ... --no_constrain --tag sft_cpu      (aynı ayarlarla normal)

Nasıl bağlanıyor:
  * Seçilen şema modülü (--schema: dosya ya da git:<rev>) sys.modules["schema"]
    olarak yüklenir, SONRA eval_commands import edilir. Böylece schema_valid
    metriği de gramerle aynı şema sürümüyle hesaplanır (train/schema.py başka
    bir ajan tarafından değiştirilse bile).
  * model.generate sarılır: her çağrıda yeni bir GrammarLogitsProcessor
    (eval/constrained.py) logits_processor olarak eklenir. Greedy ve batch'li
    üretim eval_commands.generate'te olduğu gibi kalır.
Çıktılar: results/task_eval.csv (+ _breakdown) aynı kolonlarla; tag'e şema
etiketi eklenmez, şema sürümü results/constrained_timing.csv'de yazılır.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from constrained import (GrammarLogitsProcessor, TokenMasker, build_grammar,  # noqa: E402
                         load_schema, token_bytes_for)

TIMING_FIELDS = ["timestamp", "tag", "model", "schema", "schema_sha", "constrained", "test", "n",
                 "device", "dtype", "batch_size", "grammar_states", "grammar_table_kib",
                 "gen_seconds", "mask_seconds", "mask_steps", "mask_ms_per_step",
                 "mask_ms_per_row_step", "masks_computed", "json_valid", "schema_valid",
                 "exact_match"]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--schema", default="", help='schema.py yolu ya da "git:<rev>"')
    ap.add_argument("--test", default=os.path.join(ROOT, "data/commands/test_draft.jsonl"))
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--no_constrain", action="store_true", help="aynı ayarlarla normal üretim")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/task_eval.csv"))
    ap.add_argument("--timing_out", default=os.path.join(ROOT, "results/constrained_timing.csv"))
    ap.add_argument("--preds_dir", default=os.path.join(ROOT, "results/preds"))
    args = ap.parse_args()

    S, schema_label, schema_sha = load_schema(args.schema)
    sys.modules["schema"] = S                      # eval_commands bu modülü kullanır
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    import eval_commands as EC
    assert EC.validate is S.validate

    with open(args.test, encoding="utf-8") as f:
        examples = [json.loads(l) for l in f if l.strip()]
    if args.limit > 0:
        examples = examples[:args.limit]

    torch.set_num_threads(max(1, os.cpu_count() // 2)) if args.device == "cpu" else None
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    sys.path.insert(0, os.path.join(ROOT, "train"))
    from ternary import load_qat_if_any   # QAT/PTQ klasörü ise ternary + int8 aktivasyon
    model = load_qat_if_any(model, args.model).to(args.device).eval()

    g = build_grammar(S, schema_label, schema_sha)
    eos = tok.convert_tokens_to_ids(EC.IM_END)
    masker = TokenMasker(g, token_bytes_for(tok, model.config.vocab_size), eos)
    if masker.missing_single:
        print("UYARI: tek baytlık token'ı olmayan gramer baytları:", masker.missing_single)
    procs = []
    if not args.no_constrain:
        orig = model.generate

        @functools.wraps(orig)
        def gen(*a, **kw):
            ids = kw["input_ids"]
            p = GrammarLogitsProcessor(masker, ids.shape[1], ids.shape[0])
            procs.append(p)
            kw["logits_processor"] = LogitsProcessorList([p])
            return orig(*a, **kw)
        model.generate = gen

    t0 = time.time()
    summary, breakdown, rows = EC.evaluate(model, tok, examples, args.batch_size, args.max_new_tokens)
    secs = time.time() - t0
    ts = datetime.now().isoformat(timespec="seconds")
    test_rel = os.path.relpath(args.test, ROOT).replace("\\", "/")
    summary.update({"timestamp": ts, "tag": args.tag, "model": args.model, "test": test_rel,
                    "dtype": args.dtype, "batch_size": args.batch_size,
                    "max_new_tokens": args.max_new_tokens, "seconds": f"{secs:.1f}"})
    EC.append_csv(args.out, EC.MAIN_FIELDS, [{k: EC.fmt(v) for k, v in summary.items()}])
    for b in breakdown:
        b.update({"timestamp": ts, "tag": args.tag})
    EC.append_csv(os.path.join(os.path.dirname(args.out), "task_eval_breakdown.csv"),
                  EC.BREAK_FIELDS, [{k: EC.fmt(v) for k, v in b.items()} for b in breakdown])

    mask_s = sum(p.seconds for p in procs)
    steps = sum(p.steps for p in procs)
    row_steps = sum(p.steps * len(p.states) for p in procs)
    EC.append_csv(args.timing_out, TIMING_FIELDS, [{
        "timestamp": ts, "tag": args.tag, "model": args.model, "schema": schema_label,
        "schema_sha": schema_sha, "constrained": not args.no_constrain, "test": test_rel,
        "n": summary["n"], "device": args.device, "dtype": args.dtype, "batch_size": args.batch_size,
        "grammar_states": g.n_states, "grammar_table_kib": f"{g.table_bytes() / 1024:.1f}",
        "gen_seconds": f"{secs:.2f}", "mask_seconds": f"{mask_s:.3f}", "mask_steps": steps,
        "mask_ms_per_step": f"{1000 * mask_s / steps:.3f}" if steps else "",
        "mask_ms_per_row_step": f"{1000 * mask_s / row_steps:.4f}" if row_steps else "",
        "masks_computed": masker.n_compute if procs else "",
        "json_valid": EC.fmt(summary["json_valid"]), "schema_valid": EC.fmt(summary["schema_valid"]),
        "exact_match": EC.fmt(summary["exact_match"])}])

    os.makedirs(args.preds_dir, exist_ok=True)
    mname = os.path.basename(os.path.normpath(args.model))
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{args.tag}__{mname}")
    preds_path = os.path.join(args.preds_dir, f"{safe}.jsonl")
    with open(preds_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "intent", "difficulty", "text", "gold", "pred",
                                                  "json_valid", "schema_valid", "exact_match",
                                                  "intent_ok", "pred_intent", "tp", "fp", "fn")},
                               ensure_ascii=False) + "\n")

    print(f"== {args.tag} | {args.model} | şema {schema_label} sha={schema_sha} | "
          f"{'constrained' if procs else 'normal'} | n={summary['n']} | {secs:.1f}s -> {preds_path}")
    for k in ("json_valid", "schema_valid", "exact_match", "intent_acc", "slot_f1", "unknown_acc"):
        print(f"  {k:13s} {EC.fmt(summary[k])}")
    if steps:
        print(f"  maske: {mask_s:.2f} s / {steps} adım = {1000 * mask_s / steps:.2f} ms/adım (batch), "
              f"{masker.n_compute} farklı durum maskesi hesaplandı")


if __name__ == "__main__":
    main()
