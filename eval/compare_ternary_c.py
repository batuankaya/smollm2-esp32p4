"""Ternary (v3) C referansini (export/c_ref/runt.exe) Python BitLinear modeliyle karsilastirir.

Python tarafi: train/ternary.load_qat_if_any ile yuklenen model (CPU, fp32, eager);
yani ternary agirlik (T*s) + token basi int8 aktivasyon kuantizasyonu, egitim/eval
ile AYNI kod. Iki referans:
  qat_fp32emb : model oldugu gibi (embedding / lm_head fp32)  -> dosya formatinin
                (int8 embedding) toplam etkisi
  qat_emb8    : ayni model, embedding (ve ona bagli lm_head) export'taki
                quantize_rows_int8 ile int8'e yuvarlanip geri acilmis. runt.c'nin
                hesapladigi fonksiyonun BIREBIR karsiligi; C kodunun dogrulugu bununla olculur.
C tarafi: runt.exe ayni prompt token id'leriyle (PC'de eval_commands.encode_prompt).

Olculenler (results/ternary_c_check.csv; export_check.csv ile ayni sutunlar + ekler):
  n_match / first_mismatch, max_abs_logit_diff_first_step, max_abs_logit_diff_matched,
  hf_top2_margin_at_mismatch, ref_fp32_vs_fp64_first_step (referansin kendi
  "gurultu tabani": ayni algoritma fp64'te), ref_fp32_vs_fp64_n_match (token duzeyinde
  taban: Python fp32 ve fp64 greedy ciktilarinin ortak onek uzunlugu; int8 aktivasyon
  yuvarlamasi kayan nokta farkini buyuttugu icin Python'un KENDISI bile fp32/fp64'te
  ayrisabilir), min_ref_top2_margin (tum adimlarda
  referansin en kucuk 1.-2. logit farki; kucukse esitlige yakin adim vardi), c_text_ok.

--constrained: ayni modelle JSON gramerli kisitli cozumleme (compare_constrained_c.py
mantigi, runt.exe -g) -> results/ternary_constrained_check.csv.

Kullanim:
  python eval/compare_ternary_c.py --hf checkpoints/ptq/A2_v8k_L20_row \
      --bin checkpoints/export/ptq_A2_v8k_L20_t2.bin \
      --tokenizer_bin checkpoints/export/vocab8192/tokenizer.bin [--constrained]
"""
import argparse
import copy
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "export"))
EXE = ".exe" if os.name == "nt" else ""

GENERAL = [  # komut disi birkac cumle (compare_hf_c.py ile ayni)
    "Set an alarm for 7 am",
    "Turn off the living room lights",
    "Start a 10 minute timer for the pasta",
    "What is the capital of France?",
]


def make_emb8(model):
    """Embedding'i (tied -> lm_head da) export'taki int8 satir kuantizasyonuyla degistirir."""
    from export_llama2c import quantize_rows_int8
    m = copy.deepcopy(model)
    emb = m.get_input_embeddings().weight
    head = m.get_output_embeddings().weight
    tied = emb.data_ptr() == head.data_ptr()
    with torch.no_grad():
        q, s = quantize_rows_int8(emb)
        emb.copy_(q.float() * s[:, None])
        if not tied:
            q, s = quantize_rows_int8(head)
            head.copy_(q.float() * s[:, None])
    return m


def append_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="QAT best/ ya da PTQ klasoru (qat_config.json)")
    ap.add_argument("--bin", required=True, help="export_llama2c.py --version 3 ciktisi")
    ap.add_argument("--tokenizer_bin", required=True)
    ap.add_argument("--c_dir", default=os.path.join(ROOT, "export/c_ref"))
    ap.add_argument("--test", default=os.path.join(ROOT, "data/commands/test_draft.jsonl"))
    ap.add_argument("--n_test", type=int, default=16)
    ap.add_argument("--n", type=int, default=48, help="uretilecek token (EOS'ta durmadan)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/ternary_c_check.csv"))
    ap.add_argument("--plain_prompts", help="duz metin prompt dosyasi (satir basina bir prompt): sohbet sablonu YOK, "
                    "test seti/GENERAL kullanilmaz (hat B base modeli)")
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--schema", default=os.path.join(ROOT, "train/schema.py"))
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--out_constrained", default=os.path.join(ROOT, "results/ternary_constrained_check.csv"))
    args = ap.parse_args()
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "", \
        "CPU'da calistirin: CUDA_VISIBLE_DEVICES=''"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from constrained import load_schema
    S, label, sha = load_schema(args.schema)
    sys.modules["schema"] = S
    import eval_commands as EC
    from compare_hf_c import hf_greedy, run_c
    from ternary import load_qat_if_any

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.hf)
    model = AutoModelForCausalLM.from_pretrained(args.hf, dtype=torch.float32, attn_implementation="eager")
    model = load_qat_if_any(model, args.hf).eval()
    refs = {"qat_fp32emb": model, "qat_emb8": make_emb8(model)}
    exe = os.path.join(args.c_dir, "runt" + EXE)
    tmp = os.path.join(ROOT, "checkpoints/export/tmp")
    os.makedirs(tmp, exist_ok=True)

    if args.plain_prompts:
        with open(args.plain_prompts, encoding="utf-8") as f:
            texts = [l.strip() for l in f if l.strip()]
    else:
        with open(args.test, encoding="utf-8") as f:
            texts = [json.loads(l)["text"] for l in f if l.strip()][:args.n_test]
        texts += GENERAL

    rows, stamp = [], datetime.now().isoformat(timespec="seconds")
    for text in texts:
        ids = tok.encode(text, add_special_tokens=False) if args.plain_prompts else EC.encode_prompt(tok, text)
        ref_out = {name: hf_greedy(m, ids, args.n) for name, m in refs.items()}
        floor, floor_tok = {}, {}
        for name, m in refs.items():
            m64 = copy.deepcopy(m).double()
            with torch.no_grad():
                l64 = m64(input_ids=torch.tensor([ids])).logits[0, -1].numpy()
            floor[name] = float(np.abs(ref_out[name][1][0].astype(np.float64) - l64).max())
            # token duzeyinde taban: AYNI Python algoritmasi fp64'te greedy -> fp32 ile kac token ortak?
            g64, _ = hf_greedy(m64, ids, args.n)
            g32 = ref_out[name][0]
            floor_tok[name] = next((i for i in range(len(g32)) if g32[i] != g64[i]), len(g32))
            del m64
        c_gen, c_text, c_logits, c_err, _ = run_c(exe, args.bin, args.tokenizer_bin, ids, args.n,
                                                  os.path.join(tmp, "logits_t2.bin"))
        c_text_ok = c_text.decode("utf-8", errors="replace") == tok.decode(c_gen)
        print(f"\n=== {text!r} ({len(ids)} token) C: {c_text.decode('utf-8', errors='replace')[:60]!r}")
        for ref, (hf_gen, hf_logits) in ref_out.items():
            c_l = c_logits.reshape(-1, hf_logits.shape[1])
            n = min(len(c_gen), len(hf_gen))
            mism = next((i for i in range(n) if c_gen[i] != hf_gen[i]), -1)
            n_match = n if mism < 0 else mism
            upto = n if mism < 0 else mism + 1
            diffs = np.abs(hf_logits[:upto] - c_l[:upto]).max(axis=1)
            top2 = np.sort(hf_logits, axis=1)[:, -2:]
            margins = top2[:, 1] - top2[:, 0]
            margin = f"{margins[mism]:.6g}" if mism >= 0 else ""
            print(f"   vs {ref:12s}: n_match={n_match}/{n} first_mismatch={mism} max|dlogit| ilk={diffs[0]:.4g} "
                  f"eslesen={diffs.max():.4g} taban(fp32-fp64)={floor[ref]:.4g} min_margin={margins[:upto].min():.4g} "
                  f"py32-py64 ortak token={floor_tok[ref]}")
            rows.append(dict(
                timestamp=stamp, prompt=text, format="v3_ternary", reference=ref,
                model_bin=os.path.basename(args.bin), n_prompt_tokens=len(ids), n_tokens=n,
                n_match=n_match, first_mismatch=mism,
                max_abs_logit_diff_first_step=f"{diffs[0]:.6g}",
                max_abs_logit_diff_matched=f"{diffs.max():.6g}",
                hf_top2_margin_at_mismatch=margin,
                ref_fp32_vs_fp64_first_step=f"{floor[ref]:.6g}",
                c_text_ok=c_text_ok,
                ref_fp32_vs_fp64_n_match=floor_tok[ref],
                min_ref_top2_margin=f"{margins[:upto].min():.6g}",
                hf_model=os.path.relpath(args.hf, ROOT).replace("\\", "/")))
    append_rows(args.out, rows)
    for ref in refs:
        rr = [r for r in rows if r["reference"] == ref]
        print(f"{ref}: {sum(r['first_mismatch'] == -1 for r in rr)}/{len(rr)} prompt birebir "
              f"(Python fp32 vs fp64 kendi aralarinda: {sum(r['ref_fp32_vs_fp64_n_match'] == r['n_tokens'] for r in rr)}"
              f"/{len(rr)}); "
              f"ilk adim max|dlogit| en buyuk {max(float(r['max_abs_logit_diff_first_step']) for r in rr):.4g}")
    print(f"yazildi: {args.out}")

    if args.constrained:
        from compare_constrained_c import hf_constrained, read_tokenizer_bin
        from compare_constrained_c import run_c as run_c_g
        from constrained import Grammar, TokenMasker, token_bytes_for
        g = Grammar.load(args.grammar_bin)
        if g.meta.get("schema_sha") not in (None, sha):
            print(f"UYARI: gramer sema sha={g.meta.get('schema_sha')} != {sha}")
        V = model.config.vocab_size
        tb = token_bytes_for(tok, V)
        tok_equal = tb == read_tokenizer_bin(args.tokenizer_bin, V)
        eos = tok.convert_tokens_to_ids(EC.IM_END)
        masker = TokenMasker(g, tb, eos)
        m8 = refs["qat_emb8"]
        crow = []
        for text in texts:
            ids = EC.encode_prompt(tok, text)
            with torch.no_grad():
                hg, ha, hh, hm, _ = hf_constrained(m8, ids, masker, args.n)
            cg, ca, ch, us, _ = run_c_g(exe, args.bin, args.tokenizer_bin, args.grammar_bin, ids, args.n, eos)
            n = min(len(hg), len(cg))
            mism = next((i for i in range(n) if hg[i] != cg[i]), -1)
            upto = n if mism < 0 else mism + 1
            masks_eq = ha[:upto] == ca[:upto] and hh[:upto] == ch[:upto]
            pred = tok.decode([t for t in hg if t != eos])
            c_pred = tok.decode([t for t in cg if t != eos])
            identical = hg == cg
            print(f"{'OK ' if identical and masks_eq else 'FARK'} {text!r:40.40} -> {pred[:70]}"
                  + ("" if identical else f"  | C: {c_pred[:70]}"))
            crow.append(dict(timestamp=stamp, schema=label, schema_sha=sha,
                             grammar_bin=os.path.basename(args.grammar_bin),
                             model=os.path.relpath(args.hf, ROOT).replace("\\", "/"), reference="qat_emb8",
                             c_model=os.path.basename(args.bin), prompt=text, n_prompt_tokens=len(ids),
                             n_gen_py=len(hg), n_gen_c=len(cg), identical=identical,
                             n_match=n if mism < 0 else mism, first_mismatch=mism,
                             hf_top2_margin_at_mismatch=f"{hm[mism]:.6g}" if mism >= 0 else "",
                             min_hf_top2_margin=f"{min(hm):.6g}", mask_steps_compared=upto,
                             mask_steps_equal=masks_eq, py_output=pred, c_output=c_pred,
                             py_schema_valid=S.validate_str(pred)[0], c_mask_us_per_token=f"{us:.2f}",
                             tokenizer_bytes_equal=tok_equal))
        append_rows(args.out_constrained, crow)
        n_id = sum(r["identical"] and r["mask_steps_equal"] for r in crow)
        print(f"\nkisitli: {n_id}/{len(crow)} prompt'ta token'lar ve maskeler ayni; tokenizer baytlari esit={tok_equal}")
        print(f"yazildi: {args.out_constrained}")


if __name__ == "__main__":
    main()
