"""Kartta çalışan .bin'in görev doğruluğu: PC C motoru (export/c_ref/runt.exe) ile.

runt.exe, ESP32-P4 firmware'iyle token düzeyinde birebir aynı çıktıyı verir (results/esp_compare.csv:
hat A 40/40, hat B 12/12; firmware/llm_p4/test/check_ternary_pc.py). Bu yüzden runt.exe ile ölçülen
doğruluk, kartta çalışan int8 gömmeli .bin'in doğruluğudur (HF fp32 gömme ölçümü DEĞİL).

Prompt kurulumu, <|im_end|>'de kesme, metne çevirme ve skorlama eval/eval_commands.py ile aynıdır
(encode_prompt, score_one, aggregate). Greedy; -s -e <im_end> ile EOS'ta durur; gramer kipinde
-g grammar.bin (kartla aynı bayt-DFA maskesi).

Kullanım (proje kökünden):
  python eval/c_task_eval.py                       # final hat A .bin, test_draft + test_v3, plain + grammar
  python eval/c_task_eval.py --tests test_v3 --modes grammar

Çıktı: results/c_task_eval.csv (özet) + results/preds/c_task_eval_<tag>.jsonl (örnek başına).
n_over_card: prompt + üretilen token > kartın seq_len üst sınırı (128) olan örnek sayısı
(bu örneklerde kart çıktısı kesilebilirdi; ölçüm bilgisi olarak yazılır).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
EXE = ".exe" if os.name == "nt" else ""
FIELDS = ["timestamp", "tag", "model_bin", "model_sha256", "grammar_bin", "mode", "test", "n", "json_valid",
          "schema_valid", "exact_match", "intent_acc", "slot_f1", "slot_p", "slot_r", "max_new_tokens",
          "card_seq_cap", "n_over_card", "seconds"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_c(exe, model_bin, tok_bin, ids, n, eos, grammar=None):
    cmd = [exe, model_bin, "-z", tok_bin, "-i", ",".join(map(str, ids)), "-n", str(n), "-s", "-e", str(eos)]
    if grammar:
        cmd += ["-g", grammar]
    r = subprocess.run(cmd, capture_output=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    if r.returncode != 0:
        raise RuntimeError(f"runt hata {r.returncode}: {r.stderr.decode(errors='replace')}")
    for line in r.stdout.split(b"\n"):
        if line.startswith(b"GEN_IDS:"):
            return [int(x) for x in line.split(b":", 1)[1].split()]
    raise RuntimeError("runt çıktısında GEN_IDS yok")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QA4_v8k_L24_e16_t2.bin"))
    ap.add_argument("--hf", default=os.path.join(ROOT, "checkpoints/qat_v4/QA4_v8k_L24_e16/best"),
                    help="HF tokenizer klasörü (prompt id'leri ve metne çevirme)")
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192_v4/tokenizer.bin"),
                    help="runt.exe'nin istediği llama2c tokenizer (kartla aynı)")
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--tests", default="test_draft,test_v3")
    ap.add_argument("--modes", default="plain,grammar")
    ap.add_argument("--n", type=int, default=64, help="max_new_tokens (eval_commands ile aynı: 64)")
    ap.add_argument("--card_seq_cap", type=int, default=128)
    ap.add_argument("--runt", default=os.path.join(ROOT, "export/c_ref/runt" + EXE))
    ap.add_argument("--tag", default="QA4_v8k_L24_e16_t2")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/c_task_eval.csv"))
    ap.add_argument("--limit", type=int, default=0, help="duman testi için ilk N örnek (0 = hepsi)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    import eval_commands as EC

    tok = AutoTokenizer.from_pretrained(a.hf)
    eos = tok.convert_tokens_to_ids(EC.IM_END)
    msha = sha256(a.bin)
    os.makedirs(os.path.join(ROOT, "results/preds"), exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    for test in a.tests.split(","):
        with open(os.path.join(ROOT, "data/commands", f"{test}.jsonl"), encoding="utf-8") as f:
            ex = [json.loads(l) for l in f if l.strip()]
        if a.limit:
            ex = ex[:a.limit]
        for mode in a.modes.split(","):
            t0 = time.time()
            rows, over = [], 0
            pred_path = os.path.join(ROOT, "results/preds", f"c_task_eval_{a.tag}_{test}_{mode}.jsonl")
            with open(pred_path, "w", encoding="utf-8") as pf:
                for e in ex:
                    ids = EC.encode_prompt(tok, e["text"])
                    gen = run_c(a.runt, a.bin, a.tokenizer_bin, ids, a.n, eos, a.grammar_bin if mode == "grammar" else None)
                    if len(ids) + len(gen) > a.card_seq_cap:
                        over += 1
                    out = gen[:gen.index(eos)] if eos in gen else gen
                    pred = tok.decode(out, skip_special_tokens=False).strip()
                    s = EC.score_one(pred, e["json"])
                    rows.append(s)
                    pf.write(json.dumps({"text": e["text"], "gold": e["json"], "pred": pred, "n_prompt": len(ids),
                                         "n_gen": len(gen), "exact_match": s["exact_match"],
                                         "schema_valid": s["schema_valid"]}, ensure_ascii=False) + "\n")
            ag = EC.aggregate(rows)
            r = dict(timestamp=stamp, tag=a.tag, model_bin=os.path.relpath(a.bin, ROOT).replace("\\", "/"),
                     model_sha256=msha, grammar_bin=os.path.basename(a.grammar_bin) if mode == "grammar" else "",
                     mode=mode, test=test, max_new_tokens=a.n, card_seq_cap=a.card_seq_cap, n_over_card=over,
                     seconds=round(time.time() - t0, 1), **ag)
            if not a.limit:
                EC.append_csv(a.out, FIELDS, [{k: EC.fmt(v) for k, v in r.items()}])
            print(f"{test:10s} {mode:7s} n={ag['n']} EM={ag['exact_match']:.4f} json={ag['json_valid']:.4f} "
                  f"schema={ag['schema_valid']:.4f} intent={ag['intent_acc']:.4f} "
                  f"slotF1={ag['slot_f1'] if ag['slot_f1'] == '' else round(ag['slot_f1'], 4)} over128={over} "
                  f"({r['seconds']} s){' [duman, CSV yazılmadı]' if a.limit else ''}")


if __name__ == "__main__":
    main()
