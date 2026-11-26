#!/usr/bin/env python3
"""Interaktif (asistan) modun PC dogrulamasi -> results/esp_interactive_pc_check.csv

Firmware'in main/bpe_encode.c + main/assistant.c kodu test/host_assistant.c ile PC'de derlenir
(cJSON: IDF'in kendi components/json/cJSON/cJSON.c'si, kartla ayni kod).

1) tokenizer: test seti + egitim + dogrulama cumleleri + kenar durumlar (tirnak, ters bolu,
   Turkce, emoji, cok bosluk, kisaltmalar, cok uzun cumle). Cihazin kurdugu prompt id'leri
   HF tokenizer'in eval_commands.encode_prompt(temizlenmis cumle) ciktisiyla BIREBIR ayni mi?
   Kisaltilan cumlede: prompt <= seq_cap - max_new + 1 ve kisaltilmis metnin HF kodlamasi ayni mi.
2) e2e: birkac cumlede model + gramer (kartla ayni ayarlar: greedy, EOS'ta dur, n=48, seq 128).
   Uretilen id'ler PC referansi export/c_ref/runt.exe (HF id'leriyle) ile ayni mi; istek govdesi
   gecerli JSON mi ve protokole uyuyor mu: anahtarlar tam olarak source/text/json/stats,
   source == "esp32p4", text == temizlenmis cumle, json == modelin ham ciktisi (HF decode,
   strip), stats {n_tokens:int, ms:sayi, tok_s:sayi, cores:int}.
Ayrica models/bpe_<tag>.bin'i (cihaza gomulen merge tablosu) yeniden uretir.

Kullanim (proje kokunden): python firmware/llm_p4/test/check_interactive_pc.py
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(FW))
EXE = ".exe" if os.name == "nt" else ""
IDF = os.environ.get("IDF_PATH", "C:/Users/user/esp/esp-idf-v5.5.6")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "export"))
from check_ternary_pc import GENERAL, find_cc, run  # noqa: E402

EDGE = [
    "  Set   an alarm for 7 am  ",
    'Remind me to buy "milk" and eggs',
    "Set a timer called C:\\temp\\pasta for 5 min",
    "Işıkları kapat, yarın sabah 07:30'da uyandır",
    "turn on the lights 🙂 please",
    "What's the weather? I'll go out, we've got plans, they're late",
    "set\talarm\tfor 9",
    "Play song number 12345 at volume 80%",
    "Turn off the kitchen light and " + "also the hallway light and the bedroom lamp " * 12,
    "x" * 700,
]
E2E_EXTRA = [EDGE[1], EDGE[2], EDGE[3], EDGE[4], EDGE[8]]


def load_texts(path, limit=None):
    with open(path, encoding="utf-8") as f:
        out = [json.loads(l)["text"] for l in f if l.strip()]
    return out[:limit] if limit else out


def build(cc, out):
    m = os.path.join(FW, "main")
    cj = os.path.join(IDF, "components/json/cJSON")
    src = [os.path.join(HERE, "host_assistant.c")] + [os.path.join(m, f) for f in
                                                      ("bpe_encode.c", "assistant.c", "llm.c", "constrained.c")] \
        + [os.path.join(cj, "cJSON.c")]
    cmd = [cc, "-O2", "-ffp-contract=off", "-std=gnu11", "-Wall", "-Wextra", "-DLLM_TERNARY_KERNEL=1",
           "-DLLM_CORES=1", "-I", cj, "-o", out] + src + ["-lm"]
    env = dict(os.environ, PATH=os.path.dirname(cc) + os.pathsep + os.environ.get("PATH", "")) if os.path.isabs(cc) else None
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    # cJSON.c'nin kendi uyarilari bizim kodumuz degil; yalnizca bizim dosyalarimizdakileri say
    own = [l for l in r.stderr.splitlines() if ("warning" in l or "error" in l) and "cJSON.c" not in l]
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("derleme basarisiz")
    return own


def parse_cases(stdout):
    cases, cur = [], None
    for line in stdout.decode("utf-8").split("\n"):
        if line.startswith("REPLY_TEST:"):
            cur = None
        elif line.startswith("CASE:"):
            cur = {"idx": int(line[5:])}
            cases.append(cur)
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            cur[k] = v[1:] if v.startswith(" ") else v
    for c in cases:
        for k in ("PROMPT_IDS", "GEN_IDS"):
            if k in c:
                c[k] = [int(x) for x in c[k].split()]
    return cases


def check_body(body, clean, raw_json):
    try:
        b = json.loads(body)
    except Exception as e:  # noqa: BLE001
        return False, f"gecersiz JSON: {e}"
    if set(b) != {"source", "text", "json", "stats"}:
        return False, f"anahtarlar {sorted(b)}"
    if b["source"] != "esp32p4" or b["text"] != clean or b["json"] != raw_json:
        return False, "source/text/json degeri"
    s = b["stats"]
    if set(s) != {"n_tokens", "ms", "tok_s", "cores"}:
        return False, f"stats anahtarlari {sorted(s)}"
    num = (int, float)
    if not (type(s["n_tokens"]) is int and type(s["cores"]) is int and isinstance(s["ms"], num)
            and isinstance(s["tok_s"], num) and not isinstance(s["ms"], bool)):
        return False, "stats tipleri"
    return True, ""


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QA4_v8k_L24_e16_t2.bin"))
    ap.add_argument("--hf", default=os.path.join(ROOT, "checkpoints/qat_v4/QA4_v8k_L24_e16/best"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192_v4/tokenizer.bin"))
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--runt", default=os.path.join(ROOT, "export/c_ref/runt" + EXE))
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seq_cap", type=int, default=128)
    ap.add_argument("--n_e2e_test", type=int, default=6, help="e2e'de test setinden kac cumle")
    ap.add_argument("--tag", default="v8k")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/esp_interactive_pc_check.csv"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    import eval_commands as EC
    from export_bpe_merges import write_merges

    bpe = os.path.join(FW, "models", f"bpe_{args.tag}.bin")
    info = write_merges(args.hf, bpe)
    print(f"merge tablosu: {bpe} {info}")
    tok = AutoTokenizer.from_pretrained(args.hf)
    eos = tok.convert_tokens_to_ids(EC.IM_END)
    max_prompt = args.seq_cap - args.n + 1

    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    cc = find_cc()
    exe = os.path.join(out_dir, "host_assistant" + EXE)
    warns = build(cc, exe)
    print(f"derleme: {len(warns)} uyari (bizim dosyalar)" + ("".join("\n  " + w for w in warns)))

    groups = [("test", load_texts(os.path.join(ROOT, "data/commands/test_draft.jsonl"))),
              ("train", load_texts(os.path.join(ROOT, "data/commands/v2/train.jsonl"))),
              ("val", load_texts(os.path.join(ROOT, "data/commands/v2/val.jsonl"))),
              ("general", GENERAL), ("edge", EDGE)]
    texts = [(g, t) for g, ts in groups for t in ts]
    sent = os.path.join(out_dir, "assistant_sentences.txt")
    with open(sent, "w", encoding="utf-8", newline="\n") as f:
        for _, t in texts:
            assert "\n" not in t
            f.write(t + "\n")
    out1 = run([exe, "-b", bpe, "-f", sent, "-n", str(args.n), "-S", str(args.seq_cap)])
    cases = parse_cases(out1)
    assert len(cases) == len(texts), (len(cases), len(texts))

    stamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for (grp, text), c in zip(texts, cases):
        clean = c["CLEAN_TEXT"]
        hf = EC.encode_prompt(tok, clean)
        trunc = c["TRUNC"] == "1"
        ok = c["PROMPT_IDS"] == hf and len(hf) <= max_prompt
        rows.append(dict(timestamp=stamp, check="tokenizer", group=grp, idx=c["idx"], text=text[:80],
                         clean_text=clean[:80], truncated=trunc, n_prompt=len(c["PROMPT_IDS"]), n_prompt_hf=len(hf),
                         max_prompt=max_prompt, ids_match_hf=c["PROMPT_IDS"] == hf, gen_match_runt="",
                         body_valid="", note="", ok=ok))
    tk = [r for r in rows if r["check"] == "tokenizer"]
    for grp, _ in groups:
        rr = [r for r in tk if r["group"] == grp]
        print(f"tokenizer {grp:8s}: {sum(r['ok'] for r in rr)}/{len(rr)} HF ile birebir "
              f"(kisaltilan {sum(r['truncated'] for r in rr)})")
    for r in tk:
        if not r["ok"]:
            print(f"  FARK #{r['idx']} {r['group']} {r['text']!r}")

    # --- e2e: model + gramer ---
    e2e = load_texts(os.path.join(ROOT, "data/commands/test_draft.jsonl"), args.n_e2e_test) + GENERAL + E2E_EXTRA
    sent2 = os.path.join(out_dir, "assistant_e2e.txt")
    with open(sent2, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(t + "\n" for t in e2e))
    cases2 = parse_cases(run([exe, "-b", bpe, "-f", sent2, "-z", args.tokenizer_bin, "-m", args.bin,
                              "-g", args.grammar_bin, "-n", str(args.n), "-S", str(args.seq_cap), "-e", str(eos),
                              "-P", "1"]))  # firmware gibi sabit onek KV onbellegi acik
    for i, (text, c) in enumerate(zip(e2e, cases2)):
        clean = c["CLEAN_TEXT"]
        hf = EC.encode_prompt(tok, clean)
        ref = run([args.runt, args.bin, "-z", args.tokenizer_bin, "-i", ",".join(map(str, hf)), "-n", str(args.n),
                   "-s", "-e", str(eos), "-g", args.grammar_bin])
        ref_gen = next([int(x) for x in l.split(b":", 1)[1].split()] for l in ref.split(b"\n") if l.startswith(b"GEN_IDS:"))
        gen_ok = c.get("GEN_IDS") == ref_gen
        raw = tok.decode([t for t in ref_gen if t != eos], skip_special_tokens=False).strip()
        body_ok, note = check_body(c.get("BODY", ""), clean, raw)
        if c.get("JSON") != raw:
            body_ok, note = False, (note + " JSON satiri HF decode'dan farkli").strip()
        try:
            json.loads(c.get("JSON", ""))
            jv = True
        except Exception:  # noqa: BLE001
            jv = False
        ok = gen_ok and body_ok and c["PROMPT_IDS"] == hf
        rows.append(dict(timestamp=stamp, check="e2e", group="e2e", idx=i, text=text[:80], clean_text=clean[:80],
                         truncated=c["TRUNC"] == "1", n_prompt=len(c["PROMPT_IDS"]), n_prompt_hf=len(hf),
                         max_prompt=max_prompt, ids_match_hf=c["PROMPT_IDS"] == hf, gen_match_runt=gen_ok,
                         body_valid=body_ok, note=(note + ("" if jv else " model ciktisi gecerli JSON degil")).strip(),
                         ok=ok))
        print(f"{'OK  ' if ok else 'FARK'} e2e #{i:2d} {clean[:44]!r:48s} -> {c.get('JSON', '')[:70]}")
        if i == 0:
            print(f"  ornek govde: {c.get('BODY')}")
    # sunucu yaniti cozumleyicisi (asst_parse_reply) oz-testi
    rep = [l for l in out1.decode("utf-8").split("\n") if l.startswith("REPLY_TEST:")]
    rep_ok = rep == ["REPLY_TEST: 0 Alarm kuruldu ç", "REPLY_TEST: -1 "]
    rows.append(dict(timestamp=stamp, check="reply_parse", group="reply", idx=0, text="{reply:...} / not json",
                     clean_text="", truncated="", n_prompt="", n_prompt_hf="", max_prompt="", ids_match_hf="",
                     gen_match_runt="", body_valid="", note=" | ".join(rep), ok=rep_ok))
    print(f"reply cozumleyici: {'OK' if rep_ok else 'FARK'} {rep}")

    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    ee = [r for r in rows if r["check"] == "e2e"]
    print(f"tokenizer: {sum(r['ok'] for r in tk)}/{len(tk)}; e2e: {sum(r['ok'] for r in ee)}/{len(ee)} "
          f"(gen==runt {sum(r['gen_match_runt'] for r in ee)}, govde protokole uygun {sum(r['body_valid'] for r in ee)})")
    print(f"yazildi: {args.out}")
    return 0 if all(r["ok"] for r in rows) and not warns else 1


if __name__ == "__main__":
    sys.exit(main())
