#!/usr/bin/env python3
"""Ternary (v3) ESP portunun PC dogrulamasi + kart icin beklenen cikti.

1) Firmware'in kendi kaynagini (main/llm.c + main/constrained.c) PC'de test/host_ternary.c
   ile iki cekirdek varyantinda derler: tmac (ESP varsayilani) ve lut4.
2) 20 karsilastirma prompt'u (test setinin ilk 16'si + compare_ternary_c.GENERAL) PC'de HF
   tokenizer ile id'lere cevrilir; her biri icin PC referansi export/c_ref/runt.exe ile
   firmware kodu ayni argumanlarla calistirilir:
     plain   : -n N (EOS'ta durmadan), -l ile maske oncesi logit'ler
     grammar : -n N -s -e <im_end> -g grammar.bin  (GRAMMAR_ALLOWED / GRAMMAR_HASH dahil)
   Varyantlar: tmac (tampon dogrudan = kopyasiz yol), tmac_hybrid (seq_len ust siniri +
   katman sinirinda kismi kopya), lut4, 2 cekirdek varyantlari ve tmac_read_2c (ESP'nin
   gercek yolu: LoadOpts.read ile tam PSRAM kopyasi, seq 128, 2 cekirdek). stdout BAYT BAYT ve logit
   dosyalari BAYT BAYT karsilastirilir -> results/esp_ternary_pc_check.csv
3) Kart icin: models/ altina tokenizer, gramer ve prompt id dosyasini kopyalar (firmware
   bunlari imaja gomer) ve test/expected_ternary.txt'yi yazar (kartin her prompt icin
   plain + grammar, EOS'ta durarak urettigi token dizileri; runt.exe ciktisindan).

Kullanim (proje kokunden):
  python firmware/llm_p4/test/check_ternary_pc.py            # varsayilan: hat A 8k x 24
  python firmware/llm_p4/test/check_ternary_pc.py --bin checkpoints/export/QA_v8k_L20_t2.bin --hf checkpoints/qat/QA_v8k_L20/best
  # v4 (grup olcegi / int8 katmanlar) modelleri, kart dosyalarina dokunmadan:
  python firmware/llm_p4/test/check_ternary_pc.py --bin checkpoints/export/ptq_A2_v8k_L24_g128_v4.bin --no_board_files
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(FW))
EXE = ".exe" if os.name == "nt" else ""
W64 = "C:/Users/user/tools/w64devkit/bin"
GENERAL = [  # eval/compare_ternary_c.py GENERAL ile ayni
    "Set an alarm for 7 am",
    "Turn off the living room lights",
    "Start a 10 minute timer for the pasta",
    "What is the capital of France?",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_cc():
    cc = os.environ.get("CC")
    if cc:
        return cc
    p = os.path.join(W64, "gcc" + EXE)
    return p if os.path.exists(p) else "gcc"


def build_host(cc, kernel, out, cores=1, threads=1):
    src = [os.path.join(HERE, "host_ternary.c"), os.path.join(FW, "main/llm.c"), os.path.join(FW, "main/constrained.c")]
    # ESP ile ayni: -O2 -ffp-contract=off (FMA birlestirme yok), -ffast-math YOK
    cmd = [cc, "-O2", "-ffp-contract=off", "-std=gnu11", "-Wall", "-Wextra", f"-DLLM_TERNARY_KERNEL={kernel}",
           f"-DLLM_CORES={cores}", f"-DLLM_HOST_THREADS={threads}"] + (["-pthread"] if cores > 1 and threads else []) \
        + ["-o", out] + src + ["-lm"]
    env = dict(os.environ, PATH=os.path.dirname(cc) + os.pathsep + os.environ.get("PATH", "")) if os.path.isabs(cc) else None
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0 or r.stderr.strip():
        print(r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"derleme basarisiz: {' '.join(cmd)}")
    return r.stderr.strip()


def run(cmd):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    r = subprocess.run(cmd, capture_output=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} hata {r.returncode}: {r.stderr.decode(errors='replace')}")
    return r.stdout


def parse(stdout):
    d = {}
    for line in stdout.split(b"\n"):
        if b":" in line and line[:4] in (b"PROM", b"GEN_", b"GRAM"):
            k, v = line.split(b":", 1)
            d[k.decode()] = [int(x) for x in v.split()]
    return d


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QA4_v8k_L24_e16_t2.bin"))
    ap.add_argument("--hf", default=os.path.join(ROOT, "checkpoints/qat_v4/QA4_v8k_L24_e16/best"),
                    help="HF tokenizer klasoru (prompt id'leri icin)")
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192_v4/tokenizer.bin"))
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--test", default=os.path.join(ROOT, "data/commands/test_draft.jsonl"))
    ap.add_argument("--n_test", type=int, default=16)
    ap.add_argument("--n", type=int, default=48, help="uretilecek en fazla token")
    ap.add_argument("--seq_cap", type=int, default=128, help="hibrit varyant ve kart icin seq_len ust siniri")
    ap.add_argument("--runt", default=os.path.join(ROOT, "export/c_ref/runt" + EXE))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/esp_ternary_pc_check.csv"))
    ap.add_argument("--expected", default=os.path.join(HERE, "expected_ternary.txt"))
    ap.add_argument("--models_dir", default=os.path.join(FW, "models"))
    ap.add_argument("--tag", default="v8k", help="models/ altindaki dosya adlari: tok_<tag>.bin, prompts_<tag>.txt")
    ap.add_argument("--work_dir", default=os.path.join(HERE, "out"),
                    help="derlenen host programlari + gecici logit dosyalari (paralel kosularda ayri klasor)")
    ap.add_argument("--variants", default="", help="virgulle ayrilmis varyant adlari (bos: hepsi)")
    ap.add_argument("--no_board_files", action="store_true",
                    help="yalnizca PC karsilastirmasi: models/ ve expected dosyasina YAZMA (v4 varyant modelleri icin)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "eval"))
    from transformers import AutoTokenizer
    import eval_commands as EC

    tok = AutoTokenizer.from_pretrained(args.hf)
    eos = tok.convert_tokens_to_ids(EC.IM_END)
    with open(args.test, encoding="utf-8") as f:
        texts = [json.loads(l)["text"] for l in f if l.strip()][:args.n_test]
    texts += GENERAL
    prompts = [EC.encode_prompt(tok, t) for t in texts]
    print(f"{len(prompts)} prompt, uzunluk {min(map(len, prompts))}..{max(map(len, prompts))} token, eos={eos}")
    assert max(map(len, prompts)) + args.n - 1 <= args.seq_cap, "seq_cap kucuk: prompt + n sigmiyor"

    out_dir = args.work_dir
    os.makedirs(out_dir, exist_ok=True)
    cc = find_cc()
    hosts = {}
    warn = {}
    # 1 cekirdek; 2 cekirdek (ESP varsayilani, ikinci cekirdek = pthread); 2 cekirdek sirali emulasyon
    # (iki yari ayni is parcaciginda, once ust yari): satir bolmenin sonucu degistirmedigini gosterir.
    for name, k, cores, th in (("tmac", 1, 1, 1), ("lut4", 0, 1, 1), ("tmac_2c", 1, 2, 1), ("lut4_2c", 0, 2, 1),
                               ("tmac_2c_seq", 1, 2, 0), ("pie", 2, 1, 1), ("pie_2c", 2, 2, 1), ("pie_2c_seq", 2, 2, 0)):
        hosts[name] = os.path.join(out_dir, f"host_ternary_{name}{EXE}")
        warn[name] = build_host(cc, k, hosts[name], cores, th)
    # hibrit: katman sinirinda kismi kopya -> dosyanin yarisi kadar sinir
    hybrid_copy = os.path.getsize(args.bin) // 2
    variants = [("tmac", hosts["tmac"], []), ("tmac_hybrid", hosts["tmac"], ["-c", str(hybrid_copy), "-S", str(args.seq_cap)]),
                ("lut4", hosts["lut4"], []),
                ("tmac_2c", hosts["tmac_2c"], []),
                ("tmac_hybrid_2c", hosts["tmac_2c"], ["-c", str(hybrid_copy), "-S", str(args.seq_cap)]),
                ("lut4_2c", hosts["lut4_2c"], []),
                ("tmac_2c_seq", hosts["tmac_2c_seq"], []),
                # PIE cekirdegi (PC'de skaler referans; ESP'de PIE komutlari): ayni tamsayi, bit-bit ayni
                ("pie", hosts["pie"], []), ("pie_2c", hosts["pie_2c"], []), ("pie_2c_seq", hosts["pie_2c_seq"], []),
                ("pie_hybrid_2c", hosts["pie_2c"], ["-c", str(hybrid_copy), "-S", str(args.seq_cap)]),
                # calisma zamani gecisi (-K) ve PIE sinamasi basarisiz -> LUT4'e dusme (-F)
                ("tmac_to_pie_2c", hosts["tmac_2c"], ["-K", "2"]),
                ("pie_selftest_fail_2c", hosts["pie_2c"], ["-F", "1"]),
                # ESP'nin gercek yolu: esp_partition_read ile tam PSRAM kopyasi (okuyucu geri cagirmasi)
                ("tmac_read_2c", hosts["tmac_2c"], ["-R", "1", "-S", str(args.seq_cap)])]

    # sabit onek KV onbellegi: tum prompt'larin ortak basi; her kosuda once ayri bir prompt'la isinma
    pre_n = len(os.path.commonprefix(prompts))
    print(f"ortak onek: {pre_n} token")
    variants.append(("tmac_prefix_2c", hosts["tmac_2c"], None))   # vargs kosuda doldurulur (-P, -W)
    variants.append(("tmac_prefix_read_2c", hosts["tmac_2c"], None))
    variants.append(("lut4_prefix", hosts["lut4"], None))
    variants.append(("pie_prefix_2c", hosts["pie_2c"], None))
    variants.append(("pie_prefix_diverge_2c", hosts["pie_2c"], None))  # -V: onek icinde ayrilan isinma
    variants.append(("tmac_prefix_diverge", hosts["tmac"], None))

    if args.variants:
        keep = set(args.variants.split(","))
        variants = [v for v in variants if v[0] in keep]
    rows, expected_cases = [], []
    stamp = datetime.now().isoformat(timespec="seconds")
    lr, lh = os.path.join(out_dir, "logits_runt.bin"), os.path.join(out_dir, "logits_host.bin")
    for i, (text, ids) in enumerate(zip(texts, prompts)):
        sid = ",".join(map(str, ids))
        base = [args.bin, "-z", args.tokenizer_bin, "-i", sid, "-n", str(args.n)]
        modes = {"plain": [], "grammar": ["-s", "-e", str(eos), "-g", args.grammar_bin]}
        for mode, extra in modes.items():
            lg = ["-l", lr] if mode == "plain" else []
            ref = run([args.runt] + base + extra + lg)
            rp = parse(ref)
            gen = rp["GEN_IDS"]
            # kart EOS'ta durur: plain icin ilk eos'a kadar (dahil) kisalt
            dev = gen[:gen.index(eos) + 1] if (mode == "plain" and eos in gen) else gen
            expected_cases.append((i, mode, ids + dev))
            for vname, exe, vargs in variants:
                if vargs is None:
                    warm = ",".join(map(str, prompts[(i + 1) % len(prompts)]))
                    vargs = ["-P", str(pre_n), "-W", warm] if "diverge" not in vname else ["-P", str(pre_n), "-V", "5"] + (["-R", "1", "-S", str(args.seq_cap)] if "read" in vname else [])
                lgh = ["-l", lh] if mode == "plain" else []
                out = run([exe] + base + extra + vargs + lgh)
                hp = parse(out)
                n = min(len(gen), len(hp["GEN_IDS"]))
                mism = next((k for k in range(n) if gen[k] != hp["GEN_IDS"][k]), -1)
                if mism < 0 and len(gen) != len(hp["GEN_IDS"]):
                    mism = n
                logits_eq = ""
                if mode == "plain":
                    with open(lr, "rb") as a, open(lh, "rb") as b:
                        logits_eq = a.read() == b.read()
                ok = out == ref and logits_eq in ("", True)
                rows.append(dict(timestamp=stamp, model_bin=os.path.basename(args.bin), prompt_idx=i, prompt=text,
                                 mode=mode, variant=vname, n_prompt=len(ids), n_gen_runt=len(gen),
                                 n_gen_host=len(hp["GEN_IDS"]), first_mismatch=mism, stdout_identical=out == ref,
                                 logits_identical=logits_eq,
                                 grammar_masks_identical=(rp.get("GRAMMAR_HASH") == hp.get("GRAMMAR_HASH")
                                                          and rp.get("GRAMMAR_ALLOWED") == hp.get("GRAMMAR_ALLOWED"))
                                 if mode == "grammar" else "",
                                 host_args=" ".join(vargs)[:60], compiler=os.path.basename(cc),
                                 cflags="-O2 -ffp-contract=off", identical=ok))
                print(f"{'OK  ' if ok else 'FARK'} #{i:2d} {mode:7s} {vname:14s} gen={len(gen):2d} "
                      f"{text[:40]!r}" + ("" if ok else f" ilk fark {mism}"))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    for vname, _, _ in variants:
        rr = [r for r in rows if r["variant"] == vname]
        print(f"{vname:14s}: {sum(r['identical'] for r in rr)}/{len(rr)} bayt bayt ayni "
              f"(plain {sum(r['identical'] for r in rr if r['mode'] == 'plain')}/{len(texts)}, "
              f"grammar {sum(r['identical'] for r in rr if r['mode'] == 'grammar')}/{len(texts)})")
    print(f"yazildi: {args.out}")

    all_ok = all(r["identical"] for r in rows)
    if args.no_board_files:
        return 0 if all_ok else 1
    if not all_ok:  # kart dosyalari yalniz PC testi tamamen gecince yazilir (bozuk referans uretilmesin)
        print("UYARI: PC testi basarisiz; kart dosyalari (models/, beklenen dosya) YAZILMADI")
        return 1
    # --- kart icin dosyalar ---
    os.makedirs(args.models_dir, exist_ok=True)
    tok_name, gr_name, pr_name = f"tok_{args.tag}.bin", os.path.basename(args.grammar_bin), f"prompts_{args.tag}.txt"
    shutil.copyfile(args.tokenizer_bin, os.path.join(args.models_dir, tok_name))
    shutil.copyfile(args.grammar_bin, os.path.join(args.models_dir, gr_name))
    with open(os.path.join(args.models_dir, pr_name), "w", encoding="ascii", newline="\n") as f:
        for ids in prompts:
            f.write(",".join(map(str, ids)) + "\n")
    with open(args.expected, "w", encoding="utf-8", newline="\n") as f:
        f.write("# PC referansi: export/c_ref/runt.exe (greedy), kart ciktisi bununla karsilastirilir\n")
        f.write(f"# model={os.path.basename(args.bin)} sha256={sha256(args.bin)}\n")
        f.write(f"# tokenizer={os.path.basename(args.tokenizer_bin)} sha256={sha256(args.tokenizer_bin)}\n")
        f.write(f"# grammar={gr_name} sha256={sha256(args.grammar_bin)}\n")
        f.write(f"# prompts=models/{pr_name} ({len(prompts)} prompt) n={args.n} eos={eos} stop_eos=1 "
                f"modlar=plain,grammar seq_cap={args.seq_cap}\n")
        f.write(f"# uretim: python firmware/llm_p4/test/check_ternary_pc.py ({stamp})\n")
        for i, mode, seq in expected_cases:
            f.write(f"LLM_CASE: {i} {mode}\n")
            f.write("LLM_TOKENS: " + " ".join(map(str, seq)) + "\n")
    print(f"kart dosyalari: models/{tok_name}, models/{gr_name}, models/{pr_name}; beklenen: {args.expected}")
    all_ok = all(r["identical"] for r in rows)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
