"""Python ve C kısıtlı çözümlemesinin aynı olduğunu gösterir.

Her prompt için:
  * HF modeli (CPU, fp32, eager) + Python maskesi (eval/constrained.py), greedy
  * C v0 fp32 (export/c_ref/run.exe) + C maskesi (constrained.c, -g grammar.bin), greedy
Aynı token id'leri (eval_commands.encode_prompt ile) iki tarafa verilir; ikisi de
<|im_end|>'te durur. Ölçülenler (results/constrained_check.csv):
  identical          : üretilen token dizileri birebir aynı
  n_match/first_mismatch, hf_top2_margin_at_mismatch (maskeli logit'lerde)
  mask_steps_equal   : ortak önek boyunca her adımda izinli token SAYISI ve
                       izinli id kümesinin FNV-1a hash'i iki tarafta aynı
  py_schema_valid    : Python çıktısı şemaya uyuyor mu
  c_mask_us_per_token: C'de token başına maske süresi (tüm vocab taranır)
  py_mask_ms_uncached / py_mask_ms_cached: Python maske süresi (önbelleksiz ilk
                       hesap / önbellekten)
Ayrıca tokenizer.bin'deki token baytları ile Python'un kullandığı baytlar
karşılaştırılır (tokenizer_bytes_equal).

Kullanım:
  python eval/compare_constrained_c.py --schema git:3ade1cc \
      --hf checkpoints/sft/smol135 --v0 checkpoints/export/sft135_v0.bin
"""
import argparse
import csv
import json
import os
import struct
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from constrained import Grammar, TokenMasker, build_grammar, load_schema, mask_hash, token_bytes_for  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""
EXTRA = [  # SFT modellerinin şema dışı çıktı ürettiği cümleler + birkaç zor durum
    "Kill the garage lights",
    "Turn the basement lights way up",
    "Put on some taylor swift",
    "What's the weather like this weekend?",
    "Remind me to email Sarah at 4:30 pm",
    "Set an alarm for tomorrow",
    "Turn on the tv",
    "Set the bedroom to 21.5 degrees",
]


def read_tokenizer_bin(path, vocab):
    with open(path, "rb") as f:
        data = f.read()
    o, out = 4, []
    for _ in range(vocab):
        _, n = struct.unpack_from("<fi", data, o)
        o += 8
        out.append(data[o:o + n])
        o += n
    return out


def hf_constrained(model, ids, masker, n):
    import torch
    out = model(input_ids=torch.tensor([ids]), use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1].float()
    s, gen, allowed, hashes, margins = masker.g.start, [], [], [], []
    t_unc = t_c = 0.0
    n_unc = n_c = 0
    for _ in range(n):
        hit = s in masker.cache
        t0 = time.perf_counter()
        mk = masker.mask(s)
        dt = time.perf_counter() - t0
        if hit:
            t_c += dt; n_c += 1
        else:
            t_unc += dt; n_unc += 1
        allowed.append(int(mk.sum()))
        hashes.append(mask_hash(mk))
        lg = logits.numpy().copy()
        lg[~mk[:len(lg)]] = -np.inf
        nxt = int(np.argmax(lg))
        top2 = np.sort(lg)[-2:]
        margins.append(float(top2[1] - top2[0]))
        gen.append(nxt)
        if nxt == masker.eos:
            break
        s = masker.advance(s, nxt)
        out = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1].float()
    return gen, allowed, hashes, margins, (t_unc, n_unc, t_c, n_c)


def run_c(exe, model_bin, tok_bin, grammar_bin, ids, n, eos):
    cmd = [exe, model_bin, "-z", tok_bin, "-i", ",".join(map(str, ids)), "-n", str(n), "-s",
           "-e", str(eos), "-g", grammar_bin]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace"))
    lines = {l.split(b":", 1)[0]: l.split(b":", 1)[1] for l in r.stdout.split(b"\n")
             if l[:4] in (b"GEN_", b"GRAM")}
    gen = [int(x) for x in lines[b"GEN_IDS"].split()]
    allowed = [int(x) for x in lines[b"GRAMMAR_ALLOWED"].split()]
    hashes = [int(x) for x in lines[b"GRAMMAR_HASH"].split()]
    err = r.stderr.decode(errors="replace")
    us = float(err.split("us/token")[0].rsplit(",", 1)[1])
    return gen, allowed, hashes, us, err


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="")
    ap.add_argument("--hf", default=os.path.join(ROOT, "checkpoints/sft/smol135"))
    ap.add_argument("--v0", default=os.path.join(ROOT, "checkpoints/export/sft135_v0.bin"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/tokenizer.bin"))
    ap.add_argument("--grammar_bin", default="", help="varsayılan: checkpoints/constrained/grammar_<sha>.bin")
    ap.add_argument("--c_dir", default=os.path.join(ROOT, "export/c_ref"))
    ap.add_argument("--test", default=os.path.join(ROOT, "checkpoints/constrained/test_draft_v1.1_snapshot.jsonl"))
    ap.add_argument("--n_test", type=int, default=16, help="test setinden ilk N cümle (+ EXTRA)")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/constrained_check.csv"))
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    S, label, sha = load_schema(args.schema)
    sys.modules["schema"] = S
    import eval_commands as EC

    g = build_grammar(S, label, sha)
    gpath = args.grammar_bin or os.path.join(ROOT, f"checkpoints/constrained/grammar_{sha}.bin")
    g.save(gpath)
    g = Grammar.load(gpath)                        # iki taraf da AYNI dosyadan
    tok = AutoTokenizer.from_pretrained(args.hf)
    model = AutoModelForCausalLM.from_pretrained(args.hf, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    V = model.config.vocab_size
    tb = token_bytes_for(tok, V)
    tb_c = read_tokenizer_bin(args.tokenizer_bin, V)
    tok_equal = tb == tb_c
    eos = tok.convert_tokens_to_ids(EC.IM_END)
    masker = TokenMasker(g, tb, eos)
    print(f"şema {label} sha={sha} | gramer {g.n_states} durum -> {gpath}")
    print(f"tokenizer.bin baytları == Python baytları: {tok_equal}")

    with open(args.test, encoding="utf-8") as f:
        texts = [json.loads(l)["text"] for l in f if l.strip()][:args.n_test]
    texts += EXTRA
    exe = os.path.join(args.c_dir, "run" + EXE)
    rows, stamp = [], datetime.now().isoformat(timespec="seconds")
    tot = [0.0, 0, 0.0, 0]
    for text in texts:
        ids = EC.encode_prompt(tok, text)
        with torch.no_grad():
            hg, ha, hh, hm, tm = hf_constrained(model, ids, masker, args.n)
        for i in range(4):
            tot[i] += tm[i]
        cg, ca, ch, us, _ = run_c(exe, args.v0, args.tokenizer_bin, gpath, ids, args.n, eos)
        n = min(len(hg), len(cg))
        mism = next((i for i in range(n) if hg[i] != cg[i]), -1)
        identical = hg == cg
        upto = n if mism < 0 else mism + 1
        masks_eq = ha[:upto] == ca[:upto] and hh[:upto] == ch[:upto]
        pred = tok.decode([t for t in hg if t != eos])
        c_pred = tok.decode([t for t in cg if t != eos])
        sv = S.validate_str(pred)[0]
        print(f"{'OK ' if identical and masks_eq else 'FARK'} {text!r:45.45} -> {pred}"
              + ("" if identical else f"  | C: {c_pred}"))
        rows.append(dict(timestamp=stamp, schema=label, schema_sha=sha, model=args.hf,
                         c_model=os.path.basename(args.v0), prompt=text, n_prompt_tokens=len(ids),
                         n_gen_py=len(hg), n_gen_c=len(cg), identical=identical,
                         n_match=n if mism < 0 else mism, first_mismatch=mism,
                         hf_top2_margin_at_mismatch=f"{hm[mism]:.6g}" if mism >= 0 else "",
                         min_hf_top2_margin=f"{min(hm):.6g}",
                         mask_steps_compared=upto, mask_steps_equal=masks_eq,
                         py_output=pred, c_output=c_pred, py_schema_valid=sv,
                         c_mask_us_per_token=f"{us:.2f}", tokenizer_bytes_equal=tok_equal))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_id = sum(r["identical"] and r["mask_steps_equal"] for r in rows)
    c_us = [float(r["c_mask_us_per_token"]) for r in rows]
    print(f"\n{n_id}/{len(rows)} prompt'ta token'lar ve maskeler aynı")
    print(f"C maske: ort {np.mean(c_us):.1f} us/token (prompt ortalamaları min {min(c_us):.1f}, max {max(c_us):.1f})")
    if tot[1]:
        print(f"Python maske: önbelleksiz {1000 * tot[0] / tot[1]:.2f} ms/hesap ({tot[1]} durum), "
              f"önbellekten {1000 * tot[2] / max(tot[3], 1):.4f} ms ({tot[3]} adım)")
    print(f"yazıldı: {args.out}")


if __name__ == "__main__":
    main()
