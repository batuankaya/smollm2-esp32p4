"""Ana karşılaştırma tablosu: mevcut results/*.csv dosyalarını okuyup hat A ve hat B tablolarını üretir.

Hiçbir ölçüm yapmaz, hiçbir rakam elle yazılmaz: her hücre bir CSV satırından gelir ve
kaynağı (dosya + tag) `kaynak` sütununda tutulur. CSV'de karşılığı olmayan hücre "ölçülmedi" kalır;
yeni ölçümler CSV'lere eklenince scripti yeniden çalıştırmak yeterli.

Çıktılar: results/main_table_A.csv, results/main_table_B.csv, results/main_table.md
Kullanım: python eval/main_table.py
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

MISSING = "ölçülmedi"
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

AMBIG = []   # belirsiz eşleşmeler / varsayımlar (md'de ve stdout'ta listelenir)


def note(msg):
    if msg not in AMBIG:
        AMBIG.append(msg)


def rd(name, required=True):
    """results/ altından CSV oku; yoksa None (paralel ajanların henüz yazmadığı dosyalar için)."""
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        if required:
            raise FileNotFoundError(p)
        return None
    df = pd.read_csv(p)
    df["_file"] = name
    return df


def norm_model(path):
    """Model yolunu karşılaştırma anahtarına çevirir: 'checkpoints/' sonrası, '/best' yok, küçük harf."""
    p = str(path).replace("\\", "/")
    if "checkpoints/" in p:
        p = p.split("checkpoints/", 1)[1]
    p = re.sub(r"/best/?$", "", p)
    p = re.sub(r"^qat_v\d+/", "qat/", p.lower())   # qat/ ve qat_v4/ klasör farkı aynı model sayılır
    return p


def last(df, **conds):
    """Koşulları sağlayan SON satır (aynı tag birden fazla kez yazılmışsa en yenisi); yoksa None."""
    if df is None:
        return None
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        if k.endswith("__contains"):
            m &= df[k[:-10]].astype(str).str.contains(v, regex=False)
        else:
            m &= df[k] == v
    sub = df[m]
    return None if len(sub) == 0 else sub.iloc[-1]


def f(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return MISSING
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}f}"


class Row(dict):
    """Tablo satırı + hücre kaynakları."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.src = []

    def put(self, col, val, src=None, nd=4):
        self[col] = f(val, nd) if not isinstance(val, str) else val
        if src and self[col] != MISSING:
            self.src.append(f"{col}<-{src}")

    def finish(self):
        self["kaynak"] = " | ".join(self.src) if self.src else "-"
        return self


# --------------------------------------------------------------------------- veri yükleme
te_old = rd("task_eval.csv")
te_v4 = rd("v4_colab/lineA_v4_task_eval_v4.csv")
TE = pd.concat([te_old, te_v4], ignore_index=True)
v4sum = rd("v4_colab/lineA_v4_v4_summary.csv")
qat = rd("qat.csv")
tsize = rd("ternary_size.csv")
tspeed = rd("ternary_c_speed.csv")
mem = rd("memory_budget.csv")
pbd = rd("param_breakdown.csv")
esp = rd("esp_compare.csv")
ptq_bits = rd("ptq_bits.csv", required=False)
e2e = rd("e2e_latency.csv", required=False)
b1024 = rd("lineB_bpb_ctx1024.csv", required=False)
cte = rd("c_task_eval.csv", required=False)

BPB2048 = pd.concat([rd(n) for n in ["baseline.csv", "pruning_bpb.csv", "distill_bpb.csv", "qat_bpb.csv"]],
                    ignore_index=True)
BPB2048["key"] = BPB2048["model"].map(norm_model)
if b1024 is not None:
    b1024["key"] = b1024["model"].map(norm_model)


def layers_of(tag, model):
    """Katman sayısı: param_breakdown (orijinaller) ya da tag'deki _L<n>; tag'de yoksa 30 (SmolLM2-135M)."""
    if "360M" in str(model):
        return int(pbd[pbd.model == "SmolLM2-360M-Instruct"].module.str.extract(r"layers\.(\d+)\.")[0].nunique())
    m = re.search(r"_L(\d+)", str(tag))
    return int(m.group(1)) if m else 30


# (vocab, katman) -> parametre sayısı (bpb CSV'lerinden; aynı mimari aynı sayı)
PARAMS = {}
for _, r in BPB2048.iterrows():
    if "360M" in str(r.model):
        continue
    PARAMS.setdefault((int(r.vocab_size), layers_of(r.tag, r.model)), (int(r.n_params), f"{r._file}:{r.tag}"))


def params(vocab, layers, row, col="parametre"):
    if "360M" in str(row.get("model/yol", "")):
        r = last(BPB2048, key="huggingfacetb/smollm2-360m-instruct")
        row.put(col, int(r.n_params), f"{r._file}:{r.tag}[{r.model}]")
        return
    p = PARAMS.get((vocab, layers))
    if p:
        row.put(col, p[0], f"{p[1]} (aynı vocab×katman)")
    else:
        row.put(col, MISSING)


def fp16_size(vocab, layers, row):
    r = last(mem, vocab=vocab, n_layers=layers, format="fp16")
    if r is None:
        row.put("boyut_MiB", MISSING)
    else:
        row.put("boyut_MiB", float(r.total_MB), f"memory_budget.csv:fp16 {vocab}x{layers} (teorik, fp16)", 1)


def t2_size(vocab, layers, row):
    r = last(tsize, vocab=vocab, n_layers=layers)
    if r is None:
        row.put("boyut_MiB", MISSING)
    else:
        row.put("boyut_MiB", float(r.file_t2_MiB), f"ternary_size.csv:{vocab}x{layers} file_t2_MiB (v3 .bin boyutu)", 2)


def ptq_shape(name):
    """ptq_bits.csv 'name' sütunundan (vocab, katman): ör. A2_v8k_L24 -> (8192, 24)."""
    m = re.search(r"v(\d+)k_L(\d+)", str(name))
    return (int(m.group(1)) * 1024, int(m.group(2))) if m else ("?", "?")


def t2_fp32emb_bytes(vocab, layers):
    """Ternary gövde + fp32 gömme: file_t2 - emb_int8 + vocab*dim*4 (dim = (emb_int8 - 4*vocab)/vocab; int8 gömme satır ölçekli)."""
    r = last(tsize, vocab=vocab, n_layers=layers)
    dim = (int(r.emb_int8) - 4 * vocab) // vocab
    size = int(r.file_t2) - int(r.emb_int8) + vocab * dim * 4
    return size, (f"ternary_size.csv:{vocab}x{layers} file_t2 - emb_int8 + fp32 gömme ({vocab}×{dim}×4) "
                  f"(teorik; ptq_bits.csv embed=fp32)")


def ptq_size(cfg, vocab, layers, row):
    if cfg.startswith("t_row"):   # ptq_bits.csv: embed=fp32 -> v3 .bin (int8 gömme) boyutu + gömme farkı
        size, src = t2_fp32emb_bytes(vocab, layers)
        row.put("boyut_MiB", size / 2**20, src, 2)
        return
    fmt = "int8" if cfg.startswith("int8") else "int4"
    r = last(mem, vocab=vocab, n_layers=layers, format=fmt)
    if r is None:
        row.put("boyut_MiB", MISSING)
    else:
        row.put("boyut_MiB", float(r.total_MB), f"memory_budget.csv:{fmt} {vocab}x{layers} (teorik)", 1)


PC_NOTE = ("PC_tok_s: ternary_c_speed.csv'de o satırın kendi .bin'i için en son ölçüm (runt, 1 thread, n_gen=64, EOS'ta "
           "durmadan). Şekil eşleşmesi kullanılmaz: aynı şekilli farklı .bin'ler bile farklı hız verebilir (ör. 8k×20 "
           "ptq_A2_v8k_L20_row_t2.bin ve QA_v8k_L20_t2.bin; fark tekrar sapması düzeyinde). Kendi .bin'i olmayan satır 'ölçülmedi'. runt.exe 2026-12-03'te "
           "yeniden derlendiği için bu tarihten önceki ölçümler filtrelenir; 1 thread ve n_gen=64 dışındaki satırlar da alınmaz (en yeni zaman damgası).")


def pc_speed(vocab, layers, row, fmt="v3_ternary", program="runt", exact_bin=None, col="PC_tok_s"):
    """ternary_c_speed.csv: yalnız exact_bin (o satırın kendi .bin'i); 1 thread, n_gen=64, 2026-12-03 sonrası, en yeni zaman damgası."""
    sub = tspeed[(tspeed.format == fmt) & (tspeed.program == program) & (tspeed.threads.astype(int) == 1)
                 & (tspeed.n_gen.astype(int) == 64) & (tspeed.timestamp.astype(str) >= "2026-12-03")]
    sub = sub.sort_values("timestamp")
    vk = f"v{vocab // 1024}k"
    cand = sub[sub.model_bin.str.contains(f"{vk}_L{layers}_", regex=False)]
    cand = cand[cand.model_bin == exact_bin] if exact_bin else cand.iloc[0:0]
    if len(cand) == 0:
        row.put(col, MISSING)
        return None
    r = cand.iloc[-1]
    row.put(col, float(r.tok_s_median), f"ternary_c_speed.csv:{r.model_bin} ({r.program}, {r.threads} thread)", 2)
    return r


# ESP kartı: log -> hat eşlemesi doğrudan firmware/llm_p4/test/out/serial_*.log içindeki
# "gomulu tokenizer:" satırından (esp_compare*.log yalnız yedek); gramerli koşu indeksleri LLM_CASE satırlarından
SERIAL_DIR = os.path.join(RES, "..", "firmware", "llm_p4", "test", "out")


def _log_info(txt):
    tok = re.search(r"gomulu tokenizer: (\S+)", txt)
    if not tok:
        return None
    modes = re.findall(r"LLM_CASE: \d+ (\w+)", txt)
    gram = [i for i, m in enumerate(modes) if m == "grammar"]
    return ("B" if "lineB" in tok.group(1) else "A"), tok.group(1), gram


def esp_logs():
    out = {}
    if os.path.isdir(SERIAL_DIR):
        for fn in sorted(os.listdir(SERIAL_DIR)):
            if fn.startswith("serial_") and fn.endswith(".log"):
                info = _log_info(open(os.path.join(SERIAL_DIR, fn), encoding="utf-8", errors="replace").read())
                if info:
                    out[fn] = (info[0], f"test/out/{fn}", info[1], info[2])
    for fn in sorted(os.listdir(RES)):   # yedek: serial log'u silinmişse eski esp_compare*.log
        if not (fn.startswith("esp_compare") and fn.endswith(".log")):
            continue
        txt = open(os.path.join(RES, fn), encoding="utf-8", errors="replace").read()
        cap = re.findall(r"log: .*?(serial_\d+_\d+\.log)", txt)
        info = _log_info(txt)
        if cap and info and cap[-1] not in out:
            out[cap[-1]] = (info[0], fn, info[1], info[2])
    return out


ESPLOG = esp_logs()


# Kart koşusu -> model eşlemesi: results/esp_run_models.csv (seri log token'larının PC referanslarıyla
# karşılaştırılmasından; esp_compare.csv model adı tutmaz). grammar_runs: 'odd' = tek indeksli koşular gramerli
# (LLM_CASE sırası plain, grammar, ...), 'none' = gramersiz suite. Böylece temiz klonda seri loglar gerekmez.
RUNMAP = {r.log: r for r in rd("esp_run_models.csv").itertuples()}


def esp_run(model_bin):
    """Bu .bin'in tüm koşuları eşleşen en yeni kart koşusu."""
    best = None
    for lg, g in esp.groupby("log"):
        m = RUNMAP.get(lg)
        if m is None or m.model_bin != model_bin:
            continue
        if not g.match.astype(str).str.lower().eq("true").all():
            continue
        t = g.timestamp_utc.max()
        if best is None or t > best[0]:
            best = (t, lg, g, m)
    return best


def card_cells(row, model_bin, mode):
    """mode: 'grammar' ya da 'plain'. tok/s ve kart=PC aynı alt kümeden (aynı payda)."""
    b = esp_run(model_bin)
    if b is None:
        row.put("kart_tok_s", MISSING)
        row.put("kart=PC", MISSING)
        return
    _, lg, g, m = b
    ok = g.match.astype(str).str.lower().eq("true")
    gram = (g.run % 2 == 1) if m.grammar_runs == "odd" else (g.run < 0)
    sel = gram if mode == "grammar" else ~gram
    if sel.sum() == 0:
        row.put("kart_tok_s", MISSING)
        row.put("kart=PC", MISSING)
        return
    what = ("gramerli" if mode == "grammar" else "gramersiz") + ("" if m.grammar_runs == "odd" else ", tümü")
    src = f"esp_compare.csv:{lg} {int(sel.sum())} koşu ({what}); model {model_bin} (esp_run_models.csv)"
    row.put("kart_tok_s", float(g[sel].tok_per_s.median()), src + " medyan", 3)
    row.put("kart=PC", f"{int(ok[sel].sum())}/{int(sel.sum())}", src + " match sütunu")


ON_CARD_ROW = "kart satırında"   # HF aşaması; aynı .bin'in kart ölçümü ayrı kart satırında


def c_quality(row, model_bin, mode):
    """Kart satırı kalitesi: results/c_task_eval.csv (runt.exe = kartla token düzeyinde aynı motor)."""
    for test, cols in [("test_draft", ["draft_json_valid", "draft_EM", "draft_intent", "draft_slot_f1"]), ("test_v3", ["v3_EM"])]:
        r = last(cte, model_bin=f"checkpoints/export/{model_bin}", mode=mode, test=test) if cte is not None else None
        if r is None:
            for c in cols:
                row.put(c, MISSING)
            continue
        s = f"c_task_eval.csv:{model_bin}/{mode}/{test} (n={int(r.n)}, PC C motoru runt.exe)"
        vals = {"draft_json_valid": r.json_valid, "draft_EM": r.exact_match, "draft_intent": r.intent_acc,
                "draft_slot_f1": r.slot_f1, "v3_EM": r.exact_match}
        for c in cols:
            row.put(c, float(vals[c]), s)


# Karta sığmayan modeller: kart hücreleri "sığmaz" (ağırlıklar tek başına kartın PSRAM'inden büyük).
NOFIT = "sığmaz"
PSRAM_B = int(rd("esp_mem_budget.csv").psram_bytes.iloc[0])


def kart_fit(row, vocab, layers, fmt):
    """Gerekli koşul: mevcut tam PSRAM kopyalı yüklemede ağırlıklar tek başına PSRAM'i aşıyorsa model kartta çalışamaz.
    fmt: fp16/int8/int4 -> memory_budget.csv total (teorik); t2 -> ternary_size.csv file_t2; 360M -> parametre × 2 bayt
    (fp16 alt sınırı). Sığmıyorsa kart_tok_s 'sığmaz', kart=PC 'uygulanamaz'. Sığması çalışacağı anlamına gelmez
    (KV önbelleği, çalışma tamponları ve rezerv ayrıca gerekir; Tablo 5.8)."""
    if fmt == "360M":
        n = int(row["parametre"])
        size, src = 2 * n, f"parametre {n} × 2 bayt (fp16 alt sınırı)"
    elif fmt == "t2fp32":
        size, src = t2_fp32emb_bytes(vocab, layers)
    elif fmt == "t2":
        r = last(tsize, vocab=vocab, n_layers=layers)
        size, src = int(r.file_t2), f"ternary_size.csv:{vocab}x{layers} file_t2"
    else:
        r = last(mem, vocab=vocab, n_layers=layers, format=fmt)
        size = int(r.embedding_bytes) + int(r.body_bytes) + int(r.other_bytes)
        src = f"memory_budget.csv:{fmt} {vocab}x{layers} (teorik)"
    if size <= PSRAM_B:
        return True
    s = f"{src} = {size} bayt > PSRAM {PSRAM_B} bayt (esp_mem_budget.csv psram_bytes)"
    row.put("kart_tok_s", NOFIT, s)
    row.put("kart=PC", "uygulanamaz", s)
    return False


KART_NOTE = ("Kart sütunları: yalnız o satırın kendi .bin'i kartta koşturulduysa dolu (koşu -> model: esp_run_models.csv); "
             "şekil eşleşmesi kullanılmaz. Final modellerin kart ölçümü ayrı kart satırlarındadır (HF aşaması satırında "
             "'kart satırında'). tok/s ve kart=PC aynı koşu alt kümesinden (gramerli/gramersiz). Karta sığmayan modeller "
             "(mevcut tam PSRAM kopyalı yüklemede ağırlıklar > PSRAM) 'sığmaz'; kart=PC 'uygulanamaz'. fp32 aktivasyonlu "
             "PTQ t_row: motorda fp32 aktivasyon yolu (matmul_ternary_f32) var, ancak ptq_bits.csv yapılandırmasında gömme "
             "fp32'dir ve .bin biçimi yalnız int8 gömme kabul eder (llm.c efmt=1); bu yapılandırmalar .bin olarak "
             "dışa aktarılmadı, hız ölçülmedi. Kart tok/s her koşuda (n_gen-1)/decode süresi, stop_eos=1; aynı istem seti.")


def kart_fill(rows):
    """Kart hücresi boş kalan satırlarda yalnız sığmama kontrolü."""
    for r in rows:
        if r["kart_tok_s"] != MISSING or not str(r["vocab"]).isdigit():
            continue
        v, L, fmt = int(r["vocab"]), int(r["katman"]), r["format"]
        kind = ("360M" if "360M" in r["model/yol"] else "int8" if "int8 (" in fmt else "int4" if "int4 (" in fmt
                else "t2fp32" if ("ternary" in fmt and "emb=fp32" in fmt) else "t2" if "ternary" in fmt else "fp16")
        kart_fit(r, v, L, kind)


# --------------------------------------------------------------------------- hat A
def te_cells(row, draft_tag=None, v3_tag=None, draft_kw=None):
    """test_draft (json_valid, EM, intent, slot_f1) + test_v3 EM hücreleri."""
    r = last(TE, tag=draft_tag, **(draft_kw or {})) if draft_tag else None
    dts = []
    if r is None:
        for c in ["draft_json_valid", "draft_EM", "draft_intent", "draft_slot_f1"]:
            row.put(c, MISSING)
    else:
        dts.append(str(r["dtype"]))
        s = f"{r._file}:{r.tag} (n={int(r.n)}, {r['dtype']})"
        row.put("draft_json_valid", float(r.json_valid), s)
        row.put("draft_EM", float(r.exact_match), s)
        row.put("draft_intent", float(r.intent_acc), s)
        row.put("draft_slot_f1", float(r.slot_f1), s)
    r3 = last(TE, tag=v3_tag) if v3_tag else None
    if r3 is None:
        row.put("v3_EM", MISSING)
    else:
        dts.append(str(r3["dtype"]))
        row.put("v3_EM", float(r3.exact_match), f"{r3._file}:{r3.tag} (n={int(r3.n)}, {r3['dtype']})")
    # format sütunundaki sabit "fp32 ölçüm" etiketi yerine kaynak CSV'nin gerçek dtype'ı
    dt = "/".join(dict.fromkeys(dts))
    if dt:
        if "fp32 ölçüm" in row["format"]:
            row["format"] = row["format"].replace("fp32 ölçüm", f"{dt} ölçüm")
        else:
            row["format"] += f", ölçüm {dt}"


A_COLS = ["aşama", "model/yol", "veri", "vocab", "katman", "parametre", "format", "boyut_MiB",
          "draft_json_valid", "draft_EM", "draft_intent", "draft_slot_f1", "v3_EM",
          "PC_tok_s", "kart_tok_s", "kart=PC", "kaynak"]


def mk(stage, model, veri, vocab, layers, fmt):
    row = Row(**{"aşama": stage, "model/yol": model, "veri": veri, "vocab": str(vocab), "katman": str(layers),
                 "format": fmt})
    for c in A_COLS:
        row.setdefault(c, MISSING)
    params(vocab, layers, row)
    return row


def build_A():
    rows = []
    # 1) orijinal 135M-Instruct (SFT öncesi): aynı model/tag için n=200 ve n=206 koşusu var; n=206 (güncel test_draft)
    r = mk("1 orijinal (SFT öncesi)", "SmolLM2-135M-Instruct", "-", 49152, 30, "fp32 ölçüm / fp16 boyut")
    te_cells(r, "pre_sft", None, dict(model="HuggingFaceTB/SmolLM2-135M-Instruct", n=206))
    fp16_size(49152, 30, r)
    rows.append(r)
    note("task_eval.csv'de 'sft_v2' tag'i hem 135M hem 360M için kullanılmış; model sütunuyla ayrıştırıldı.")
    note("Orijinal 135M-Instruct için task_eval.csv'de iki 'pre_sft' koşusu var (n=200 eski, n=206 güncel): n=206 alındı.")

    # 2-3) SFT 135M v2 / v4
    r = mk("2 SFT 135M", "checkpoints/sft/smol135_v2", "v2", 49152, 30, "fp32 ölçüm / fp16 boyut")
    te_cells(r, "sft_v2", "smol135_v2_normal__v3", dict(model="checkpoints/sft/smol135_v2"))
    fp16_size(49152, 30, r); rows.append(r)
    r = mk("2 SFT 135M", "sft/smol135_v4", "v4", 49152, 30, "fp32 ölçüm / fp16 boyut")
    te_cells(r, "smol135_v4_normal__draft", "smol135_v4_normal__test3")
    fp16_size(49152, 30, r); rows.append(r)

    # 4-5) öğretmen 360M SFT
    r = mk("2 SFT öğretmen 360M", "checkpoints/sft/smol360_v2 (SmolLM2-360M-Instruct)", "v2", 49152, 32, "fp32 ölçüm")
    te_cells(r, "sft_v2", "smol360_v2_normal__v3", dict(model="checkpoints/sft/smol360_v2"))
    rows.append(r)
    r = mk("2 SFT öğretmen 360M", "sft/smol360_v4 (SmolLM2-360M-Instruct)", "v4", 49152, 32, "fp32 ölçüm")
    te_cells(r, "smol360_v4_normal__draft", "smol360_v4_normal__test3")
    rows.append(r)

    # 6-7) vocab küçültme (SFT v2 sonrası, budama/distillation yok)
    for vsz, tag in [(16384, "sft_v2_vocab16384"), (8192, "sft_v2_vocab8192")]:
        r = mk("3 vocab küçültme", f"checkpoints/vocab{vsz}/smol135_v2", "v2", vsz, 30, "fp32 ölçüm / fp16 boyut")
        te_cells(r, tag, None)
        fp16_size(vsz, 30, r); rows.append(r)

    # 8) budama (v8k + BI ile 6 katman silinmiş, distillation yok)
    r = mk("4 budama (distillation yok)", "checkpoints/pruned/v8192_smol135v2_L24", "v2", 8192, 24,
           "fp32 ölçüm / fp16 boyut")
    te_cells(r, "pruned_nodistill_v2", None, dict(model__contains="v8192_smol135v2_L24"))
    fp16_size(8192, 24, r); rows.append(r)

    # 9-10) distillation
    r = mk("5 distillation", "checkpoints/distill/A2_v8k_L24", "v2", 8192, 24, "fp32 ölçüm / fp16 boyut")
    te_cells(r, "distill_A2_v8k_L24", "A2_v8k_L24_normal__v3")
    fp16_size(8192, 24, r); rows.append(r)
    r = mk("5 distillation", "distill/A4_v8k_L24", "v4", 8192, 24, "fp32 ölçüm / fp16 boyut")
    te_cells(r, "A4_v8k_L24_normal__draft", "A4_v8k_L24_normal__test3")
    fp16_size(8192, 24, r); rows.append(r)

    # 11) PTQ ternary (eğitimsiz): qat.csv'de yalnız A2_v16k_L30 için var
    q = last(qat, kind="ptq", line="A", scale="row", act_quant="int8", src__contains="A2_v16k_L30")
    r = mk("6 PTQ ternary (eğitimsiz)", "distill/A2_v16k_L30 -> ptq_A2_v16k_L30_row_t2.bin", "v2", 16384, 30,
           "ternary t2 (satır ölçek) + int8 aktivasyon")
    if q is not None:
        r["format"] += f", ölçüm {q['dtype']}"
        ex = json.loads(q.extra)
        s = f"qat.csv:kind=ptq,line=A,scale=row,act=int8,src=A2_v16k_L30 (n={int(q.n)}, {q['dtype']})"
        r.put("draft_EM", float(q.value), s)
        r.put("draft_json_valid", float(ex["json_valid"]), s)
        r.put("draft_intent", float(ex["intent_acc"]), s)
        r.put("draft_slot_f1", float(ex["slot_f1"]), s)
    t2_size(16384, 30, r)
    pc_speed(16384, 30, r, exact_bin="ptq_A2_v16k_L30_row_t2.bin")
    rows.append(r)
    note("qat.csv'de PTQ ternary yalnız A2_v16k_L30 için var; 8k×24 PTQ ölçümleri ptq_bits.csv'dedir (aşağıdaki PTQ satırları). "
         "qat.csv satırında test seti yazmıyor; n=206 olduğundan test_draft varsayıldı.")

    # 12) PTQ int8 / int4 / ternary: results/ptq_bits.csv (eval/ptq_bits.py; aynı fp32 distill checkpoint'inden)
    if ptq_bits is not None and (ptq_bits.line == "A").any():
        for (name, cfg), g in ptq_bits[ptq_bits.line == "A"].groupby(["name", "config"], sort=False):
            if cfg in ("fp", "qat"):
                continue   # fp = distillation satırı, qat = QAT satırları (aşağıda) ile aynı bilgi
            vocab, layers = ptq_shape(name)
            g0 = g.iloc[-1]
            r = mk(f"6 PTQ {cfg}", g0.src, "v2", vocab, layers,
                   f"PTQ {g0.weight} ({g0.granularity}), akt={g0.act}, emb={g0.embed}, ölçüm fp32")
            d = last(g, test_set="test_draft")
            v = last(g, test_set="test_v3")
            if d is not None:
                s_ = f"ptq_bits.csv:{name}/{cfg}/test_draft (n={int(d.n)})"
                r.put("draft_json_valid", float(d.json_valid), s_)
                r.put("draft_EM", float(d.exact_match), s_)
                r.put("draft_intent", float(d.intent_acc), s_)
                r.put("draft_slot_f1", float(d.slot_f1), s_)
            if v is not None:
                r.put("v3_EM", float(v.exact_match), f"ptq_bits.csv:{name}/{cfg}/test_v3 (n={int(v.n)})")
            ptq_size(cfg, vocab, layers, r)
            rows.append(r)
        note("PTQ int8/int4/ternary satırları ptq_bits.csv'den (kaynak A2_v8k_L24 distill, v2 verisi; fake-quant, "
             "blok ağırlıkları; embedding fp32 bırakılmış). Boyut sütunu bu satırlarda memory_budget.csv TEORİK "
             "değeri (int8/int4, embedding da o formatta; int4_g64 ölçek ek yükü dahil değil); ternary için ternary_size.csv dosya boyutu. "
             "ptq_bits.csv'de 'fp' ve 'qat' config satırları tabloda ayrıca gösterilmedi (fp = distillation satırı; "
             "qat satırı ptq_bits.py'de farklı bir QAT checkpoint'ine bağlı olabilir, QAT satırları task_eval'den).")
        for name in dict.fromkeys(ptq_bits[ptq_bits.line == "A"].name):
            fp = ptq_bits[(ptq_bits.line == "A") & (ptq_bits.name == name) & (ptq_bits.config == "fp")]
            d, v = last(fp, test_set="test_draft"), last(fp, test_set="test_v3")
            if d is not None and v is not None:
                note(f"PTQ grubunun fp32 tabanı ({name}, ptq_bits.csv config=fp, fp32 ölçüm): draft_EM={float(d.exact_match):.4f}, "
                     f"v3_EM={float(v.exact_match):.4f}. Tablodaki distillation satırları (task_eval.csv) bf16 ölçülmüş olabilir; "
                     f"PTQ kaybı bu fp32 tabana göre okunmalı.")
    else:
        rows.append(mk("6 PTQ int8 / int4", "-", "-", "-", "-", "int8 / int4"))

    # 13-15) ternary QAT
    for stage_model, veri, tdraft, tv3, tag_shape in [
        ("checkpoints/qat/QA_v8k_L24", "v2", "qat_QA_v8k_L24", "QA_v8k_L24_normal__v3", None),
        ("qat/QA4_v8k_L24", "v4", "QA4_v8k_L24_normal__draft", "QA4_v8k_L24_normal__test3", None),
        ("qat/QA4_v8k_L24_e16 (FINAL)", "v4", "QA4_v8k_L24_e16_normal__draft", "QA4_v8k_L24_e16_normal__test3", None),
    ]:
        r = mk("7 ternary QAT", stage_model, veri, 8192, 24, "ternary t2 + int8 emb, int8 aktivasyon")
        te_cells(r, tdraft, tv3)
        t2_size(8192, 24, r)
        own = {"checkpoints/qat/QA_v8k_L24": "QA_v8k_L24_t2.bin", "qat/QA4_v8k_L24_e16 (FINAL)": "QA4_v8k_L24_e16_t2.bin"}.get(stage_model)
        pc_speed(8192, 24, r, exact_bin=own)
        if own == "QA_v8k_L24_t2.bin":
            card_cells(r, own, "plain")
        elif own:
            r.put("kart_tok_s", ON_CARD_ROW)
            r.put("kart=PC", ON_CARD_ROW)
        rows.append(r)
    note("QA4_v8k_L24 (v4, standart bütçe) checkpoint'i yerelde yok (Colab); .bin'i dışa aktarılmadı: PC ve kart hızı ölçülmedi.")
    note(PC_NOTE)
    note("Ternary dosya boyutu ternary_size.csv'den (vocab×katman) alındı; QA4_v8k_L24_e16_t2.bin için ayrı boyut satırı yok.")

    # 16) kısıtlı çözümleme (gramer), final model
    r = mk("8 kısıtlı çözümleme (gramer)", "qat/QA4_v8k_L24_e16 + grammar_v2", "v4", 8192, 24,
           "ternary t2 + gramer maskesi")
    te_cells(r, "QA4_v8k_L24_e16_constrained__draft", "QA4_v8k_L24_e16_constrained__test3")
    t2_size(8192, 24, r)
    pc_speed(8192, 24, r, exact_bin="QA4_v8k_L24_e16_t2.bin")
    r.put("kart_tok_s", ON_CARD_ROW)
    r.put("kart=PC", ON_CARD_ROW)
    rows.append(r)

    # 17-18) ESP kartı (final .bin): gramerli ve gramersiz. Kalite = PC C motoru (kartla token düzeyinde aynı)
    for stage, mode, fmt in [("9 ESP32-P4 kartı (gramerli)", "grammar", "ternary t2 + int8 emb + gramer, kart"),
                             ("9 ESP32-P4 kartı (gramersiz)", "plain", "ternary t2 + int8 emb, kart")]:
        r = mk(stage, "QA4_v8k_L24_e16_t2.bin" + (" + grammar_v2" if mode == "grammar" else "") + " (kartta)", "v4", 8192, 24,
               fmt + "; kalite: PC C motoru runt.exe (fp32 hesap)")
        c_quality(r, "QA4_v8k_L24_e16_t2.bin", mode)
        t2_size(8192, 24, r)
        pc_speed(8192, 24, r, exact_bin="QA4_v8k_L24_e16_t2.bin")
        card_cells(r, "QA4_v8k_L24_e16_t2.bin", mode)
        rows.append(r)
    note("ESP kartı satırları: kalite sütunları HF değil, kartta koşan .bin'in (int8 gömme) PC C motorundaki ölçümü "
         "(c_task_eval.csv; runt.exe kartla 20 istem × 2 kipte token düzeyinde aynı). En uzun üretim 37 token: kartın 48 "
         "token / seq 128 sınırları bu kümelerde sonucu etkilemez (results/preds/c_task_eval_*).")
    kart_fill(rows)
    note(KART_NOTE)

    for r in rows:
        r.finish()
    cols = A_COLS + (["kaynak_ek"] if any("kaynak_ek" in r for r in rows) else [])
    return pd.DataFrame([{c: r.get(c, MISSING) for c in cols} for r in rows])


# --------------------------------------------------------------------------- hat B
B_COLS = ["aşama", "model/yol", "vocab", "katman", "parametre", "format", "boyut_MiB",
          "bpb_ctx1024", "bpb_ctx2048", "PC_tok_s", "kart_tok_s", "kart=PC", "kaynak"]


def bpb_cells(row, key, tag2048=None, file2048=None, row2048=None):
    """ctx1024 (ana) anahtarla, ctx2048 tag ya da anahtarla."""
    r = last(b1024, key=key, ctx=1024, stride=512) if b1024 is not None else None
    if r is None:
        row.put("bpb_ctx1024", MISSING)
    else:
        row.put("bpb_ctx1024", float(r.bpb), f"lineB_bpb_ctx1024.csv:{r.tag} (ctx={int(r.ctx)}, stride={int(r.stride)})")
    r2 = row2048 if row2048 is not None else (last(BPB2048, tag=tag2048, ctx=2048, stride=1024) if tag2048
                                      else last(BPB2048, key=key, ctx=2048, stride=1024))
    if r2 is None:
        row.put("bpb_ctx2048", MISSING)
    else:
        row.put("bpb_ctx2048", float(r2.bpb), f"{r2._file}:{r2.tag} (ctx={int(r2.ctx)}, stride={int(r2.stride)}, {r2['dtype']})")


def mkB(stage, model, vocab, layers, fmt):
    row = Row(**{"aşama": stage, "model/yol": model, "vocab": str(vocab), "katman": str(layers), "format": fmt})
    for c in B_COLS:
        row.setdefault(c, MISSING)
    params(vocab, layers, row)
    return row


def build_B():
    rows = []
    # orijinal base 135M: baseline.csv'de tag=baseline, model=SmolLM2-135M (fp32)
    r = mkB("1 orijinal base", "HuggingFaceTB/SmolLM2-135M", 49152, 30, "fp32 ölçüm / fp16 boyut")
    bpb_cells(r, "huggingfacetb/smollm2-135m", row2048=last(BPB2048, key="huggingfacetb/smollm2-135m", dtype="fp32", ctx=2048, stride=1024))
    fp16_size(49152, 30, r); rows.append(r)

    for vsz in (16384, 8192):
        r = mkB("2 vocab küçültme", f"checkpoints/vocab{vsz}/base135", vsz, 30, "fp32 ölçüm / fp16 boyut")
        bpb_cells(r, f"vocab{vsz}/base135", f"base_vocab{vsz}")
        fp16_size(vsz, 30, r); rows.append(r)

    # budama (orijinal 49k vocab üstünde, distillation yok; vocab+budama kombinasyonu için bpb CSV'si yok)
    r = mkB("3 budama (distillation yok)", "checkpoints/pruned/base135 L24 (49k vocab)", 49152, 24,
            "fp32 ölçüm / fp16 boyut")
    bpb_cells(r, "pruned/base135_l24", "base_pruned_L24_bi")
    fp16_size(49152, 24, r); rows.append(r)
    note("Hat B budama satırı vocab küçültmesiz (49152) base_pruned_L24_bi; v8k+budama (distillation öncesi) için bpb ölçümü yok.")

    # distillation
    r = mkB("4 distillation", "checkpoints/distill/B_v8k_L24", 8192, 24, "fp32 ölçüm / fp16 boyut")
    bpb_cells(r, "distill/b_v8k_l24", "distill_B_v8k_L24")
    fp16_size(8192, 24, r); rows.append(r)

    # ternary QAT: eski 100M token (qat_queue.csv: tokens_seen=100007936) ve yeni 1B koşu
    for name, path, key, tag2048 in [
        ("5 ternary QAT (eski, 100M token)", "checkpoints/qat/QB_v8k_L24", "qat/qb_v8k_l24", "qat_QB_v8k_L24"),
        ("5 ternary QAT (yeni, 1B token ramp)", "checkpoints/qat/QB_v8k_L24_1B_ramp", "qat/qb_v8k_l24_1b_ramp", "QB_v8k_L24_1B_ramp_ctx2048"),
    ]:
        r = mkB(name, path, 8192, 24, "ternary t2 + int8 emb, int8 aktivasyon")
        bpb_cells(r, key, tag2048)
        t2_size(8192, 24, r)
        own = "QB_v8k_L24_1B_ramp_t2.bin" if "1B" in name else "QB_v8k_L24_t2.bin"
        pc_speed(8192, 24, r, exact_bin=own)
        if "1B" in name:
            r.put("kart_tok_s", ON_CARD_ROW)
            r.put("kart=PC", ON_CARD_ROW)
        else:
            card_cells(r, own, "plain")
        rows.append(r)

    # kart: yeni 1B model. bpb kartta/C motorunda ölçülmedi (HF değeri satır 17'de)
    r = mkB("6 ESP32-P4 kartı", "QB_v8k_L24_1B_ramp_t2.bin (kartta)", 8192, 24, "ternary t2 + int8 emb, kart")
    t2_size(8192, 24, r)
    pc_speed(8192, 24, r, exact_bin="QB_v8k_L24_1B_ramp_t2.bin")
    card_cells(r, "QB_v8k_L24_1B_ramp_t2.bin", "plain")
    rows.append(r)
    note("Hat B kart satırı: bpb kartta ya da C motorunda ölçülmedi (HF fp32 gömme değeri satır 17'de). Eski 100M QB "
         "modeli QB_v8k_L24_t2.bin olarak dışa aktarılıp kartta koşturuldu (esp_run_models.csv).")

    # PTQ (ptq_bits.csv, hat B, ctx1024 stride512 -- ptq_bits.py docstring'i): distillation ile QAT arasına
    if ptq_bits is not None and (ptq_bits.line == "B").any():
        extra = []
        for (name, cfg), g in ptq_bits[ptq_bits.line == "B"].groupby(["name", "config"], sort=False):
            if cfg in ("fp", "qat"):
                continue
            vocab, layers = ptq_shape(name)
            g0 = g.iloc[-1]
            r = mkB(f"4b PTQ {cfg}", g0.src, vocab, layers, f"PTQ {g0.weight} ({g0.granularity}), akt={g0.act}, emb={g0.embed}, ölçüm fp32")
            r.put("bpb_ctx1024", float(g0.bpb), f"ptq_bits.csv:{name}/{cfg} (ctx1024/stride512 varsayımı, CSV'de ctx sütunu yok)")
            ptq_size(cfg, vocab, layers, r)
            r.put("PC_tok_s", MISSING)   # bu PTQ yapılandırmalarının .bin'i yok
            extra.append(r)
        i = next(k for k, x in enumerate(rows) if x["aşama"].startswith("5 "))
        rows[i:i] = extra
        for name in dict.fromkeys(ptq_bits[ptq_bits.line == "B"].name):
            fp = last(ptq_bits[(ptq_bits.line == "B") & (ptq_bits.name == name) & (ptq_bits.config == "fp")])
            if fp is not None:
                note(f"Hat B PTQ grubunun fp32 tabanı ({name}, ptq_bits.csv config=fp): bpb={float(fp.bpb):.4f} "
                     f"(PTQ satırlarıyla aynı protokol/dtype; distillation satırı ctx2048/ayrı koşu olabilir).")
        note("Hat B PTQ satırları ptq_bits.csv'den; CSV'de ctx/stride sütunu yok, ptq_bits.py docstring'ine göre ctx1024/stride512 kabul edildi (ana sütun).")
    kart_fill(rows)
    for r in rows:
        r.finish()
    cols = B_COLS + (["kaynak_ek"] if any("kaynak_ek" in r for r in rows) else [])
    return pd.DataFrame([{c: r.get(c, MISSING) for c in cols} for r in rows])


def build_B_sub():
    """Hız–kalite eğrisi için aday alt tablosu: vocab × katman."""
    rows = []
    for vsz in (8192, 16384):
        for L in (30, 24, 20):
            vk = f"v{vsz // 1024}k"
            r = Row(**{"vocab": str(vsz), "katman": str(L)})
            params(vsz, L, r)
            for col, key, tag in [
                ("distill_bpb_ctx1024", f"distill/b_{vk}_l{L}", None),
                ("qat_bpb_ctx1024", f"qat/qb_{vk}_l{L}", None),
            ]:
                x = last(b1024, key=key, ctx=1024, stride=512) if b1024 is not None else None
                if x is None:
                    r.put(col, MISSING)
                else:
                    r.put(col, float(x.bpb), f"lineB_bpb_ctx1024.csv:{x.tag}")
            if vsz == 8192 and L == 24:
                x = last(b1024, key="qat/qb_v8k_l24_1b_ramp", ctx=1024, stride=512) if b1024 is not None else None
                if x is not None:
                    r.put("qat1B_bpb_ctx1024", float(x.bpb), f"lineB_bpb_ctx1024.csv:{x.tag}")
            r.setdefault("qat1B_bpb_ctx1024", MISSING)
            x = last(BPB2048, tag="QB_v8k_L24_1B_ramp_ctx2048", ctx=2048, stride=1024) if (vsz, L) == (8192, 24) else None
            if x is not None:
                r.put("qat1B_bpb_ctx2048", float(x.bpb), f"{x._file}:{x.tag}")
            r.setdefault("qat1B_bpb_ctx2048", MISSING)
            for col, key in [("distill_bpb_ctx2048", f"distill/b_{vk}_l{L}"), ("qat_bpb_ctx2048", f"qat/qb_{vk}_l{L}")]:
                x = last(BPB2048, key=key, ctx=2048, stride=1024)
                if x is None:
                    r.put(col, MISSING)
                else:
                    r.put(col, float(x.bpb), f"{x._file}:{x.tag}")
            t2_size(vsz, L, r)
            pc_speed(vsz, L, r, exact_bin=f"QA_{vk}_L{L}_t2.bin", col="PC_tok_s_hatA_ref")
            r.finish()
            rows.append(r)
    cols = ["vocab", "katman", "parametre", "distill_bpb_ctx1024", "qat_bpb_ctx1024", "qat1B_bpb_ctx1024",
            "distill_bpb_ctx2048", "qat_bpb_ctx2048", "qat1B_bpb_ctx2048", "boyut_MiB", "PC_tok_s_hatA_ref", "kaynak"]
    return pd.DataFrame([{c: r.get(c, MISSING) for c in cols} for r in rows])


# --------------------------------------------------------------------------- markdown
def md_table(df, short_cols_drop=("kaynak", "kaynak_ek")):
    """Kaynak sütunu uzun olduğundan md'de [n] dipnotuyla verilir."""
    show = [c for c in df.columns if c not in short_cols_drop]
    lines = ["| # | " + " | ".join(show) + " |", "|" + "---|" * (len(show) + 1)]
    foots = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        lines.append(f"| {i} | " + " | ".join(str(r[c]).replace("|", "/") for c in show) + " |")
        foots.append(f"{i}. {r['kaynak']}")
    return "\n".join(lines), "\n".join(foots)


def missing_list(df, name):
    out = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        miss = [c for c in df.columns if c not in ("kaynak", "kaynak_ek") and r[c] == MISSING]
        if miss:
            out.append(f"- {name} #{i} ({r.iloc[0]} / {r.iloc[1]}): " + ", ".join(miss))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default=RES)
    a = ap.parse_args()
    A = build_A()
    B = build_B()
    S = build_B_sub()
    A.to_csv(os.path.join(a.out_dir, "main_table_A.csv"), index=False, encoding="utf-8")
    B.to_csv(os.path.join(a.out_dir, "main_table_B.csv"), index=False, encoding="utf-8")
    S.to_csv(os.path.join(a.out_dir, "main_table_B_sub.csv"), index=False, encoding="utf-8")

    r1024 = b1024.iloc[0] if b1024 is not None else None
    r2048 = last(BPB2048, tag="baseline")
    proto = (f"bpb protokolü: ana sütun ctx={int(r1024.ctx)}, stride={int(r1024.stride)} "
             f"(lineB_bpb_ctx1024.csv); ctx2048 sütunu ctx={int(r2048.ctx)}, stride={int(r2048.stride)} "
             f"(baseline/pruning/distill/qat_bpb.csv). Aynı WikiText-2 test metni (n_bytes eşit), farklı bağlam/kayma: "
             f"değerler satır içinde karşılaştırılabilir, iki sütun birbirinin yerine konmamalı."
             ) if r1024 is not None else "ctx1024 CSV'si yok."

    md = ["# Ana karşılaştırma tablosu",
          "",
          "Bu dosya `eval/main_table.py` ile mevcut `results/*.csv` dosyalarından üretilir; hiçbir hücre elle yazılmadı. "
          f"CSV'de karşılığı olmayan hücre `{MISSING}` bırakılır. Her satırın hücre kaynakları tablonun altındaki dipnotlarda.",
          "",
          "## Hat A: komut -> JSON",
          "",
          "Sıkıştırma sırası: orijinal -> SFT -> vocab -> budama -> distillation -> PTQ -> ternary QAT -> gramer -> kart. "
          "`veri` sütunu: v2 = ilk veri seti zinciri, v4 = Colab'da yeniden eğitilen zincir (final model v4). "
          "`draft_*` = test_draft (n=206), `v3_EM` = test_v3 (n=223, kalıcı held-out); iki test setinin n'si ve zorluğu farklıdır. "
          "v4 zincirinde ayrı vocab/budama-yalnız ölçümü yok (pipeline yalnızca distill/QAT çıktılarını değerlendirir), "
          "bu aşamalar v2 zincirinden gösterilir.",
          ""]
    t, fo = md_table(A)
    md += [t, "", "Kaynaklar (satır numarasına göre):", "", fo, ""]
    md += ["## Hat B: genel metin (base SmolLM2-135M)", "", proto, ""]
    t, fo = md_table(B)
    md += [t, "", "Kaynaklar:", "", fo, ""]
    md += ["### Hat B adayları: vocab × katman (hız–kalite eğrisi)", "",
           "bpb ctx1024 = ana protokol; ctx2048 ayrı protokol. `qat_*` = eski 100M token QAT (qat_queue.csv tokens_seen=100007936); `qat1B` = yeni 1B QAT (yalnız 8k × 24). "
           "Boyut = ternary_size.csv v3 .bin; PC_tok_s_hatA_ref = aynı şekilli Hat A .bin'inin (QA_<vocab>_L<katman>_t2.bin) PC hızı, ternary_c_speed.csv (runt, 1 thread): 8k×24 dışındaki Hat B adaylarının .bin'i yok; tutarlılık için tüm satırlarda Hat A şekil referansı verildi (8k×24 QB .bin'lerinin kendi hızları Hat B ana tablosunda). Ölçülen modelin hızı değildir; "
           f"referans .bin'i olmayan şekil `{MISSING}`.", ""]
    t, fo = md_table(S)
    md += [t, "", "Kaynaklar:", "", fo, ""]
    if e2e is not None:
        md += ["## Uçtan uca gecikme (results/e2e_latency.csv)", "",
               "```", e2e.drop(columns=["_file"]).to_string(index=False), "```", ""]
    else:
        md += ["## Uçtan uca gecikme", "", f"results/e2e_latency.csv yok: {MISSING}.", ""]
    md += ["## Belirsiz eşleşmeler / varsayımlar", ""] + [f"- {n}" for n in AMBIG] + [""]
    md += ["## Eksik hücreler (ölçülmedi)", ""] + missing_list(A, "A") + missing_list(B, "B") + missing_list(S, "alt tablo") + [""]
    if ptq_bits is None:
        md += ["Not: results/ptq_bits.csv henüz yok; PTQ int8/int4 satırları boş.", ""]
    else:
        cnt = ptq_bits.groupby("line").size().to_dict()
        md += [f"Not: ptq_bits.csv şu an satır sayısı hatlara göre {cnt}; tamamlanınca yeniden çalıştırın.", ""]
    if b1024 is not None and len(b1024) < 10:
        md += [f"Not: lineB_bpb_ctx1024.csv şu an {len(b1024)} satır içeriyor; diğer adaylar eklenince yeniden çalıştırın.", ""]
    path = os.path.join(a.out_dir, "main_table.md")
    open(path, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
