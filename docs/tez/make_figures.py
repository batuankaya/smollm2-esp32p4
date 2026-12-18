"""Tez şekillerini doğrudan results/*.csv dosyalarından üretir.

Çalıştırma (proje kökünden):  python docs/tez/make_figures.py
Çıktı: docs/tez/figures/*.png  (300 dpi, açık zemin, baskıya uygun)
Hiçbir sayı elle yazılmaz; her değer CSV'den etiket/sütun ile okunur.
"""
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Doğrulanmış varsayılan palet (dataviz referansı, açık mod)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def rows(name):
    with open(RES / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_tag(name, tag, col, tagcol="tag"):
    hits = [r for r in rows(name) if r[tagcol] == tag]
    if not hits:
        raise KeyError(f"{name}: {tag} yok")
    return float(hits[-1][col])


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("yazıldı:", OUT / f"{stem}.png")


# ---------------------------------------------------------------- Şekil 3.1
def fig_pipeline():
    steps = [
        ("SmolLM2-135M\n49152 vocab, 30 katman", ""),
        ("SFT\n(yalnız Hat A)", "komut→JSON"),
        ("Vocab küçültme\n49152→8192", "ebeveyn kapanışı"),
        ("BI budama\n30→24 katman", "ShortGPT"),
        ("Bilgi damıtma\n360M öğretmen", "yeniden normalize KD"),
        ("Ternary QAT\nabsmean + STE", "int8 aktivasyon"),
        ("Dışa aktarma v3\n2 bit/trit + int8 emb", ""),
        ("ESP32-P4\nPIE + 2 çekirdek", "bayt-DFA gramer"),
    ]
    mb = [r for r in rows("memory_budget.csv")
          if r["vocab"] == "49152" and r["n_layers"] == "30" and r["format"] == "fp16"][0]
    ts = [r for r in rows("ternary_size.csv") if r["vocab"] == "8192" and r["n_layers"] == "24"][0]
    steps[0] = (steps[0][0], f"{float(mb['total_MB']):.1f} MiB (fp16)")
    steps[6] = (steps[6][0], f"{float(ts['file_t2_MiB']):.2f} MiB")

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_axis_off()
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    w, h = 0.88, 0.62
    for i, (title, sub) in enumerate(steps):
        col, row = i % 4, i // 4
        x = col + 0.06
        y = 1.22 - row * 1.0
        face = "#eaf2fc" if i not in (0, 7) else "#fdeee5"
        edge = BLUE if i not in (0, 7) else ORANGE
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    fc=face, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=8.6, color=TEXT)
        ax.text(x + w / 2, y + h * 0.16, sub, ha="center", va="center", fontsize=7.6, color=TEXT2)
        if col < 3:
            ax.annotate("", xy=(x + w + 0.11, y + h / 2), xytext=(x + w + 0.01, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
    # satır geçişi: 4. kutunun altından boşluktan geçip 5. kutunun üstüne
    ymid = (1.22 + (1.22 - 1.0 + h)) / 2
    x4 = 3.06 + w / 2
    x5 = 0.06 + w / 2
    ax.plot([x4, x4, x5], [1.22 - 0.01, ymid, ymid], color=TEXT2, lw=1)
    ax.annotate("", xy=(x5, 1.22 - 1.0 + h + 0.01), xytext=(x5, ymid),
                arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
    save(fig, "sekil_3_1_hat")


# ---------------------------------------------------------------- Şekil 5.1
def fig_lineA_stages():
    te = "task_eval.csv"
    v4 = "v4_colab/lineA_v4_task_eval_v4.csv"
    stages = ["SFT 135M", "Distillation\n8k×24", "Ternary QAT\n(standart)", "Ternary QAT\n(e16, final)", "e16 +\ngramer"]
    v2 = [by_tag(te, "smol135_v2_normal__v3", "exact_match"),
          by_tag(te, "A2_v8k_L24_normal__v3", "exact_match"),
          by_tag(te, "QA_v8k_L24_normal__v3", "exact_match"),
          None, None]
    v4v = [by_tag(v4, "smol135_v4_normal__test3", "exact_match"),
           by_tag(v4, "A4_v8k_L24_normal__test3", "exact_match"),
           by_tag(v4, "QA4_v8k_L24_normal__test3", "exact_match"),
           by_tag(v4, "QA4_v8k_L24_e16_normal__test3", "exact_match"),
           by_tag(v4, "QA4_v8k_L24_e16_constrained__test3", "exact_match")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs = range(len(stages))
    bw = 0.36
    for i in xs:
        if v2[i] is not None:
            ax.bar(i - bw / 2 - 0.01, v2[i], bw, color=ORANGE, label="v2 veri zinciri" if i == 0 else None)
            ax.text(i - bw / 2 - 0.01, v2[i] + 0.015, f"{v2[i]:.3f}", ha="center", fontsize=8, color=TEXT)
        off = bw / 2 + 0.01 if v2[i] is not None else 0
        ax.bar(i + off, v4v[i], bw, color=BLUE, label="v4 veri zinciri" if i == 0 else None)
        ax.text(i + off, v4v[i] + 0.015, f"{v4v[i]:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(list(xs), stages)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("test_v3 tam eşleşme (EM), n = 223")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(fig, "sekil_5_1_hatA_em")


# ---------------------------------------------------------------- Şekil 5.2
def fig_lineB_bpb():
    f = "lineB_bpb_ctx1024.csv"
    archs = [("16k×30", "B_v16k_L30"), ("16k×24", "B_v16k_L24"), ("16k×20", "B_v16k_L20"),
             ("8k×30", "B_v8k_L30"), ("8k×24", "B_v8k_L24"), ("8k×20", "B_v8k_L20")]
    fp = [by_tag(f, f"distill_{t}_ctx1024", "bpb") for _, t in archs]
    qt = [by_tag(f, "QB_v8k_L24_old_ctx1024" if t == "B_v8k_L24" else f"Q{t}_ctx1024", "bpb")
          for _, t in archs]
    ramp = by_tag(f, "QB_v8k_L24_1B_ramp_ctx1024", "bpb")
    base = by_tag(f, "base135_ctx1024", "bpb")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bw = 0.36
    for i, (lab, _) in enumerate(archs):
        ax.bar(i - bw / 2 - 0.01, fp[i], bw, color=AQUA, label="FP distillation" if i == 0 else None)
        ax.bar(i + bw / 2 + 0.01, qt[i], bw, color=BLUE, label="Ternary QAT (100M token)" if i == 0 else None)
    i24 = [a for a, _ in archs].index("8k×24")
    ax.plot([i24 + bw / 2 + 0.01], [ramp], marker="D", ms=9, color=ORANGE, mec="white", mew=2,
            ls="none", label="Ternary QAT (1B token, kademeli)")
    ax.text(i24 + bw / 2 + 0.2, ramp, f"{ramp:.4f}", va="center", fontsize=8, color=TEXT,
            bbox=dict(fc="white", ec="none", pad=1))
    ax.axhline(base, color=TEXT2, lw=1, ls="--")
    ax.text(-0.55, base - 0.05, f"orijinal SmolLM2-135M: {base:.4f}", ha="left", va="top", fontsize=8,
            color=TEXT, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xticks(range(len(archs)), [a for a, _ in archs])
    ax.set_ylim(0, 1.7)
    ax.set_ylabel("WikiText-2 test bpb (ctx 1024 / stride 512)\ndüşük değer daha iyi")
    hs, ls = ax.get_legend_handles_labels()
    order = [ls.index(x) for x in ("FP distillation", "Ternary QAT (100M token)", "Ternary QAT (1B token, kademeli)")]
    ax.legend([hs[i] for i in order], [ls[i] for i in order], frameon=False, loc="upper left", ncol=3, fontsize=8)
    save(fig, "sekil_5_2_hatB_bpb")


# ---------------------------------------------------------------- Şekil 5.3
def fig_esp_speed():
    r = rows("esp_compare.csv")

    def med(log):
        v = [float(x["tok_per_s"]) for x in r if x["log"] == log]
        return statistics.median(v)

    items = [
        ("TMAC\n2 çekirdek\n(v2 modeli)", "serial_20261126_163401.log"),
        ("+ önek KV\n(v2 modeli)", "serial_20261126_173947.log"),
        ("PIE SIMD\n+ önek\n(final model)", "serial_20261126_184706.log"),
        ("+ llm_math.h\n(final model)", "serial_20261127_004659.log"),
        ("2026-12-03\nkoşusu\n(final model)", "serial_20261203_165346.log"),
    ]
    vals = [med(l) for _, l in items]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(items)), vals, 0.55, color=BLUE)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.4f}".rstrip("0"), ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(items)), [a for a, _ in items])
    ax.set_ylabel("kart hızı, tok/s (40 koşu medyanı)")
    ax.set_ylim(0, max(vals) * 1.2)
    save(fig, "sekil_5_3_esp_hiz")


# ---------------------------------------------------------------- Şekil 5.4
def fig_e2e():
    med = [r for r in rows("e2e_latency.csv") if r["id"] == "MEDIAN"][0]
    comps = [("Seri → kart başlangıcı", "serial_to_start_ms"),
             ("HTTP POST gidiş-dönüş", "post_rtt_ms"),
             ("Prefill", "prefill_ms"),
             ("Decode", "decode_ms")]
    vals = [float(med[c]) for _, c in comps]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    cols = [TEXT2, ORANGE, BLUE, BLUE]
    ax.barh(range(len(comps)), vals, 0.55, color=cols)
    for i, v in enumerate(vals):
        ax.text(v + 80, i, f"{med[comps[i][1]]} ms", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(comps)), [a for a, _ in comps])
    ax.set_xlabel(f"medyan süre (ms); n = 42, medyan toplam süre {med['total_ms']} ms")
    ax.set_xlim(0, max(vals) * 1.25)
    save(fig, "sekil_5_4_e2e")


if __name__ == "__main__":
    fig_pipeline()
    fig_lineA_stages()
    fig_lineB_bpb()
    fig_esp_speed()
    fig_e2e()
