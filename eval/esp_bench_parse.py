"""ESP32-P4 seri loglarındaki LLM_BENCH / LLM_BENCH_RESULT / LLM_BENCH_KERNELS satırlarını ayrıştırır.

Çıktı: results/esp_bench.csv
Kullanım:
    python eval/esp_bench_parse.py
"""
import argparse
import csv
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GLOB = os.path.join(ROOT, "firmware", "llm_p4", "test", "out", "serial_*.log")

COLUMNS = [
    "log_start",
    "log_file",
    "line",
    "kernel",
    "tok_per_s",
    "tok_per_s_1core",
    "tok_per_s_2core",
    "speedup",
    "tokens_identical",
    "pie_status",
    "tmac_tok_per_s",
    "pie_tok_per_s",
    "pie_vs_tmac",
    "n_prompt",
    "n_gen",
    "prefill_ms_1core",
    "gen_ms_1core",
    "prefill_ms_2core",
    "gen_ms_2core",
    "fwd_ms_per_pos_1core",
    "fwd_ms_per_pos_2core",
    "tokenizer",
    "model",
    "prompts_file",
]


def parse_kv(text: str) -> dict:
    return dict(re.findall(r"(\w+)=([^\s]+)", text))


def timestamp_from_filename(fname: str) -> str:
    m = re.search(r"serial_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})\.log$", fname)
    if not m:
        return ""
    y, mo, d, h, mi, s = m.groups()
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}"


def parse_log(path: str):
    fname = os.path.basename(path)
    ts = timestamp_from_filename(fname)

    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    tokenizer = ""
    model = ""
    default_kernel = ""
    prompts_file = ""
    bench_by_kernel = {}  # kernel -> {1: dict, 2: dict}
    results = []
    kernels_summary = {}

    for line in lines:
        m_tok = re.search(r"gomulu tokenizer:\s*(\S+)", line)
        if m_tok:
            tokenizer = m_tok.group(1)
            continue

        m_mod = re.search(r"\bllm:\s*model:\s*(.+)$", line)
        if m_mod:
            model = m_mod.group(1).strip()
            continue

        m_dk = re.search(r"ternary cekirdek:\s*(\w+)", line)
        if m_dk:
            default_kernel = m_dk.group(1).strip()
            continue

        m_suite = re.search(r"^LLM_SUITE:\s*(.+)$", line)
        if m_suite:
            kv = parse_kv(m_suite.group(1))
            prompts_file = kv.get("prompts", prompts_file)
            continue

        m_bench = re.search(r"^LLM_BENCH:\s*(.+)$", line)
        if m_bench:
            kv = parse_kv(m_bench.group(1))
            k = kv.get("kernel") or default_kernel or "unknown"
            cores = int(kv.get("cores", "0"))
            bench_by_kernel.setdefault(k, {})[cores] = kv
            continue

        m_res = re.search(r"^LLM_BENCH_RESULT:\s*(.+)$", line)
        if m_res:
            kv = parse_kv(m_res.group(1))
            results.append(kv)
            continue

        m_kern = re.search(r"^LLM_BENCH_KERNELS:\s*(.+)$", line)
        if m_kern:
            kernels_summary = parse_kv(m_kern.group(1))
            continue

    line_name = "B" if tokenizer == "tok_lineB.bin" else ("A" if tokenizer == "tok_v8k.bin" else "?")

    rows = []
    for res in results:
        k = res.get("kernel") or default_kernel or "unknown"
        per_core = bench_by_kernel.get(k, {})
        c1 = per_core.get(1, {})
        c2 = per_core.get(2, {})
        tok_1 = c1.get("tok_per_s", "")
        tok_2 = c2.get("tok_per_s", "")
        rows.append({
            "log_start": ts,
            "log_file": fname,
            "line": line_name,
            "kernel": k,
            "tok_per_s": tok_2 or tok_1,
            "tok_per_s_1core": tok_1,
            "tok_per_s_2core": tok_2,
            "speedup": res.get("speedup", ""),
            "tokens_identical": res.get("tokens_identical", ""),
            "pie_status": res.get("pie_status", kernels_summary.get("pie_status", "")),
            "tmac_tok_per_s": kernels_summary.get("tmac_tok_per_s", ""),
            "pie_tok_per_s": kernels_summary.get("pie_tok_per_s", ""),
            "pie_vs_tmac": kernels_summary.get("pie_vs_tmac", ""),
            "n_prompt": c2.get("n_prompt", c1.get("n_prompt", "")),
            "n_gen": c2.get("n_gen", c1.get("n_gen", "")),
            "prefill_ms_1core": c1.get("prefill_ms", ""),
            "gen_ms_1core": c1.get("gen_ms", ""),
            "prefill_ms_2core": c2.get("prefill_ms", ""),
            "gen_ms_2core": c2.get("gen_ms", ""),
            "fwd_ms_per_pos_1core": c1.get("fwd_ms_per_pos", ""),
            "fwd_ms_per_pos_2core": c2.get("fwd_ms_per_pos", ""),
            "tokenizer": tokenizer,
            "model": model,
            "prompts_file": prompts_file,
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default=DEFAULT_GLOB)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "esp_bench.csv"))
    args = ap.parse_args()

    paths = sorted(glob.glob(args.glob))
    all_rows = []
    for p in paths:
        all_rows.extend(parse_log(p))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(all_rows)

    print(f"{len(paths)} logdan {len(all_rows)} satır yazıldı -> {args.out}")


if __name__ == "__main__":
    main()
