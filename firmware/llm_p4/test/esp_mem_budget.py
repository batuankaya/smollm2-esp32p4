#!/usr/bin/env python3
"""ESP32-P4 bellek butcesi (ternary v3 model, flash bolumu modu) -> results/esp_mem_budget.csv

Hicbir boyut elle yazilmaz: model boyutlari .bin basligindan, tokenizer/gramer boyutlari
dosyalardan, bolum boyutlari partitions.csv'den, firmware ayarlari (seq_len ust siniri,
PSRAM rezervi, max_new) sdkconfig.defaults.ternary'den okunur. Firmware'in yaptigi
ayirmalar llm.c ile ayni formullerle hesaplanir (malloc_run_state_ternary, build_ternary,
build_tokenizer_from_buffer, cg_load_buffer). ESP32-P4 isaretcileri 4 bayt.

Donanim sabitleri (parametre): --psram_mib 32 (Waveshare ESP32-P4-WIFI6), --flash_mib 32.
Not: IDF'in kendi PSRAM kullanimi (birkac KB) ve heap parcalanmasi dahil degil; rezerv
(CONFIG_LLM_PSRAM_RESERVE_KB) bunun icin birakilir. Gercek degerler kartta acilista
"bos bellek" satirlarinda yazilir.

Satirlar: her seq_len icin bir satir (dosyadaki seq_len, firmware ust siniri ve birkac
ara deger). copied_bytes: llm.c'nin secegi PSRAM kopyasi (hepsi ya da katman sinirinda on ek);
flash_read_per_token: her token'da flash'tan (mmap) okunacak bayt.

Kullanim: python firmware/llm_p4/test/esp_mem_budget.py [--bin ...] [--app_bin build_t/llm_p4.bin]
"""
import argparse
import csv
import os
import re
import struct
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(FW))
MiB = 1 << 20
PTR = 4  # ESP32-P4 (RV32)


def read_header(path):
    with open(path, "rb") as f:
        h = f.read(256)
    magic, version = struct.unpack_from("<Ii", h, 0)
    assert magic == 0x616B3432 and version == 3, "v3 ternary dosyasi bekleniyor"
    dim, hidden, L, nh, nkv, V, seq = struct.unpack_from("<7i", h, 8)
    shared, wfmt, act, scale, efmt = h[36], h[37], h[38], h[39], h[40]
    layer_bytes, = struct.unpack_from("<I", h, 48)
    return dict(dim=dim, hidden=hidden, L=L, nh=nh, nkv=nkv, V=V, seq=seq, shared=shared, act=act,
                layer_bytes=layer_bytes)


def parse_size(tok):
    tok = tok.strip()
    m = re.fullmatch(r"(\d+)([KM])", tok, re.I)
    if m:
        return int(m.group(1)) * (1024 if m.group(2).upper() == "K" else MiB)
    return int(tok, 0)


def read_partitions(path):
    parts, off = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.split("#")[0].strip()
        if not line:
            continue
        f = [x.strip() for x in line.split(",")]
        name, offset, size = f[0], f[3], f[4]
        start = parse_size(offset) if offset else off
        if f[1] == "app" and start % 0x10000:
            start = (start + 0xFFFF) & ~0xFFFF
        sz = parse_size(size)
        parts[name] = (start, sz)
        off = start + sz
    return parts


def read_kconfig(path):
    cfg = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"(CONFIG_\w+)=(.*)", line.strip())
        if m:
            cfg[m.group(1)] = m.group(2).strip('"')
    return cfg


def grammar_table_bytes(path):
    with open(path, "rb") as f:
        b = f.read(24)
    assert b[:4] == b"CJG1"
    n_states, n_classes, start, elem, meta = struct.unpack_from("<5i", b, 4)
    return (n_states + 1) * n_classes * elem


def tokenizer_heap(path, V):
    size = os.path.getsize(path)
    # vocab (ptr) + scores (f32) + lens (int) + arena (size + V); sorted_vocab yalnizca encode'da (ternary'de yok)
    return V * PTR + V * 4 + V * 4 + size + V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QA_v8k_L24_t2.bin"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192/tokenizer.bin"))
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--defaults", default=os.path.join(FW, "sdkconfig.defaults.ternary"))
    ap.add_argument("--partitions", default=os.path.join(FW, "partitions.csv"))
    ap.add_argument("--app_bin", default=os.path.join(FW, "build_t/llm_p4.bin"))
    ap.add_argument("--psram_mib", type=float, default=32)
    ap.add_argument("--flash_mib", type=float, default=32)
    ap.add_argument("--seq", default="", help="virgulle seq_len listesi (varsayilan: dosya, ust sinir, ara degerler)")
    ap.add_argument("--prompts", default=os.path.join(FW, "models/prompts_v8k.txt"),
                    help="gomulu prompt id dosyasi (en uzun prompt icin)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/esp_mem_budget.csv"))
    args = ap.parse_args()

    h = read_header(args.bin)
    cfg = read_kconfig(args.defaults)
    cap = int(cfg.get("CONFIG_LLM_SEQ_LEN_CAP", 0))
    reserve = int(cfg.get("CONFIG_LLM_PSRAM_RESERVE_KB", 0)) * 1024
    max_new = int(cfg.get("CONFIG_LLM_MAX_NEW", 0))
    parts = read_partitions(args.partitions)
    file_bytes = os.path.getsize(args.bin)

    dim, hid, L, V = h["dim"], h["hidden"], h["L"], h["V"]
    hs = dim // h["nh"]
    kv_dim = h["nkv"] * hs
    maxd = max(dim, hid)
    norms = (2 * L + 1) * dim * 4
    emb = V * dim + V * 4
    layers = L * h["layer_bytes"]
    wcls = 0 if h["shared"] else emb
    assert 256 + norms + emb + layers + wcls == file_bytes, "dosya boyutu basliktan hesaplananla uyusmuyor"
    layers_off = 256 + norms + emb

    tmac = (maxd // 4) * 256 * 2
    tok_heap = tokenizer_heap(args.tokenizer_bin, V)
    gram = grammar_table_bytes(args.grammar_bin)
    psram = int(args.psram_mib * MiB)
    max_prompt = ""
    if os.path.exists(args.prompts):
        lines = [l for l in open(args.prompts, encoding="ascii") if l.strip() and not l.startswith("#")]
        max_prompt = max(len(l.replace(",", " ").split()) for l in lines)
    app_bin = os.path.getsize(args.app_bin) if os.path.exists(args.app_bin) else ""

    seqs = [int(s) for s in args.seq.split(",")] if args.seq else sorted({h["seq"], cap or h["seq"], 256, 192, 160, 96})
    rows = []
    stamp = datetime.now().isoformat(timespec="seconds")
    for seq in seqs:
        kv = 2 * L * seq * kv_dim * 4
        # dahili RAM tercihli (llm_alloc_fast) kucuk tamponlar
        fast = (4 * dim * 4 + 2 * hid * 4 + 2 * kv_dim * 4 + h["nh"] * seq * 4 + V * 4 + maxd
                + (hs // 2) * 4 + hs * 4 + tmac)
        # PSRAM: KV once ayrilir, sonra kopya (rezerv kadar bos birakilarak), sonra tokenizer + gramer
        free_for_copy = psram - kv - reserve
        if free_for_copy >= file_bytes:
            copied = file_bytes
        else:
            copied = 0
            for k in range(L, -1, -1):
                b = layers_off + k * h["layer_bytes"]
                if b <= free_for_copy:
                    copied = b
                    break
        psram_used = kv + copied + tok_heap + gram
        rows.append(dict(
            timestamp=stamp, model_bin=os.path.basename(args.bin), dim=dim, hidden_dim=hid, n_layers=L,
            vocab=V, kv_dim=kv_dim, seq_len=seq, is_fw_cap=seq == cap, file_seq_len=h["seq"],
            weights_bytes=file_bytes, weights_MiB=f"{file_bytes / MiB:.3f}",
            emb_int8_bytes=emb, layers_ternary_bytes=layers, norms_bytes=norms,
            kv_cache_bytes=kv, kv_cache_MiB=f"{kv / MiB:.3f}",
            runstate_internal_bytes=fast, tmac_table_bytes=tmac,
            tokenizer_heap_bytes=tok_heap, grammar_table_bytes=gram, psram_reserve_bytes=reserve,
            psram_bytes=psram, psram_used_bytes=psram_used, psram_used_MiB=f"{psram_used / MiB:.3f}",
            psram_free_after_load_bytes=psram - psram_used,
            copied_to_psram_bytes=copied, all_weights_in_psram=copied == file_bytes,
            flash_read_per_token_bytes=file_bytes - copied,
            reserve_covers_tok_grammar=reserve >= tok_heap + gram,
            model_partition_bytes=parts["model"][1], model_fits_partition=file_bytes <= parts["model"][1],
            app_partition_bytes=parts["factory"][1], app_bin_bytes=app_bin,
            max_prompt_tokens=max_prompt, max_new=max_new,
            max_prompt_plus_new_fits=(seq >= max_prompt + max_new - 1) if max_prompt != "" else "",
        ))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"model {os.path.basename(args.bin)}: {file_bytes / MiB:.2f} MiB (emb {emb / MiB:.2f}, katmanlar "
          f"{layers / MiB:.2f}, norm {norms / 1024:.1f} KiB); bolum {parts['model'][1] / MiB:.2f} MiB; "
          f"app bin {app_bin} / bolum {parts['factory'][1]}")
    print(f"dahili RAM (tercih): TMAC tablosu {tmac / 1024:.0f} KiB; tokenizer {tok_heap / 1024:.0f} KiB, "
          f"gramer {gram / 1024:.0f} KiB (PSRAM, rezerv {reserve / 1024:.0f} KiB)")
    print(f"{'seq':>5} {'KV MiB':>7} {'PSRAM kul. MiB':>14} {'kopya MiB':>9} {'flash/token MiB':>15} hepsi PSRAM'de")
    for r in rows:
        print(f"{r['seq_len']:>5} {r['kv_cache_MiB']:>7} {r['psram_used_MiB']:>14} "
              f"{r['copied_to_psram_bytes'] / MiB:>9.2f} {r['flash_read_per_token_bytes'] / MiB:>15.2f} "
              f"{r['all_weights_in_psram']}{'  <- firmware ust siniri' if r['is_fw_cap'] else ''}")
    print(f"yazildi: {args.out}")


if __name__ == "__main__":
    main()
