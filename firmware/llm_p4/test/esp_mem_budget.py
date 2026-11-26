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

Satirlar: her yapilandirma (ternary = test seti, demo = interaktif + WiFi) ve her seq_len icin
bir satir (dosyadaki seq_len, firmware ust siniri ve birkac ara deger).
Yukleme yolu (app_main.c): model esp_partition_read ile PSRAM'e TAMAMEN okunur; 32 MB flash'ta
model bolumu 16 MB'i astigi icin 24-bit MMU eslemesi (mmap) kullanilmaz, kismi kopya da yok:
PSRAM'e sigmazsa yukleme hata verir (load_ok=False). demo'da model kopyasi ek olarak
CONFIG_LLM_NET_PSRAM_RESERVE_KB (WiFi/esp_hosted/LWIP/HTTP icin TASARIM rezervi; olcum degil,
kartta acilistaki "bos bellek" satirlariyla dogrulanacak) kadar PSRAM'i bos birakir.

Kullanim: python firmware/llm_p4/test/esp_mem_budget.py [--bin ...] [--label ...]
v4 dosyalari (grup olcegi / int8 katmanlar) da okunur; ek sutunlar: format_version, group_size,
int8_layers, group_scale_dtype (fp32/fp16), group_scale_extra_bytes (satir basi olcege gore), int8_layers_extra_bytes (ternary'ye gore).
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
    """v3 ve v4 (export_llama2c.py TERNARY_V4_FORMAT: grup olcegi + katman basi int8) basligi."""
    with open(path, "rb") as f:
        h = f.read(256)
    magic, version = struct.unpack_from("<Ii", h, 0)
    assert magic == 0x616B3432 and version in (3, 4), "v3/v4 ternary dosyasi bekleniyor"
    dim, hidden, L, nh, nkv, V, seq = struct.unpack_from("<7i", h, 8)
    shared, wfmt, act, scale, efmt = h[36], h[37], h[38], h[39], h[40]
    layer_bytes, = struct.unpack_from("<I", h, 48)
    group, i8_bytes, lfmt, sdt = 0, 0, [0] * L, 0
    if version == 4:
        group, i8_bytes = struct.unpack_from("<II", h, 52)
        sdt = h[41]   # grup olcegi: 0 fp32, 1 fp16
        lfmt = list(h[128:128 + L])
    # satir basi olcekli ternary katmanin boyutu (grup olceginin ek maliyetini ayirmak icin)
    kv_dim = nkv * (dim // nh)
    shapes = [(dim, dim), (kv_dim, dim), (kv_dim, dim), (dim, dim), (hidden, dim), (dim, hidden), (hidden, dim)]
    row_layer = sum(4 * o + o * i // 4 for o, i in shapes)
    n8 = sum(lfmt)
    return dict(dim=dim, hidden=hidden, L=L, nh=nh, nkv=nkv, V=V, seq=seq, shared=shared, act=act,
                layer_bytes=layer_bytes, version=version, group=group, int8_layer_bytes=i8_bytes,
                scale_dtype=("fp16" if sdt else "fp32") if group else "",
                int8_layers=[l for l in range(L) if lfmt[l]],
                layers_total=(L - n8) * layer_bytes + n8 * i8_bytes,
                group_scale_extra=(L - n8) * (layer_bytes - row_layer),
                int8_extra=n8 * (i8_bytes - layer_bytes))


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


def budget_rows(args, h, cfg, cname, build_dir, parts, flash, table_end, m_off, m_size, file_bytes, d, max_prompt,
                stamp):
    dim, hid, L, V, hs, kv_dim, maxd = d["dim"], d["hid"], d["L"], d["V"], d["hs"], d["kv_dim"], d["maxd"]
    norms, emb, layers, tmac, tok_heap, gram, psram = (d["norms"], d["emb"], d["layers"], d["tmac"], d["tok_heap"],
                                                       d["gram"], d["psram"])
    cap = int(cfg.get("CONFIG_LLM_SEQ_LEN_CAP", 0))
    llm_res = int(cfg.get("CONFIG_LLM_PSRAM_RESERVE_KB", 0)) * 1024
    net_res = int(cfg.get("CONFIG_LLM_NET_PSRAM_RESERVE_KB", 0)) * 1024 \
        if cfg.get("CONFIG_LLM_APP_MODE_INTERACTIVE") == "y" else 0
    reserve = llm_res + net_res
    max_new = int(cfg.get("CONFIG_LLM_MAX_NEW", 0))
    app_path = os.path.join(FW, build_dir, "llm_p4.bin")
    app_bin = os.path.getsize(app_path) if os.path.exists(app_path) else ""
    seqs = [int(x) for x in args.seq.split(",")] if args.seq else sorted({h["seq"], cap or h["seq"], 256, 192, 160, 96})
    rows = []
    for seq in seqs:
        kv = 2 * L * seq * kv_dim * 4
        # dahili RAM tercihli (llm_alloc_fast) kucuk tamponlar
        fast = (4 * dim * 4 + 2 * hid * 4 + 2 * kv_dim * 4 + h["nh"] * seq * 4 + V * 4 + maxd
                + (hs // 2) * 4 + hs * 4 + tmac)
        # PSRAM: KV once ayrilir, sonra kopya (rezerv kadar bos birakilarak), sonra tokenizer + gramer
        # firmware: KV once, sonra tam kopya (esp_partition_read); rezerv = LLM + ag
        free_for_copy = psram - kv - reserve
        load_ok = free_for_copy >= file_bytes
        copied = file_bytes if load_ok else 0
        psram_used = kv + copied + tok_heap + gram
        rows.append(dict(
            timestamp=stamp, config=cname, model_bin=os.path.basename(args.bin), dim=dim, hidden_dim=hid, n_layers=L,
            vocab=V, kv_dim=kv_dim, seq_len=seq, is_fw_cap=seq == cap, file_seq_len=h["seq"],
            weights_bytes=file_bytes, weights_MiB=f"{file_bytes / MiB:.3f}",
            emb_int8_bytes=emb, layers_ternary_bytes=layers, norms_bytes=norms,
            kv_cache_bytes=kv, kv_cache_MiB=f"{kv / MiB:.3f}",
            runstate_internal_bytes=fast, tmac_table_bytes=tmac,
            tokenizer_heap_bytes=tok_heap, grammar_table_bytes=gram, psram_reserve_bytes=reserve, llm_reserve_bytes=llm_res, net_reserve_bytes=net_res,
            psram_bytes=psram, psram_used_bytes=psram_used, psram_used_MiB=f"{psram_used / MiB:.3f}",
            psram_free_after_load_bytes=psram - psram_used,
            load_path="esp_partition_read->PSRAM (tam kopya)", load_ok=load_ok,
            copied_to_psram_bytes=copied, all_weights_in_psram=load_ok,
            llm_reserve_covers_tok_grammar=llm_res >= tok_heap + gram,
            flash_bytes=flash, partition_table_end=table_end, table_fits_flash=table_end <= flash,
            model_partition_offset=m_off, model_partition_end=m_off + m_size,
            model_end_addr=m_off + file_bytes, model_crosses_16MiB=m_off + file_bytes > 16 * MiB,
            mmap_24bit_window_bytes=max(0, 16 * MiB - m_off),
            model_partition_bytes=parts["model"][1], model_fits_partition=file_bytes <= parts["model"][1],
            app_partition_bytes=parts["factory"][1], app_bin_bytes=app_bin,
            app_fits_partition=(app_bin <= parts["factory"][1]) if app_bin != "" else "",
            max_prompt_tokens=max_prompt, max_new=max_new,
            max_prompt_plus_new_fits=(seq >= max_prompt + max_new - 1) if max_prompt != "" else "",
            format_version=h["version"], group_size=h["group"], group_scale_dtype=h["scale_dtype"],
            int8_layers=" ".join(map(str, h["int8_layers"])),
            group_scale_extra_bytes=h["group_scale_extra"], int8_layers_extra_bytes=h["int8_extra"],
            label=args.label,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QA4_v8k_L24_e16_t2.bin"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192_v4/tokenizer.bin"))
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--configs", default="ternary,demo",
                    help="ternary = defaults+ternary, demo = defaults+ternary+demo")
    ap.add_argument("--partitions", default=os.path.join(FW, "partitions.csv"))
    ap.add_argument("--psram_mib", type=float, default=32)
    ap.add_argument("--flash_mib", type=float, default=32)
    ap.add_argument("--seq", default="", help="virgulle seq_len listesi (varsayilan: dosya, ust sinir, ara degerler)")
    ap.add_argument("--prompts", default=os.path.join(FW, "models/prompts_v8k.txt"),
                    help="gomulu prompt id dosyasi (en uzun prompt icin)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/esp_mem_budget.csv"))
    ap.add_argument("--label", default="", help="satir etiketi (ör. group128, int8L0_23)")
    args = ap.parse_args()

    h = read_header(args.bin)
    parts = read_partitions(args.partitions)
    flash = int(args.flash_mib * MiB)
    table_end = max(o + z for o, z in parts.values())
    m_off, m_size = parts["model"]
    file_bytes = os.path.getsize(args.bin)

    dim, hid, L, V = h["dim"], h["hidden"], h["L"], h["V"]
    hs = dim // h["nh"]
    kv_dim = h["nkv"] * hs
    maxd = max(dim, hid)
    norms = (2 * L + 1) * dim * 4
    emb = V * dim + V * 4
    layers = h["layers_total"]   # v3: L * layer_bytes; v4: katman bicimine gore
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

    rows = []
    stamp = datetime.now().isoformat(timespec="seconds")
    files = {"ternary": ["sdkconfig.defaults", "sdkconfig.defaults.ternary"],
             "demo": ["sdkconfig.defaults", "sdkconfig.defaults.ternary", "sdkconfig.defaults.demo"]}
    builds = {"ternary": "build_t", "demo": "build_demo"}
    for cname in args.configs.split(","):
        cfg = {}
        for fn in files[cname]:
            cfg.update(read_kconfig(os.path.join(FW, fn)))
        rows += budget_rows(args, h, cfg, cname, builds[cname], parts, flash, table_end, m_off, m_size, file_bytes,
                            dict(dim=dim, hid=hid, L=L, V=V, hs=hs, kv_dim=kv_dim, maxd=maxd, norms=norms, emb=emb,
                                 layers=layers, tmac=tmac, tok_heap=tok_heap, gram=gram, psram=psram),
                            max_prompt, stamp)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fields = list(rows[0].keys())
    old_rows, old_fields = [], []
    if os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            old_fields, old_rows = list(r.fieldnames or []), list(r)
    if old_fields and old_fields != fields:
        # sutunlar degisti (eski surum satirlari): birlesik baslikla yeniden yaz, eski satirlar korunur
        union = old_fields + [k for k in fields if k not in old_fields]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=union, restval="")
            w.writeheader()
            w.writerows(old_rows + rows)
    else:
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if not old_fields:
                w.writeheader()
            w.writerows(rows)
    print(f"model {os.path.basename(args.bin)}: {file_bytes / MiB:.2f} MiB (emb {emb / MiB:.2f}, katmanlar "
          f"{layers / MiB:.2f}, norm {norms / 1024:.1f} KiB); bolum {parts['model'][1] / MiB:.2f} MiB; "
          f"bolum tablosu sonu 0x{table_end:X} / flash {flash / MiB:.0f} MiB; model sonu 0x{m_off + file_bytes:X} "
          f"(16 MiB {'ustu: mmap yok, esp_partition_read' if m_off + file_bytes > 16 * MiB else 'alti'})")
    if h["version"] == 4:
        print(f"v4: grup {h['group']} ({h['scale_dtype'] or '-'} olcek), int8 katmanlar {h['int8_layers']}; grup olcegi ek {h['group_scale_extra'] / MiB:.2f} MiB, "
              f"int8 katman ek {h['int8_extra'] / MiB:.2f} MiB")
    print(f"dahili RAM (tercih): TMAC tablosu {tmac / 1024:.0f} KiB; tokenizer {tok_heap / 1024:.0f} KiB, "
          f"gramer {gram / 1024:.0f} KiB (PSRAM)")
    print(f"{'config':8s} {'seq':>5} {'KV MiB':>7} {'rezerv KiB':>10} {'PSRAM kul. MiB':>14} {'bos KiB':>8} "
          f"yukleme  app bin")
    for r in rows:
        print(f"{r['config']:8s} {r['seq_len']:>5} {r['kv_cache_MiB']:>7} {r['psram_reserve_bytes'] // 1024:>10} "
              f"{r['psram_used_MiB']:>14} {r['psram_free_after_load_bytes'] // 1024:>8} "
              f"{'OK  ' if r['load_ok'] else 'HATA'}     {r['app_bin_bytes']}"
              f"{'  <- firmware ust siniri' if r['is_fw_cap'] else ''}")
    print(f"yazildi: {args.out}")


if __name__ == "__main__":
    main()
