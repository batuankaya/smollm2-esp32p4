"""runt.c cekirdek birim testi (export/c_ref/test_ternary_kernel.c) -> results/ternary_kernel_test.csv

Tam modelde int8 aktivasyon yuvarlamasi minik fp32 farklarini buyuttugu icin (bkz.
compare_ternary_c.py'deki fp32-fp64 tabani) C ile Python logit'leri birebir ayni olamaz.
Bu test o etkiyi ayirir: AYNI x girdisi ile
  * quantize_act  : C'nin q (int8) ve x_s'i train/ternary.act_quant_int8 ile BIREBIR ayni mi
  * matmul_ternary: C'nin y'si, tamsayi toplam (int64) * (x_s * w_s) ile BIREBIR ayni mi;
                    BitLinear'in F.linear(q*x_s, T*w_s) sonucuna gore max goreli fark
  * pack/unpack   : export_llama2c.pack_ternary ile paketlenen agirlik C'de dogru cozuluyor mu
                    (y birebir esitse dogrudur)
  * yarim (x.5) durumlari: rintf (C) == torch.round; roundf kullanilsaydi kac eleman farkli olurdu
  * v4 grup olcegi (mode=group, G=64/128; 576 % 128 != 0 -> kisa son grup): C'nin y'si, Python
    tamsayi referansiyla (grup basi int64 toplam, fp32'de g = 0..ng-1 SIRAYLA
    sum += acc_g * w_s[g], y = sum * x_s; group_ref_int) BIREBIR ayni mi
  * v4 int8 katman (mode=int8): y = (float)acc * (x_s * w_s) BIREBIR
Durumlar: rastgele normal, tam yarimli (x/x_s = k+0.5), aykiri degerli, cok kucuk (eps
sinirinda), sifir vektor.

  python eval/test_ternary_kernel.py
"""
import csv
import os
import struct
import subprocess
import sys
from datetime import datetime

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "export"))
from export_llama2c import pack_ternary  # noqa: E402
from ternary import act_quant_int8  # noqa: E402

EXE = os.path.join(ROOT, "export/c_ref/test_ternary_kernel" + (".exe" if os.name == "nt" else ""))


def cases(n, g):
    out = []
    for i in range(6):
        out.append(("normal", torch.randn(n, generator=g) * (0.1 + i)))
    for i in range(4):   # x_s = 1 tam; x/x_s = k + 0.5 -> her eleman bir esitlik (tie)
        k = torch.randint(-127, 127, (n,), generator=g).float()
        x = k + 0.5
        x[0] = 127.0
        x[1] = -127.0
        out.append(("ties", x))
    x = torch.randn(n, generator=g)
    x[5] = 80.0
    out.append(("outlier", x))
    out.append(("tiny", torch.randn(n, generator=g) * 1e-6))   # max|x|/127 < eps -> x_s = eps
    out.append(("zero", torch.zeros(n)))
    return out


def run(n, d, seed, rows, stamp):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-1, 2, (d, n), generator=g).to(torch.int8)
    s = (torch.rand(d, generator=g) * 0.05 + 0.001).float()
    cs = cases(n, g)
    tmp = os.path.join(ROOT, "checkpoints/export/tmp")
    os.makedirs(tmp, exist_ok=True)
    fin, fout = os.path.join(tmp, "kt_in.bin"), os.path.join(tmp, "kt_out.bin")
    with open(fin, "wb") as f:
        f.write(struct.pack("<3i", n, d, len(cs)))
        f.write(s.numpy().astype("<f4").tobytes())
        f.write(pack_ternary(t).numpy().tobytes())
        for _, x in cs:
            f.write(x.numpy().astype("<f4").tobytes())
    subprocess.run([EXE, fin, fout], check=True)
    raw = open(fout, "rb").read()
    o = 0
    W = t.float() * s[:, None]
    for name, x in cs:
        xs_c = np.frombuffer(raw, "<f4", 1, o)[0]; o += 4
        q_c = np.frombuffer(raw, np.int8, n, o); o += n
        y_c = np.frombuffer(raw, "<f4", d, o); o += 4 * d
        y2_c = np.frombuffer(raw, "<f4", d, o); o += 4 * d
        q, xs = act_quant_int8(x[None])
        q, xs = q[0], xs[0, 0]
        acc = (q.to(torch.int64)[None, :] * t.to(torch.int64)).sum(1)
        y_int = (acc.float() * (xs * s)).numpy()                       # C'nin tanimi, torch'ta
        y_bl = torch.nn.functional.linear((q * xs)[None], W)[0].numpy()  # BitLinear (fp32 toplam)
        y_f = torch.nn.functional.linear(x[None], W)[0].numpy()
        v = (x / xs).numpy()
        roundf = np.clip(np.sign(v) * np.floor(np.abs(v) + 0.5), -128, 127)
        n_tie_diff = int((roundf != q.numpy()).sum())
        denom = np.abs(y_bl).max() + 1e-30
        r = dict(timestamp=stamp, n=n, d=d, case=name,
                 q_equal=bool(np.array_equal(q_c, q.numpy().astype(np.int8))),
                 xs_equal=bool(xs_c == np.float32(xs.item())),
                 y_int_bitexact=bool(np.array_equal(y_c, y_int)),
                 max_rel_diff_vs_bitlinear=f"{np.abs(y_c - y_bl).max() / denom:.3g}",
                 fp32path_max_rel_diff=f"{np.abs(y2_c - y_f).max() / (np.abs(y_f).max() + 1e-30):.3g}",
                 n_elems_roundf_would_differ=n_tie_diff)
        rows.append(r)
        print(r)


def group_ref_int(acc, ws, xs):
    """v4 grup cekirdeginin TANIMI (runt.c matmul_ternary_grp = firmware llm.c), numpy fp32'de
    AYNI SIRAYLA: sum = 0; g = 0..ng-1: sum = sum + float32(acc[:, g]) * ws[:, g]; y = sum * x_s.
    acc: (d, ng) int64 (tam), ws: (d, ng) float32, xs: float32."""
    acc32 = acc.astype(np.float32)            # |acc| <= 128*G < 2^24: tam
    s = np.zeros(acc.shape[0], np.float32)
    for g in range(acc.shape[1]):
        s = (s + acc32[:, g] * ws[:, g]).astype(np.float32)
    return (s * np.float32(xs)).astype(np.float32)


def run_v4(n, d, seed, rows, stamp, mode, G=0):
    """v4 cekirdekleri: mode='group' (grup olcegi G) ya da 'int8' (int8 katman)."""
    g = torch.Generator().manual_seed(seed)
    cs = cases(n, g)
    tmp = os.path.join(ROOT, "checkpoints/export/tmp")
    os.makedirs(tmp, exist_ok=True)
    fin, fout = os.path.join(tmp, f"kt_{mode}_in.bin"), os.path.join(tmp, f"kt_{mode}_out.bin")
    if mode in ("group", "group_fp16", "group_fp16_all"):
        ng = -(-n // G)
        t = torch.randint(-1, 2, (d, n), generator=g).to(torch.int8)
        sg = (torch.rand(d, ng, generator=g) * 0.05 + 0.001).float()
        if mode == "group":
            payload = sg.numpy().astype("<f4").tobytes()
            args = ["group", str(G)]
        else:
            if mode == "group_fp16_all":
                # TUM pozitif sonlu fp16 desenleri (0x0001..0x7bff: alt-normaller dahil) birer olcek
                bits = torch.arange(1, 0x7C00, dtype=torch.int32)
                assert d * ng >= len(bits)
                allb = torch.cat([bits, bits[: d * ng - len(bits)]]).to(torch.int16)
                h = allb.view(torch.float16).reshape(d, ng)
            else:
                sg[:4] = torch.tensor([1e-5, 3e-7, 6e-5, 2.0])[:, None]   # alt-normal / sinir degerleri
                h = sg.to(torch.float16)
            sg = h.float()                         # Python'un gordugu deger = fp16 -> fp32 (TAM)
            payload = h.contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
            args = ["group", str(G), "fp16"]
        W = t.float() * sg.repeat_interleave(G, dim=1)[:, :n]
        payload += pack_ternary(t).numpy().tobytes()
    else:
        t = torch.randint(-127, 128, (d, n), generator=g).to(torch.int8)
        sg = (torch.rand(d, generator=g) * 0.01 + 1e-4).float()
        W = t.float() * sg[:, None]
        payload = sg.numpy().astype("<f4").tobytes() + t.numpy().tobytes()
        args = ["int8"]
    with open(fin, "wb") as f:
        f.write(struct.pack("<3i", n, d, len(cs)))
        f.write(payload)
        for _, x in cs:
            f.write(x.numpy().astype("<f4").tobytes())
    subprocess.run([EXE, fin, fout] + args, check=True)
    raw = open(fout, "rb").read()
    o = 0
    for name, x in cs:
        xs_c = np.frombuffer(raw, "<f4", 1, o)[0]; o += 4
        q_c = np.frombuffer(raw, np.int8, n, o); o += n
        y_c = np.frombuffer(raw, "<f4", d, o); o += 4 * d
        y2_c = np.frombuffer(raw, "<f4", d, o); o += 4 * d
        q, xs = act_quant_int8(x[None])
        q, xs = q[0], xs[0, 0]
        prod = q.to(torch.int64)[None, :] * t.to(torch.int64)          # (d, n) tam
        if mode.startswith("group"):
            acc = torch.nn.functional.pad(prod, (0, ng * G - n)).reshape(d, ng, G).sum(-1).numpy()
            y_int = group_ref_int(acc, sg.numpy().astype(np.float32), np.float32(xs.item()))
        else:
            y_int = (prod.sum(1).float() * (xs * sg)).numpy()              # C: (float)acc * (x_s * w_s)
        y_bl = torch.nn.functional.linear((q * xs)[None], W)[0].numpy()
        y_f = torch.nn.functional.linear(x[None], W)[0].numpy()
        denom = np.abs(y_bl).max() + 1e-30
        r = dict(timestamp=stamp, n=n, d=d, case=name,
                 q_equal=bool(np.array_equal(q_c, q.numpy().astype(np.int8))),
                 xs_equal=bool(xs_c == np.float32(xs.item())),
                 y_int_bitexact=bool(np.array_equal(y_c, y_int)),
                 max_rel_diff_vs_bitlinear=f"{np.abs(y_c - y_bl).max() / denom:.3g}",
                 fp32path_max_rel_diff=f"{np.abs(y2_c - y_f).max() / (np.abs(y_f).max() + 1e-30):.3g}",
                 n_elems_roundf_would_differ="", mode=mode, group=G)
        rows.append(r)
        print(r)


def main():
    rows, stamp = [], datetime.now().isoformat(timespec="seconds")
    run(576, 1536, 0, rows, stamp)
    run(1536, 576, 1, rows, stamp)
    for r in rows:
        r.update(mode="row", group=0)
    # v4: grup olcegi (576 % 128 = 64 -> kisa son grup) ve int8 katman
    run_v4(576, 1536, 2, rows, stamp, "group", 128)
    run_v4(1536, 576, 3, rows, stamp, "group", 128)
    run_v4(576, 1536, 4, rows, stamp, "group", 64)
    # fp16 grup olcekleri (half_to_float): rastgele + alt-normal; ve tum pozitif sonlu fp16 desenleri
    run_v4(576, 1536, 7, rows, stamp, "group_fp16", 128)
    run_v4(1536, 576, 8, rows, stamp, "group_fp16", 128)
    run_v4(576, 6352, 9, rows, stamp, "group_fp16_all", 128)
    run_v4(576, 1536, 5, rows, stamp, "int8")
    run_v4(1536, 576, 6, rows, stamp, "int8")
    out = os.path.join(ROOT, "results/ternary_kernel_test.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ok = all(r["q_equal"] and r["xs_equal"] and r["y_int_bitexact"] for r in rows)
    print(f"{'GECTI' if ok else 'BASARISIZ'}: {sum(r['q_equal'] and r['xs_equal'] and r['y_int_bitexact'] for r in rows)}"
          f"/{len(rows)} durum birebir; yazildi: {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
