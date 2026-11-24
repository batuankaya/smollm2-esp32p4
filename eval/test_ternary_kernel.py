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


def main():
    rows, stamp = [], datetime.now().isoformat(timespec="seconds")
    run(576, 1536, 0, rows, stamp)
    run(1536, 576, 1, rows, stamp)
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
