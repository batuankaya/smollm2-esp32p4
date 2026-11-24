"""HF Llama (SmolLM2) modelini llama2.c .bin formatina yazar.

Desteklenen formatlar (Karpathy llama2.c export.py'den, MIT):
  --version 0 : "legacy" v0, fp32. export/c_ref/run.c ile okunur.
  --version 2 : "version2", Q8_0 grup quantization (int8 + grup basina fp32
                olcek). export/c_ref/runq.c ile okunur.
  --version 3 : ternary (BitNet b1.58): govde lineerleri 2 bit/agirlik
                (4 trit/bayt) + satir basi fp32 olcek, embedding int8 + satir
                basi fp32 olcek, normlar fp32. --hf bir QAT best/ ya da PTQ
                klasoru olmali (qat_config.json). export/c_ref/runt.c ile
                okunur. Bayt duzeni: asagidaki TERNARY_FORMAT.

Boyutlar (dim, hidden_dim, katman sayisi, head sayilari, vocab) her zaman
modelin config'inden VE agirlik tensorlerinin sekillerinden okunur; hicbiri
sabit yazilmaz. Boylece vocab kucultme (49152 -> ~16k) ve katman budama
sonrasi kaydedilen HF klasoru dogrudan --hf ile verilebilir.

Tasarim notlari (sunum icin)
----------------------------
1) RoPE permutasyonu
   HF Llama'da RoPE "rotate_half" stilindedir: bir head'in 64 boyutu iki yariya
   bolunur ve (j, j+32) ciftleri ayni frekansla dondurulur. SmolLM2 config'inde
   "rope_interleaved": false bunu dogrular. (Meta'nin orijinal agirliklari
   interleaved idi; HF'nin convert_llama_weights_to_hf.py'si q/k satirlarini
   permute() ile yeniden siralayip rotate_half'e uyumlu hale getirmistir.)
   llama2.c run.c ise ardisik ciftleri (2j, 2j+1) dondurur. Iki stil ayni
   frekansi kullanir: cift j icin theta^(-2j/head_size).
   Ters permutasyon: her head icinde yeni satir 2j   = eski satir j,
                                     yeni satir 2j+1 = eski satir j + hs/2.
   Kod: w.view(n_heads, 2, hs/2, dim).transpose(1, 2).reshape(...)
   Bunu hem Wq'ya (n_heads head) hem Wk'ya (n_kv_heads head; GQA) uygulariz.
   q ve k ayni permutasyonla yeniden siralandigi icin q.k nokta carpimi, yani
   attention skorlari degismez. Wv ve Wo'ya dokunulmaz.
   (Karpathy'nin load_hf_model'i Wk icin de n_heads kullanir; GQA'da yanlis.)

2) rope_theta ve rms_norm_eps
   SmolLM2: rope_theta = config'ten okunur (100000), llama2.c'de 10000 sabit.
   - v2: 256 baytlik header'in kullanilmayan dolgu alanina (offset 64) bir
     uzanti yaziyoruz: magic "smx1" (4 bayt), rope_theta (float32),
     rms_norm_eps (float32). Orijinal runq.c dolguyu okumadigi icin dosya yine
     acilir (ama yanlis RoPE ile calisir); bizim runq.c uzantiyi okur, magic
     yoksa 10000 / 1e-5 varsayilanina duser (Karpathy'nin stories dosyalari
     calismaya devam eder).
   - v0: 7 int'lik header'da yer yok. Ancak legacy format zaten
     freq_cis_real/imag (cos/sin) tablolarini iceriyor; orijinal run.c bunlari
     atliyor. Biz bu tablolari HF'nin kendi rotary_emb modulunden (yani gercek
     rope_theta ile, HF ile bit-bit ayni fp32 degerlerle) yaziyoruz ve bizim
     run.c RoPE icin bu tablolari kullaniyor. Eski legacy dosyalarda tablolar
     theta=10000 ile yazildigindan bu yontem geriye de uyumlu.
     rms_norm_eps v0'da saklanamaz; run.c 1e-5 kullanir, script config'teki
     eps 1e-5 degilse v0 export'u reddeder.

3) Tied embedding (paylasilan siniflandirici)
   v0: vocab_size pozitif yazilirsa "paylasilan", negatifse dosyanin sonunda
   ayri bir wcls vardir (llama2.c konvansiyonu). v2: header'da shared_classifier
   bayt bayragi. Paylasim config.tie_word_embeddings VE tensor esitligiyle
   kontrol edilir.

4) max_seq_len
   Header'daki seq_len, C tarafinda KV cache boyutunu belirler
   (n_layers * seq_len * kv_dim * 4 bayt * 2). Config'teki 8192 yerine
   varsayilan 512 yaziyoruz (--max_seq_len ile degisir).

Kullanim:
  python export/export_llama2c.py --version 0 --out checkpoints/export/smollm2_135m_v0.bin
  python export/export_llama2c.py --version 2 --out checkpoints/export/smollm2_135m_q80.bin
  python export/export_llama2c.py --version 3 --hf checkpoints/ptq/A2_v8k_L20_row --out checkpoints/export/ptq_A2_v8k_L20_t2.bin
"""
import argparse
import json
import os
import struct

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

LLAMA2C_MAGIC = 0x616B3432  # "ak42"
EXT_MAGIC = b"smx1"          # bizim header uzantimiz (v2)
EXT_OFFSET = 64              # uzantinin header icindeki konumu (bayt)
C_DEFAULT_EPS = 1e-5         # run.c'deki sabit eps


# -----------------------------------------------------------------------------
# yardimcilar

def serialize_fp32(f, t):
    f.write(t.detach().cpu().contiguous().view(-1).to(torch.float32).numpy().astype("<f4").tobytes())


def serialize_int8(f, t):
    f.write(t.detach().cpu().contiguous().view(-1).numpy().astype(np.int8).tobytes())


def quantize_q80(w, group_size):
    """Karpathy export.py ile ayni: simetrik int8 [-127,127], grup basina olcek."""
    assert w.numel() % group_size == 0
    w = w.float().reshape(-1, group_size)
    wmax = torch.abs(w).max(dim=1).values
    scale = wmax / 127.0
    q = torch.round(w / scale[:, None]).to(torch.int8)
    err = torch.abs(q.float() * scale[:, None] - w).max().item()
    return q, scale, err


def get_rope_theta(cfg):
    theta = getattr(cfg, "rope_theta", None)
    rp = getattr(cfg, "rope_parameters", None) or {}
    if theta is None:
        theta = rp.get("rope_theta")
    if theta is None:
        raise ValueError("config'te rope_theta bulunamadi")
    return float(theta)


def get_rope_type(cfg):
    rp = getattr(cfg, "rope_parameters", None) or {}
    rs = getattr(cfg, "rope_scaling", None) or {}
    return rp.get("rope_type") or rs.get("rope_type") or rs.get("type") or "default"


def permute_reverse(w, n_heads, head_size):
    """HF rotate_half sirasindan llama2.c'nin ardisik cift sirasina.

    w: (n_heads*head_size, in_dim). Her head icinde satirlar
    [0..hs/2-1 | hs/2..hs-1] -> [0, hs/2, 1, hs/2+1, ...] olur.
    """
    out_dim, in_dim = w.shape
    assert out_dim == n_heads * head_size and head_size % 2 == 0
    return (w.reshape(n_heads, 2, head_size // 2, in_dim)
             .transpose(1, 2)
             .reshape(out_dim, in_dim))


# -----------------------------------------------------------------------------
# HF modelini llama2.c'nin bekledigi tensor listesine cevir

def load_hf(path):
    cfg = AutoConfig.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    sd = model.state_dict()

    dim = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv_heads = getattr(cfg, "num_key_value_heads", None) or n_heads
    head_size = dim // n_heads
    hd = getattr(cfg, "head_dim", None)
    assert hd in (None, head_size), f"head_dim={hd} != dim/n_heads={head_size}; llama2.c bunu desteklemez"
    assert dim % n_heads == 0 and n_heads % n_kv_heads == 0
    assert getattr(cfg, "hidden_act", "silu") == "silu"
    assert not getattr(cfg, "attention_bias", False) and not getattr(cfg, "mlp_bias", False)

    layers = model.model.layers
    n_layers = len(layers)
    assert n_layers == cfg.num_hidden_layers, "katman sayisi config ile uyusmuyor"
    emb = sd["model.embed_tokens.weight"]
    vocab_size = emb.shape[0]
    assert vocab_size == cfg.vocab_size, f"embedding satiri {vocab_size} != config.vocab_size {cfg.vocab_size}"
    hidden_dim = sd["model.layers.0.mlp.gate_proj.weight"].shape[0]
    assert hidden_dim == cfg.intermediate_size

    lm_head = sd.get("lm_head.weight", emb)
    shared = bool(getattr(cfg, "tie_word_embeddings", False)) and torch.equal(emb, lm_head)

    L = lambda i, n: sd[f"model.layers.{i}.{n}.weight"]
    w = {
        "tok_embeddings": emb,
        "attention_norm": [L(i, "input_layernorm") for i in range(n_layers)],
        "wq": [permute_reverse(L(i, "self_attn.q_proj"), n_heads, head_size) for i in range(n_layers)],
        "wk": [permute_reverse(L(i, "self_attn.k_proj"), n_kv_heads, head_size) for i in range(n_layers)],
        "wv": [L(i, "self_attn.v_proj") for i in range(n_layers)],
        "wo": [L(i, "self_attn.o_proj") for i in range(n_layers)],
        "ffn_norm": [L(i, "post_attention_layernorm") for i in range(n_layers)],
        "w1": [L(i, "mlp.gate_proj") for i in range(n_layers)],
        "w2": [L(i, "mlp.down_proj") for i in range(n_layers)],
        "w3": [L(i, "mlp.up_proj") for i in range(n_layers)],
        "norm": sd["model.norm.weight"],
        "output": None if shared else lm_head,
    }
    p = dict(dim=dim, hidden_dim=hidden_dim, n_layers=n_layers, n_heads=n_heads,
             n_kv_heads=n_kv_heads, vocab_size=vocab_size, head_size=head_size,
             rope_theta=get_rope_theta(cfg), rope_type=get_rope_type(cfg),
             norm_eps=float(cfg.rms_norm_eps), shared_classifier=shared)
    return model, w, p


def rope_tables(model, seq_len, head_size):
    """HF'nin kendi rotary_emb modulunden cos/sin tablosu: (seq_len, head_size/2).

    HF cos'u [cos(f_0..f_{hs/2-1}), cos(f_0..f_{hs/2-1})] diye iki kez
    birlestirir; ilk yari llama2.c'nin cift-basina tablosudur.
    """
    rot = model.model.rotary_emb
    x = torch.zeros(1, seq_len, head_size, dtype=torch.float32)
    pos = torch.arange(seq_len).unsqueeze(0)
    with torch.no_grad():
        cos, sin = rot(x, pos)
    cos, sin = cos[0, :, : head_size // 2], sin[0, :, : head_size // 2]
    # dogrulama: rotate_half yapisi gercekten iki ozdes yari mi?
    c_full = rot(x, pos)[0][0]
    assert torch.equal(c_full[:, : head_size // 2], c_full[:, head_size // 2:])
    return cos.contiguous(), sin.contiguous()


# -----------------------------------------------------------------------------
# yazicilar

def header_ints(p, seq_len, vocab_sign=1):
    return struct.pack("<7i", p["dim"], p["hidden_dim"], p["n_layers"], p["n_heads"],
                       p["n_kv_heads"], vocab_sign * p["vocab_size"], seq_len)


def legacy_export(model, w, p, path, seq_len):
    """v0: [7 int header][emb][att_norm][wq][wk][wv][wo][ffn_norm][w1][w2][w3]
    [final_norm][cos tablo][sin tablo][wcls (paylasilmiyorsa)] -- hepsi fp32."""
    if abs(p["norm_eps"] - C_DEFAULT_EPS) > 1e-12:
        raise SystemExit(f"rms_norm_eps={p['norm_eps']} != 1e-5; v0 header'i eps tasiyamaz, --version 2 kullanin")
    cos, sin = rope_tables(model, seq_len, p["head_size"])
    with open(path, "wb") as f:
        f.write(header_ints(p, seq_len, 1 if p["shared_classifier"] else -1))
        serialize_fp32(f, w["tok_embeddings"])
        for key in ["attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3"]:
            for t in w[key]:
                serialize_fp32(f, t)
        serialize_fp32(f, w["norm"])
        serialize_fp32(f, cos)   # freq_cis_real
        serialize_fp32(f, sin)   # freq_cis_imag
        if not p["shared_classifier"]:
            serialize_fp32(f, w["output"])


def version2_export(w, p, path, seq_len, group_size):
    """v2 (Q8_0): 256 bayt header, fp32 normlar, sonra her matris icin
    [int8 degerler][fp32 grup olcekleri]."""
    if p["rope_type"] != "default":
        raise SystemExit(f"rope_type={p['rope_type']}: v2 C kodu yalnizca theta tabanli varsayilan RoPE'u hesaplar")
    while p["dim"] % group_size != 0:
        group_size //= 2
        print(f"BACKOFF: group_size {group_size}'e dusuruldu")
    mats = [w["tok_embeddings"]] + w["wq"] + w["wk"] + w["wv"] + w["wo"] + w["w1"] + w["w2"] + w["w3"]
    if not p["shared_classifier"]:
        mats.append(w["output"])
    for m in mats:
        assert m.numel() % group_size == 0
    assert p["hidden_dim"] % group_size == 0, "runq.c hidden_dim'i de grup boyutunda quantize eder"

    with open(path, "wb") as f:
        f.write(struct.pack("<I", LLAMA2C_MAGIC))
        f.write(struct.pack("<i", 2))
        f.write(header_ints(p, seq_len))
        f.write(struct.pack("<B", int(p["shared_classifier"])))
        f.write(struct.pack("<i", group_size))
        f.write(b"\0" * (EXT_OFFSET - f.tell()))
        # --- bizim uzanti (orijinal runq.c icin bu bolge dolgu) ---
        f.write(EXT_MAGIC)
        f.write(struct.pack("<ff", p["rope_theta"], p["norm_eps"]))
        f.write(b"\0" * (256 - f.tell()))

        for t in w["attention_norm"]:
            serialize_fp32(f, t)
        for t in w["ffn_norm"]:
            serialize_fp32(f, t)
        serialize_fp32(f, w["norm"])

        max_err = 0.0
        for m in mats:
            q, s, err = quantize_q80(m, group_size)
            serialize_int8(f, q)
            serialize_fp32(f, s)
            max_err = max(max_err, err)
    print(f"Q8_0 group_size={group_size}, en buyuk grup hatasi={max_err:.6g}")
    return group_size


# -----------------------------------------------------------------------------
# version 3: ternary

TERNARY_FORMAT = """
v3 dosya duzeni (little-endian; tum fp32 bloklar 4 bayt hizali)
-------------------------------------------------------------------------------
HEADER (256 bayt)
  0   uint32  magic 0x616B3432 ("ak42")
  4   int32   version = 3
  8   int32x7 dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
  36  uint8   shared_classifier (1: lm_head = embedding)
  37  uint8   weight_format     (1: TERNARY_2BIT, 4 trit/bayt, kod = t+1)
  38  uint8   act_quant         (0: yok (fp32 aktivasyon), 1: int8 token basi absmax)
  39  uint8   scale_mode        (0: row, 1: tensor; dosyada HER ZAMAN satir basi olcek var)
  40  uint8   emb_format        (1: int8 + satir (token) basi fp32 olcek)
  41  3 bayt  0
  44  float32 act_eps           (x_s = max(max|x|/127, act_eps); Python EPS=1e-5)
  48  uint32  layer_bytes       (bir katmanin ternary blogunun bayt sayisi)
  52  12 bayt 0
  64  "smx1", float32 rope_theta, float32 rms_norm_eps   (v2 ile ayni uzanti)
  76  .. 255  0
NORMLAR (fp32)
  rms_att[n_layers][dim], rms_ffn[n_layers][dim], rms_final[dim]
EMBEDDING (int8)
  q[vocab][dim] int8, s[vocab] fp32            satir v = q[v][:] * s[v]
KATMANLAR  (l = 0..n_layers-1; her katman layer_bytes bayt, ardisik)
  sirayla wq, wk, wv, wo, w1(gate), w2(down), w3(up); her matris (out, in):
    s[out]            fp32   satir basi olcek (absmean'den gelen w_s)
    p[out][in/4]      uint8  paketli trit'ler
WCLS (yalnizca shared_classifier == 0): q[vocab][dim] int8, s[vocab] fp32

2-bit paketleme: satir i, sutun j'deki trit t in {-1,0,+1}
  bayt = p[i][j >> 2], bitler 2*(j & 3) .. 2*(j & 3)+1, kod = t + 1
  (00 -> -1, 01 -> 0, 10 -> +1, 11 -> gecersiz; C yuklerken kontrol eder)
  yani bayt = c0 | c1<<2 | c2<<4 | c3<<6, c_k = sutun 4b+k'nin kodu.
"""

V3_MATS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


def ternary_split(w):
    """w = T*s (QAT/PTQ'dan gelen, zaten kuantize fp32 agirlik) -> (T int8, s fp32 satir basi).
    Satirdaki sifir olmayan |w| degerlerinin hepsi s'ye esit oldugu icin s = max|w| (satir).
    Tamamen sifir satirda s = 1 (degeri onemsiz). T*s == w BIREBIR dogrulanir."""
    w = w.float()
    s = w.abs().amax(dim=1)
    s = torch.where(s > 0, s, torch.ones_like(s))
    t = torch.round(w / s[:, None])
    if not torch.equal(t * s[:, None], w) or t.abs().max() > 1:
        raise SystemExit("agirlik ternary (T*s) degil; --version 3 icin qat best/ ya da ptq klasoru verin")
    return t.to(torch.int8), s


def pack_ternary(t):
    """(out, in) int8 {-1,0,1} -> (out, in/4) uint8. Kod = t+1; sutun 4b+k -> bitler 2k..2k+1."""
    out_dim, in_dim = t.shape
    assert in_dim % 4 == 0
    c = (t.to(torch.int16) + 1).to(torch.uint8).reshape(out_dim, in_dim // 4, 4)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()


def unpack_ternary(p, in_dim):
    """pack_ternary'nin tersi (test icin)."""
    c = torch.stack([(p >> (2 * k)) & 3 for k in range(4)], dim=-1).reshape(p.shape[0], in_dim)
    return c.to(torch.int8) - 1


def quantize_rows_int8(w):
    """Embedding: satir (token) basi simetrik int8, s = max|w|/127, q = round(w/s) in [-127,127].
    Geri acma q.float() * s[:, None] (C'de q[j] * s ile ayni fp32 carpim)."""
    w = w.float()
    s = w.abs().amax(dim=1) / 127.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
    return q, s


def v3_sizes(dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, shared=True):
    """v3 dosyasinin bayt sayisi (formul; export ile ayni sira). Bolum bolum dondurur."""
    hs = dim // n_heads
    kv_dim = n_kv_heads * hs
    shapes = [(dim, dim), (kv_dim, dim), (kv_dim, dim), (dim, dim),
              (hidden_dim, dim), (dim, hidden_dim), (hidden_dim, dim)]   # (out, in)
    layer = sum(4 * o + o * i // 4 for o, i in shapes)
    norms = 4 * (2 * n_layers * dim + dim)
    emb = vocab_size * dim + 4 * vocab_size
    return dict(header=256, norms=norms, emb=emb, layer=layer, layers=n_layers * layer,
                wcls=0 if shared else emb,
                total=256 + norms + emb + n_layers * layer + (0 if shared else emb))


def version3_export(model_dir, w, p, path, seq_len):
    with open(os.path.join(model_dir, "qat_config.json"), encoding="utf-8") as f:
        qcfg = json.load(f)
    if qcfg.get("format") != "ternary_b158":
        raise SystemExit(f"qat_config format={qcfg.get('format')} desteklenmiyor")
    if p["rope_type"] != "default":
        raise SystemExit(f"rope_type={p['rope_type']}: C kodu yalnizca varsayilan RoPE'u hesaplar")
    act = {"none": 0, "int8": 1}[qcfg["act_quant"]]
    scale_mode = {"row": 0, "tensor": 1}[qcfg["scale"]]
    sz = v3_sizes(p["dim"], p["hidden_dim"], p["n_layers"], p["n_heads"], p["n_kv_heads"],
                  p["vocab_size"], p["shared_classifier"])
    n_zero = n_all = 0
    with open(path, "wb") as f:
        f.write(struct.pack("<Ii", LLAMA2C_MAGIC, 3))
        f.write(header_ints(p, seq_len))
        f.write(struct.pack("<BBBBB3x", int(p["shared_classifier"]), 1, act, scale_mode, 1))
        f.write(struct.pack("<fI", 1e-5, sz["layer"]))   # act_eps = train/ternary.py EPS
        f.write(b"\0" * (EXT_OFFSET - f.tell()))
        f.write(EXT_MAGIC)
        f.write(struct.pack("<ff", p["rope_theta"], p["norm_eps"]))
        f.write(b"\0" * (256 - f.tell()))

        for t in w["attention_norm"]:
            serialize_fp32(f, t)
        for t in w["ffn_norm"]:
            serialize_fp32(f, t)
        serialize_fp32(f, w["norm"])

        q, s = quantize_rows_int8(w["tok_embeddings"])
        serialize_int8(f, q)
        serialize_fp32(f, s)

        for l in range(p["n_layers"]):
            start = f.tell()
            for name in V3_MATS:
                t, s = ternary_split(w[name][l])
                pk = pack_ternary(t)
                assert torch.equal(unpack_ternary(pk, t.shape[1]), t)
                serialize_fp32(f, s)
                f.write(pk.numpy().tobytes())
                n_zero += int((t == 0).sum())
                n_all += t.numel()
            assert f.tell() - start == sz["layer"]
        if not p["shared_classifier"]:
            q, s = quantize_rows_int8(w["output"])
            serialize_int8(f, q)
            serialize_fp32(f, s)
    assert os.path.getsize(path) == sz["total"], "dosya boyutu formulle uyusmuyor"
    print(f"ternary: {n_all} agirlik, sifir orani {n_zero / n_all:.4f}; act_quant={qcfg['act_quant']} "
          f"scale={qcfg['scale']}; boyut formulu dogrulandi ({sz['total']} bayt)")
    return dict(qat_config=qcfg, zero_frac=n_zero / n_all, sizes=sz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="HuggingFaceTB/SmolLM2-135M-Instruct", help="HF model id veya klasor")
    ap.add_argument("--version", type=int, choices=[0, 2, 3], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--group_size", type=int, default=64)
    args = ap.parse_args()

    model, w, p = load_hf(args.hf)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print("config:", {k: v for k, v in p.items()})
    gs, extra = None, {}
    if args.version == 0:
        legacy_export(model, w, p, args.out, args.max_seq_len)
    elif args.version == 2:
        gs = version2_export(w, p, args.out, args.max_seq_len, args.group_size)
    else:
        extra = version3_export(args.hf, w, p, args.out, args.max_seq_len)

    meta = dict(source=args.hf, version=args.version, seq_len=args.max_seq_len, group_size=gs,
                **p, bytes=os.path.getsize(args.out), **extra)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"yazildi: {args.out} ({meta['bytes']} bayt)")


if __name__ == "__main__":
    main()
