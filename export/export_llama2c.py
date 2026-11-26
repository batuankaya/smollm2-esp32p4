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
  --version 4 : v3 + (satir, G'lik giris grubu) basi ternary olcek (--ternary_scale group)
                ve katman basi bicim (int8 katmanlar, --keep_int8_layers). runt.c ve
                firmware llm.c hem v3'u hem v4'u okur. Bayt duzeni: TERNARY_V4_FORMAT.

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


# -----------------------------------------------------------------------------
# version 4: ternary + grup olcegi + karisik hassasiyet (int8 katmanlar)

TERNARY_V4_FORMAT = """
v4 = v3 + iki secenek (v3 dosyalari degismeden okunmaya devam eder)
-------------------------------------------------------------------------------
HEADER (256 bayt) - v3 ile ayni alanlar, ek olarak:
  4   int32   version = 4
  39  uint8   scale_mode        (0: row, 1: tensor, 2: group)
  41  uint8   scale_dtype       (0: fp32 grup olcegi, 1: fp16 grup olcegi (IEEE binary16); yalnizca group)
  48  uint32  ternary_layer_bytes (ternary bir katmanin bayt sayisi)
  52  uint32  group_size G      (0: satir basi olcek (v3 gibi); >0: G'lik giris gruplari, G % 16 == 0)
  56  uint32  int8_layer_bytes  (int8 bir katmanin bayt sayisi)
  60  uint32  n_int8_layers     (bilgi)
  128 uint8   layer_format[n_layers]  (0: ternary, 1: int8); n_layers <= 128
NORMLAR, EMBEDDING: v3 ile ayni
KATMANLAR (l = 0..n_layers-1, ardisik; katman boyutu layer_format[l]'e gore)
  sirayla wq, wk, wv, wo, w1, w2, w3; her matris (out, in), ng = ceil(in / G) (G = 0 -> ng = 1):
    ternary:  s[out][ng] fp32 (satir i'nin ng grup olcegi ardisik), p[out][in/4] uint8 (v3 paketleme)
              scale_dtype=1: s[out][ng] fp16 (2 bayt), blok 4 bayta sifirla doldurulur, sonra p
              (C/firmware fp16 -> fp32 donusumunu kullanim aninda TAM yapar: ayni deger, bit-bit)
    int8   :  s[out] fp32 (satir basi absmax/127), q[out][in] int8
  Son grup kisa olabilir (in % G != 0; ornek 576 = 4*128 + 64).
WCLS (shared_classifier == 0): q[vocab][dim] int8, s[vocab] fp32 (v3 gibi)
Grup cekirdeginin toplama sirasi (runt.c = firmware llm.c, bit-bit):
  sum = 0.0f; for g in 0..ng-1: sum += (float)acc[i][g] * s[i][g];  y_i = sum * x_s
"""

V4_HF = dict(wq="self_attn.q_proj", wk="self_attn.k_proj", wv="self_attn.v_proj", wo="self_attn.o_proj",
             w1="mlp.gate_proj", w2="mlp.down_proj", w3="mlp.up_proj")
V4_MAX_LAYERS = 128


def v4_shapes(dim, hidden_dim, n_heads, n_kv_heads):
    kv_dim = n_kv_heads * (dim // n_heads)
    return [(dim, dim), (kv_dim, dim), (kv_dim, dim), (dim, dim),
            (hidden_dim, dim), (dim, hidden_dim), (hidden_dim, dim)]   # (out, in), V3_MATS sirasi


def v4_sizes(dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, shared=True, group=0, int8_layers=(),
             scale_fp16=False):
    """v4 dosyasinin bayt sayisi (export ile ayni sira). group_scales = grup olceklerinin
    satir basi olcege gore EK baytlari; int8_extra = int8 katmanlarin ternary'ye gore EK baytlari."""
    shapes = v4_shapes(dim, hidden_dim, n_heads, n_kv_heads)
    ng = lambda i: -(-i // group) if group else 1
    sbytes = (lambda o, i: (2 * o * ng(i) + 3) // 4 * 4) if (group and scale_fp16) else (lambda o, i: 4 * o * ng(i))
    t_layer = sum(sbytes(o, i) + o * i // 4 for o, i in shapes)
    t_layer_row = sum(4 * o + o * i // 4 for o, i in shapes)
    i_layer = sum(4 * o + o * i for o, i in shapes)
    n8 = len(set(int8_layers))
    norms = 4 * (2 * n_layers * dim + dim)
    emb = vocab_size * dim + 4 * vocab_size
    layers = (n_layers - n8) * t_layer + n8 * i_layer
    return dict(header=256, norms=norms, emb=emb, ternary_layer=t_layer, int8_layer=i_layer, layers=layers,
                n_int8_layers=n8, group_scales=(n_layers - n8) * (t_layer - t_layer_row),
                int8_extra=n8 * (i_layer - t_layer), wcls=0 if shared else emb,
                total=256 + norms + emb + layers + (0 if shared else emb))


def ternary_split_group(w, group):
    """w = T*s_grup -> (T int8 (out,in), s (out, ng) fp32). s = grup ici max|w| (tamamen sifir grupta 1).
    T*s == w BIREBIR dogrulanir."""
    w = w.float()
    out_dim, in_dim = w.shape
    ng = -(-in_dim // group)
    a = torch.nn.functional.pad(w.abs(), (0, ng * group - in_dim)).reshape(out_dim, ng, group)
    s = a.amax(dim=-1)
    s = torch.where(s > 0, s, torch.ones_like(s))
    s_full = s.repeat_interleave(group, dim=1)[:, :in_dim]
    t = torch.round(w / s_full)
    if not torch.equal(t * s_full, w) or t.abs().max() > 1:
        raise SystemExit("agirlik grup ternary (T*s) degil; qat_config group ile uyusmuyor")
    return t.to(torch.int8), s.contiguous()


def int8_split(w, s):
    """w = Q*s (int8 katman), s (out,) kayitli olcek -> Q int8. Q*s == w BIREBIR dogrulanir."""
    w = w.float()
    q = torch.round(w / s[:, None])
    if not torch.equal(q * s[:, None], w) or q.abs().max() > 127:
        raise SystemExit("int8 katman agirligi Q*s degil (qat_scales.safetensors uyusmuyor)")
    return q.to(torch.int8)


def version4_export(model_dir, w, p, path, seq_len, scale_dtype="auto"):
    with open(os.path.join(model_dir, "qat_config.json"), encoding="utf-8") as f:
        qcfg = json.load(f)
    if qcfg.get("format") != "ternary_b158":
        raise SystemExit(f"qat_config format={qcfg.get('format')} desteklenmiyor")
    if p["rope_type"] != "default":
        raise SystemExit(f"rope_type={p['rope_type']}: C kodu yalnizca varsayilan RoPE'u hesaplar")
    L = p["n_layers"]
    if L > V4_MAX_LAYERS:
        raise SystemExit(f"v4: en fazla {V4_MAX_LAYERS} katman (layer_format tablosu baslikta)")
    act = {"none": 0, "int8": 1}[qcfg["act_quant"]]
    scale_mode = {"row": 0, "tensor": 1, "group": 2}[qcfg["scale"]]
    group = int(qcfg.get("group", 0)) if qcfg["scale"] == "group" else 0
    if qcfg["scale"] == "group" and (group <= 0 or group % 16):
        raise SystemExit(f"group={group}: 16'nin pozitif kati olmali")
    int8_layers = sorted(set(int(i) for i in qcfg.get("int8_layers", [])))
    if scale_dtype == "auto":
        scale_dtype = "fp16" if qcfg.get("scale_fp16") else "fp32"
    fp16 = scale_dtype == "fp16"
    if fp16 and not group:
        raise SystemExit("--scale_dtype fp16 yalnizca grup olcekli modeller icin (qat_config scale=group)")
    scales = {}
    sp = os.path.join(model_dir, "qat_scales.safetensors")
    if int8_layers or qcfg.get("int8_lm_head"):
        from safetensors.torch import load_file
        if not os.path.exists(sp):
            raise SystemExit(f"{sp} yok: int8 katman olcekleri gerekli")
        scales = load_file(sp)
    sz = v4_sizes(p["dim"], p["hidden_dim"], L, p["n_heads"], p["n_kv_heads"], p["vocab_size"],
                  p["shared_classifier"], group, int8_layers, fp16)
    lfmt = bytes(1 if l in int8_layers else 0 for l in range(L))
    n_zero = n_all = 0
    with open(path, "wb") as f:
        f.write(struct.pack("<Ii", LLAMA2C_MAGIC, 4))
        f.write(header_ints(p, seq_len))
        f.write(struct.pack("<BBBBBB2x", int(p["shared_classifier"]), 1, act, scale_mode, 1, int(fp16)))
        f.write(struct.pack("<fIIII", 1e-5, sz["ternary_layer"], group, sz["int8_layer"], len(int8_layers)))
        assert f.tell() == EXT_OFFSET
        f.write(EXT_MAGIC)
        f.write(struct.pack("<ff", p["rope_theta"], p["norm_eps"]))
        f.write(b"\0" * (128 - f.tell()))
        f.write(lfmt)
        f.write(b"\0" * (256 - f.tell()))

        for t in w["attention_norm"]:
            serialize_fp32(f, t)
        for t in w["ffn_norm"]:
            serialize_fp32(f, t)
        serialize_fp32(f, w["norm"])

        q, s = quantize_rows_int8(w["tok_embeddings"])
        serialize_int8(f, q)
        serialize_fp32(f, s)

        for l in range(L):
            start = f.tell()
            for name in V3_MATS:
                wt = w[name][l]
                if lfmt[l]:
                    s = scales[f"model.layers.{l}.{V4_HF[name]}.s"].float()
                    if name in ("wq", "wk"):   # satirlar permute edildi -> olcekler de
                        nh = p["n_heads"] if name == "wq" else p["n_kv_heads"]
                        s = permute_reverse(s[:, None], nh, p["head_size"])[:, 0]
                    q = int8_split(wt, s)
                    serialize_fp32(f, s)
                    serialize_int8(f, q)
                else:
                    t, s = ternary_split_group(wt, group) if group else ternary_split(wt)
                    pk = pack_ternary(t)
                    assert torch.equal(unpack_ternary(pk, t.shape[1]), t)
                    if fp16:
                        h = s.to(torch.float16)
                        if not torch.equal(h.float(), s):
                            raise SystemExit("grup olcekleri fp16'da tam temsil edilemiyor: modeli --ternary_scale_fp16 "
                                             "(PTQ: --scale_fp16) ile egitin ya da --scale_dtype fp32 kullanin")
                        hb = h.contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
                        f.write(hb + bytes((-len(hb)) % 4))   # 4 bayt hizasina sifir dolgu
                    else:
                        serialize_fp32(f, s)
                    f.write(pk.numpy().tobytes())
                    n_zero += int((t == 0).sum())
                    n_all += t.numel()
            assert f.tell() - start == (sz["int8_layer"] if lfmt[l] else sz["ternary_layer"])
        if not p["shared_classifier"]:
            if qcfg.get("int8_lm_head"):
                s = scales["lm_head.s"].float()
                q = int8_split(w["output"], s)
            else:
                q, s = quantize_rows_int8(w["output"])
            serialize_int8(f, q)
            serialize_fp32(f, s)
    assert os.path.getsize(path) == sz["total"], "dosya boyutu formulle uyusmuyor"
    print(f"v4: ternary {n_all} agirlik, sifir orani {n_zero / max(n_all, 1):.4f}; act_quant={qcfg['act_quant']} "
          f"scale={qcfg['scale']} group={group} scale_dtype={scale_dtype} int8_layers={int8_layers}; boyut formulu dogrulandi ({sz['total']} bayt)")
    return dict(qat_config=qcfg, zero_frac=n_zero / max(n_all, 1), sizes=sz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="HuggingFaceTB/SmolLM2-135M-Instruct", help="HF model id veya klasor")
    ap.add_argument("--version", type=int, choices=[0, 2, 3, 4], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--group_size", type=int, default=64)
    ap.add_argument("--scale_dtype", choices=["auto", "fp32", "fp16"], default="auto",
                    help="v4 grup olcekleri: auto = qat_config scale_fp16 ise fp16, degilse fp32")
    args = ap.parse_args()

    model, w, p = load_hf(args.hf)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print("config:", {k: v for k, v in p.items()})
    gs, extra = None, {}
    if args.version == 0:
        legacy_export(model, w, p, args.out, args.max_seq_len)
    elif args.version == 2:
        gs = version2_export(w, p, args.out, args.max_seq_len, args.group_size)
    elif args.version == 3:
        qc = os.path.join(args.hf, "qat_config.json")
        if os.path.exists(qc):
            with open(qc, encoding="utf-8") as f:
                qd = json.load(f)
            if qd.get("scale") == "group" or qd.get("int8_layers") or qd.get("int8_lm_head") or qd.get("scale_fp16"):
                raise SystemExit("grup olcegi / int8 katman / int8 lm_head v3'te yok: --version 4 kullanin")
        extra = version3_export(args.hf, w, p, args.out, args.max_seq_len)
    else:
        extra = version4_export(args.hf, w, p, args.out, args.max_seq_len, args.scale_dtype)

    meta = dict(source=args.hf, version=args.version, seq_len=args.max_seq_len, group_size=gs,
                **p, bytes=os.path.getsize(args.out), **extra)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"yazildi: {args.out} ({meta['bytes']} bayt)")


if __name__ == "__main__":
    main()
