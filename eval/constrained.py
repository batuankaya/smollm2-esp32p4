"""JSON grameriyle kısıtlı çözümleme (constrained decoding): gramer + token maskesi.

Kullanım:
    # grameri şemadan kur, tabloyu C için dışa aktar, kendi kendini test et
    python eval/constrained.py --schema train/schema.py --out checkpoints/constrained/grammar_v2.bin --selftest
    python eval/constrained.py --schema git:3ade1cc   --out checkpoints/constrained/grammar_v1.1.bin --selftest
    # --schema: bir schema.py yolu ya da "git:<rev>" (o commit'teki train/schema.py)

Python'dan:
    S, label, sha = load_schema("git:3ade1cc")
    g = build_grammar(S)                      # Grammar: tablo tabanlı DFA
    m = TokenMasker(g, token_bytes, eos_id)   # vocab'a özgü maske hesaplayıcı
    s = g.start
    allowed = m.mask(s)                       # np.bool_ (V,)
    s = m.advance(s, tok_id)

=====================================================================
TASARIM (sunum için)
=====================================================================
1) Gramer = bayt düzeyinde bir DFA (deterministik sonlu otomat).
   Çıktı JSON'u compact ve anahtar sırası sabit olduğu için tüm geçerli
   çıktılar sonlu bir "iskelet" kümesiyle anlatılabilir:
       {"intent":"light","slots":{"action":"set","room":<STR>,"brightness":<INT>}}
   * İskeletler schema.py'den PROGRAMATİK üretilir: her intent için
     SLOT_ORDER'ın her alt kümesi (sıra korunur) x enum değerleri (ENUMS, ampm
     gibi bool sabitler) x missing seçenekleri (REQUIRED'ın sıralı alt
     dizileri) denenir; schema.validate() ile geçerli olanlar tutulur.
     Böylece "time ile in_minutes birlikte olamaz", "brightness yalnızca
     action=set ile", "missing = eksik zorunlular" gibi kurallar şemanın kendi
     kodundan gelir; burada yeniden yazılmaz.
   * Değer yer tutucuları: int/sayı/saat alanlarının izinli değer KÜMESİ de
     validate() ile, o iskelet bağlamında bulunur (ör. ampm:false varsa saat
     01..12; v2'de in_hours varsa in_minutes < 60). Küme bir string trie'sine
     çevrilip küçültülür (00:00..23:59 -> ~10 durum). Varsayım: iki serbest
     (enum olmayan) değerin birbirine bağlı kuralı yok (yalnızca anahtar
     varlığına ve enum değerlerine bağlı kurallar). --selftest DFA'dan rastgele
     string üretip hepsini validate_str ile doğrular.
   * Serbest string'ler (room, text, query...): yalnızca [a-z0-9] + birkaç
     noktalama ve boşluk, kaçış karakteri yok, 1..MAX_STR bayt, baş/son ve çift
     boşluk yok. Yasak baş kelimeler ("to ", "the ", "my ") şemanın
     _check_value()'su aday kelimelerle yoklanarak bulunur (query'de "the"
     serbest).
   * İskeletler bir trie'ye dizilir (kenarlar: sabit bayt ya da yer tutucu);
     NFA alt-küme yöntemiyle DFA'ya çevrilir ve küçültülür (DFA döngüsüz:
     string uzunlukları sınırlı -> ters topolojik sırada imza ile birleştirme).
   * Tablo: bayt sınıfları (DFA'da aynı davranan baytlar tek sınıf) ile yoğun
     tablo T[durum][sınıf] -> sonraki durum; DEAD = ölü durum. Bu tablo
     grammar.bin olarak yazılır, C (export/c_ref/constrained.c) aynı dosyayı okur.
2) Token maskesi: vocab'daki her token'ın bayt dizisi önceden çıkarılır
   (tokenizer.bin ile aynı fonksiyon). Durum s'de token t izinli <=> t'nin
   baytları DFA'da s'den yürütülünce ölü duruma düşmüyor. Gramer bittiğinde
   (kabul durumu; kabul durumlarının çıkışı yoktur) yalnızca <|im_end|> izinli.
   <|im_end|>'in baytları ("<|im_end|>") gramerde hiç geçmediği için kabul
   dışında zaten yasak; diğer özel token'lar da '<' ile başladığı için yasak.
   Python'da tüm token'lar numpy ile paralel yürütülür ve maske durum başına
   önbelleğe alınır; C'de token başına döngü (ilk baytta çoğu elenir).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import random
import struct
import subprocess
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MAX_STR = 48                      # serbest string üst sınırı (bayt); veride en uzun 29
STR_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 '-.,&_:/"
PREFIX_CANDIDATES = ["to", "the", "my", "a", "an", "for", "at", "in", "of", "on"]
MAGIC = b"CJG1"


# =====================================================================
# Şema yükleme
# =====================================================================
def load_schema(spec: str = None):
    """spec: None/"" -> train/schema.py; dosya yolu; ya da "git:<rev>".
    (modül, etiket, sha256[:12]) döndürür."""
    if not spec:
        spec = os.path.join(ROOT, "train/schema.py")
    if spec.startswith("git:"):
        rev = spec[4:]
        src = subprocess.run(["git", "show", f"{rev}:train/schema.py"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode("utf-8")
        label = f"git:{rev}"
    else:
        with open(spec, encoding="utf-8") as f:
            src = f.read()
        label = os.path.relpath(os.path.abspath(spec), ROOT).replace("\\", "/")
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
    mod = types.ModuleType("schema")
    mod.__file__ = f"<schema {label}>"
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    first = src.split("\n", 1)[0]
    ver = "v2" if "v2" in first else ("v1.1" if "v1.1" in first else "?")
    return mod, f"{label} ({ver})", sha


# =====================================================================
# Döngüsüz DFA yardımcıları (dict tabanlı, kuruluş aşaması)
# =====================================================================
class DictDFA:
    """trans[i]: {bayt: j}; accept[i]: bool; start."""

    def __init__(self, trans, accept, start=0):
        self.trans, self.accept, self.start = trans, accept, start


def minimize_acyclic(d: DictDFA) -> DictDFA:
    """Döngüsüz DFA'yı küçültür: ters topolojik sırada (kabul, kenarlar) imzası
    aynı olan durumlar birleşir. Yalnızca başlangıçtan erişilebilenler kalır."""
    order, seen = [], set()
    stack = [(d.start, iter(d.trans[d.start].items()))]
    seen.add(d.start)
    while stack:                                   # iteratif DFS post-order
        s, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            order.append(s)
            stack.pop()
            continue
        t = nxt[1]
        if t not in seen:
            seen.add(t)
            stack.append((t, iter(d.trans[t].items())))
    canon, sig2id, new_trans, new_acc = {}, {}, [], []
    for s in order:                                # çocuklar önce gelir
        sig = (bool(d.accept[s]), tuple(sorted((b, canon[t]) for b, t in d.trans[s].items())))
        if sig not in sig2id:
            sig2id[sig] = len(new_trans)
            new_trans.append(dict(sig[1]))
            new_acc.append(sig[0])
        canon[s] = sig2id[sig]
    return DictDFA(new_trans, new_acc, canon[d.start])


def strings_dfa(strings) -> DictDFA:
    """Sonlu string kümesi -> küçültülmüş DFA (trie + minimize)."""
    trans, acc = [{}], [False]
    for s in strings:
        cur = 0
        for b in s.encode("utf-8"):
            if b not in trans[cur]:
                trans[cur][b] = len(trans)
                trans.append({})
                acc.append(False)
            cur = trans[cur][b]
        acc[cur] = True
    return minimize_acyclic(DictDFA(trans, acc, 0))


def free_string_dfa(forbidden_words, chars=STR_CHARS, max_len=MAX_STR) -> DictDFA:
    """"..." biçiminde serbest string: 1..max_len bayt, izinli karakterler,
    baş/son boşluk yok, çift boşluk yok, yasak ilk kelime ("the " gibi) yok.
    Durum = (uzunluk, ilk kelime öneki ya da None, son karakter boşluk mu)."""
    cb = [ord(c) for c in chars]
    fw = set(forbidden_words)
    prefixes = {w[:i] for w in fw for i in range(len(w) + 1)}
    ids, trans, acc = {}, [], []

    def sid(key):
        if key not in ids:
            ids[key] = len(trans)
            trans.append({})
            acc.append(key == "END")
            queue.append(key)
        return ids[key]

    queue = []
    start = sid("START")
    while queue:
        key = queue.pop()
        i = ids[key]
        if key == "END":
            continue
        if key == "START":
            trans[i][ord('"')] = sid((0, "", False))
            continue
        n, pre, sp = key
        if n >= 1 and not sp:
            trans[i][ord('"')] = sid("END")
        if n >= max_len:
            continue
        for b in cb:
            c = chr(b)
            if c == " " and (n == 0 or sp or n + 1 >= max_len):
                continue                           # son karakter boşluk olamaz -> çıkmaz yok
            if pre is not None:
                if c == " ":
                    if pre in fw:
                        continue                   # yasak ilk kelime + boşluk
                    npre = None
                else:
                    npre = pre + c if (pre + c) in prefixes else None
                # öneki olmayan ilk kelime bir daha takip edilmez
            else:
                npre = None
            trans[i][b] = sid((n + 1, npre, c == " "))
    return minimize_acyclic(DictDFA(trans, acc, start))


# =====================================================================
# Şemadan iskeletler
# =====================================================================
def _validate(S, intent, slots: dict, missing):
    obj = {"intent": intent, "slots": slots}
    if missing is not None:
        obj["missing"] = list(missing)
    return S.validate(obj)[0]


def _check(S, intent, key, v):
    fn = getattr(S, "_check_value", None)
    return fn is None or fn(intent, key, v) is None


def _num_domain(lo, hi):
    vals = list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1))
    for x in range(int(np.floor(lo)), int(np.ceil(hi)) + 1):
        for d in range(1, 10):                     # tek ondalık hane, ".0" yok
            for sgn in (1, -1):
                v = round(sgn * (abs(x) + d / 10), 1)
                if lo <= v <= hi:
                    vals.append(v)
    return sorted(set(vals))


def slot_kinds(S, intent):
    """slot -> (tür, alan). tür: enum (JSON değer listesi), time, int, num, str."""
    out = {}
    for k in S.SLOT_ORDER[intent]:
        key = (intent, k)
        if key in S.ENUMS:
            out[k] = ("enum", list(S.ENUMS[key]))
        elif key in getattr(S, "TIME_FIELDS", set()):
            out[k] = ("time", [f"{h:02d}:{m:02d}" for h in range(24) for m in range(60)])
        elif key in getattr(S, "INT_RANGES", {}):
            lo, hi = S.INT_RANGES[key]
            out[k] = ("int", list(range(lo, hi + 1)))
        elif key in getattr(S, "NUM_RANGES", {}):
            lo, hi = S.NUM_RANGES[key]
            out[k] = ("num", _num_domain(lo, hi))
        elif key in getattr(S, "FREE_STR", set()):
            out[k] = ("str", ["x"])
        else:                                      # ampm gibi sabitler: yokla
            lits = [v for v in (False, True, None) if _check(S, intent, k, v)]
            if not lits:
                raise SystemExit(f"{intent}.{k}: şemadan tür çıkarılamadı")
            out[k] = ("enum", lits)
    for k, (kind, dom) in out.items():             # alanı şemanın değer kontrolüyle süz
        if kind != "str":
            dom2 = [v for v in dom if _check(S, intent, k, v)]
            out[k] = (kind, dom2)
    return out


def _spread(dom, n=8):
    if len(dom) <= n:
        return list(dom)
    idx = sorted({round(i * (len(dom) - 1) / (n - 1)) for i in range(n)})
    extra = [v for v in dom if v in (1, 7, 30, "07:00", "x")]
    return list(dict.fromkeys(extra + [dom[i] for i in idx]))


def forbidden_prefixes(S, intent, key):
    return tuple(w for w in PREFIX_CANDIDATES
                 if _check(S, intent, key, "x") and not _check(S, intent, key, w + " x"))


def enumerate_skeletons(S, max_combo=600):
    """[(intent, [(slot, ('lit', json_text) | ('set', frozenset(json_texts)) | ('str', prefixes))], missing)]"""
    dumps = lambda v: json.dumps(v, separators=(",", ":"), ensure_ascii=False)  # noqa: E731
    skels = []
    for intent in S.INTENTS:
        order = S.SLOT_ORDER[intent]
        kinds = slot_kinds(S, intent)
        req = list(S.REQUIRED.get(intent, []))
        miss_opts = [None] + [list(c) for r in range(1, len(req) + 1)
                              for c in itertools.combinations(req, r)]
        for r in range(len(order) + 1):
            for sub in itertools.combinations(order, r):
                enum_slots = [k for k in sub if kinds[k][0] == "enum"]
                free_slots = [k for k in sub if kinds[k][0] != "enum"]
                for evals in itertools.product(*[kinds[k][1] for k in enum_slots]):
                    ev = dict(zip(enum_slots, evals))
                    for miss in miss_opts:
                        cands = [_spread(kinds[k][1]) for k in free_slots]
                        reps = None
                        for n, combo in enumerate(itertools.product(*cands)):
                            if n >= max_combo:
                                break
                            fv = dict(zip(free_slots, combo))
                            slots = {k: (ev[k] if k in ev else fv[k]) for k in sub}
                            if _validate(S, intent, slots, miss):
                                reps = fv
                                break
                        if reps is None:
                            continue
                        items = []
                        for k in sub:
                            kind, dom = kinds[k]
                            if kind == "enum":
                                items.append((k, ("lit", dumps(ev[k]))))
                            elif kind == "str":
                                items.append((k, ("str", forbidden_prefixes(S, intent, k))))
                            else:
                                base = {kk: (ev[kk] if kk in ev else reps[kk]) for kk in sub}
                                ok = []
                                for v in dom:
                                    base[k] = v
                                    if _validate(S, intent, base, miss):
                                        ok.append(dumps(v))
                                items.append((k, ("set", frozenset(ok))))
                        skels.append((intent, items, miss))
    return skels


# =====================================================================
# Gramer (tablo tabanlı DFA)
# =====================================================================
class Grammar:
    """Yoğun tablo: T[(n_states+1) x n_classes], DEAD = n_states (kendine döner)."""

    def __init__(self, T, cls, accept, start, meta):
        self.T = T                       # np.uint16/uint32 (n_states+1, n_classes)
        self.cls = cls                   # np.uint8 (256,)
        self.accept = accept             # np.uint8 (n_states+1,)
        self.start = int(start)
        self.n_states = T.shape[0] - 1
        self.dead = self.n_states
        self.n_classes = T.shape[1]
        self.meta = meta

    def step(self, s, b):
        return int(self.T[s, self.cls[b]])

    def walk(self, s, data: bytes):
        T, cls, dead = self.T, self.cls, self.dead
        for b in data:
            s = int(T[s, cls[b]])
            if s == dead:
                return dead
        return s

    def accepts(self, text: str):
        s = self.walk(self.start, text.encode("utf-8"))
        return s != self.dead and bool(self.accept[s])

    def table_bytes(self):
        return self.T.nbytes + self.accept.nbytes + self.cls.nbytes

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = json.dumps(self.meta, ensure_ascii=False).encode("utf-8")
        esz = self.T.dtype.itemsize
        with open(path, "wb") as f:
            # magic, n_states(dead hariç), n_classes, start, elem_size, meta_len
            f.write(MAGIC + struct.pack("<5i", self.n_states, self.n_classes, self.start, esz, len(meta)))
            f.write(self.cls.astype(np.uint8).tobytes())
            f.write(self.accept.astype(np.uint8).tobytes())
            f.write(self.T.astype("<u2" if esz == 2 else "<u4").tobytes())
            f.write(meta)

    @classmethod
    def load(cls_, path):
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != MAGIC:
            raise ValueError("grammar.bin magic hatalı")
        n, nc, start, esz, mlen = struct.unpack_from("<5i", data, 4)
        o = 24
        c = np.frombuffer(data, np.uint8, 256, o); o += 256
        acc = np.frombuffer(data, np.uint8, n + 1, o); o += n + 1
        T = np.frombuffer(data, "<u2" if esz == 2 else "<u4", (n + 1) * nc, o).reshape(n + 1, nc)
        o += (n + 1) * nc * esz
        meta = json.loads(data[o:o + mlen].decode("utf-8"))
        return cls_(T.copy(), c.copy(), acc.copy(), start, meta)

    def export_c_header(self, path):
        """ESP için: tabloyu flash'ta duracak const diziler olarak yazar."""
        ctype = "uint16_t" if self.T.dtype.itemsize == 2 else "uint32_t"
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"/* eval/constrained.py tarafından üretildi: {self.meta.get('schema')} */\n")
            f.write("#include <stdint.h>\n")
            f.write(f"#define CG_N_STATES {self.n_states}\n#define CG_N_CLASSES {self.n_classes}\n"
                    f"#define CG_START {self.start}\n")
            f.write("static const uint8_t cg_cls[256] = {" + ",".join(map(str, self.cls)) + "};\n")
            f.write(f"static const uint8_t cg_accept[{self.n_states + 1}] = {{" +
                    ",".join(map(str, self.accept)) + "};\n")
            f.write(f"static const {ctype} cg_T[{self.T.size}] = {{" +
                    ",".join(map(str, self.T.reshape(-1))) + "};\n")


def build_grammar(S, schema_label="", schema_sha="", verbose=True) -> Grammar:
    t0 = time.time()
    skels = enumerate_skeletons(S)
    # --- değer makineleri (alt DFA'lar) ---
    machines, mkey2id = [], {}

    def machine(spec):
        if spec not in mkey2id:
            kind, payload = spec
            d = strings_dfa(sorted(payload)) if kind == "set" else free_string_dfa(payload)
            mkey2id[spec] = len(machines)
            machines.append(d)
        return mkey2id[spec]

    # --- iskelet trie'si: kenarlar bayt (int) ya da ('M', makine_id) ---
    trie = [{}]

    def add_edge(node, lab):
        if lab not in trie[node]:
            trie[node][lab] = len(trie)
            trie.append({})
        return trie[node][lab]

    for intent, items, miss in skels:
        parts = ['{"intent":' + json.dumps(intent) + ',"slots":{']
        seq = []
        for i, (k, (kind, payload)) in enumerate(items):
            parts.append(("," if i else "") + json.dumps(k) + ":")
            if kind == "lit":
                parts.append(payload)
            else:
                seq.append(("".join(parts), machine((kind, payload))))
                parts = []
        tail = "}" + ("" if miss is None else ',"missing":' +
                      json.dumps(miss, separators=(",", ":"))) + "}"
        parts.append(tail)
        seq.append(("".join(parts), None))
        node = 0
        for text, mid in seq:
            for b in text.encode("utf-8"):
                node = add_edge(node, b)
            if mid is not None:
                node = add_edge(node, ("M", mid))
    # --- NFA alt-küme yöntemiyle DFA ---
    # konum: (node,) ya da (node, mid, alt_durum, hedef_node)
    def closure(positions):
        out, stack = set(), list(positions)
        while stack:
            p = stack.pop()
            if p in out:
                continue
            out.add(p)
            if len(p) == 1:
                for lab, child in trie[p[0]].items():
                    if isinstance(lab, tuple):
                        m = machines[lab[1]]
                        stack.append((p[0], lab[1], m.start, child))
            else:
                _, mid, sub, child = p
                if machines[mid].accept[sub]:
                    stack.append((child,))
        return frozenset(out)

    def is_accept(P):
        return any(len(p) == 1 and not trie[p[0]] for p in P)

    start = closure([(0,)])
    ids, trans, acc, queue = {start: 0}, [{}], [is_accept(start)], [start]
    while queue:
        P = queue.pop()
        i = ids[P]
        nexts = {}
        for p in P:
            if len(p) == 1:
                for lab, child in trie[p[0]].items():
                    if isinstance(lab, int):
                        nexts.setdefault(lab, []).append((child,))
            else:
                node, mid, sub, child = p
                for b, t in machines[mid].trans[sub].items():
                    nexts.setdefault(b, []).append((node, mid, t, child))
        for b, ps in nexts.items():
            Q = closure(ps)
            if Q not in ids:
                ids[Q] = len(trans)
                trans.append({})
                acc.append(is_accept(Q))
                queue.append(Q)
            trans[i][b] = ids[Q]
    n_raw = len(trans)
    d = minimize_acyclic(DictDFA(trans, acc, 0))
    n = len(d.trans)
    for i in range(n):                             # kabul durumları terminal olmalı,
        assert not (d.accept[i] and d.trans[i]), "kabul durumunun devamı var"
        assert d.accept[i] or d.trans[i], "çıkmaz durum (kabul değil, devamı yok)"
    # --- bayt sınıfları + yoğun tablo ---
    dead = n
    cols = {}
    for b in range(256):
        col = tuple(d.trans[s].get(b, dead) for s in range(n))
        cols.setdefault(col, []).append(b)
    # sınıf 0 = her durumda ölü olan baytlar (varsa)
    all_dead = tuple([dead] * n)
    col_list = sorted(cols.items(), key=lambda kv: (kv[0] != all_dead, kv[1][0]))
    cls = np.zeros(256, np.uint8)
    dtype = np.uint16 if n + 1 < 65535 else np.uint32
    T = np.full((n + 1, len(col_list)), dead, dtype)
    for c, (col, bs) in enumerate(col_list):
        for b in bs:
            cls[b] = c
        T[:n, c] = col
    accept = np.array(list(d.accept) + [False], np.uint8)
    meta = {"schema": schema_label, "schema_sha": schema_sha, "n_skeletons": len(skels),
            "n_trie_nodes": len(trie), "n_states_raw": n_raw, "max_str": MAX_STR,
            "str_chars": STR_CHARS, "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    g = Grammar(T, cls, accept, d.start, meta)
    if verbose:
        print(f"gramer: {len(skels)} iskelet, trie {len(trie)} düğüm, DFA {n_raw} -> {n} durum "
              f"(küçültme), {len(col_list)} bayt sınıfı, tablo {g.table_bytes() / 1024:.1f} KiB "
              f"({T.dtype}), {time.time() - t0:.1f} s")
    return g


# =====================================================================
# Token maskesi
# =====================================================================
def token_bytes_for(tok, vocab_size):
    """tokenizer.bin ile aynı bayt tablosu (export/export_tokenizer.py)."""
    sys.path.insert(0, os.path.join(ROOT, "export"))
    from export_tokenizer import token_bytes_table
    return token_bytes_table(tok, vocab_size)


class TokenMasker:
    """Bir gramer + bir vocab için maske hesaplayıcı (durum başına önbellekli)."""

    def __init__(self, g: Grammar, token_bytes, eos_id):
        self.g, self.eos = g, eos_id
        self.tb = [bytes(b) for b in token_bytes]
        self.V = len(self.tb)
        L = max(len(b) for b in self.tb)
        self.lens = np.array([len(b) for b in self.tb], np.int32)
        M = np.zeros((self.V, L), np.uint8)
        for i, b in enumerate(self.tb):
            M[i, :len(b)] = np.frombuffer(b, np.uint8)
        self.C = g.cls[M]                          # token baytlarının sınıfları (V, L)
        self.T = g.T.astype(np.int64)
        self.cache = {}
        self.n_compute = 0
        # gramerde geçen her baytın tek baytlık bir token'ı olmalı (yoksa çıkmaz olabilir)
        single = {b[0] for b in self.tb if len(b) == 1}
        used = {b for b in range(256) if g.cls[b] != 0 and (g.T[:-1, g.cls[b]] != g.dead).any()}
        self.missing_single = sorted(used - single)

    def mask(self, s) -> np.ndarray:
        m = self.cache.get(s)
        if m is None:
            m = self._compute(s)
            self.cache[s] = m
        return m

    def _compute(self, s):
        self.n_compute += 1
        dead = self.g.dead
        cur = np.full(self.V, s, np.int64)
        alive = self.lens > 0
        for j in range(self.C.shape[1]):
            act = alive & (self.lens > j)
            if not act.any():
                break
            idx = np.nonzero(act)[0]
            cur[idx] = self.T[cur[idx], self.C[idx, j]]
            alive[idx] = cur[idx] != dead
        alive[self.eos] = bool(self.g.accept[s])
        return alive

    def advance(self, s, tok_id):
        if tok_id == self.eos:
            return self.g.dead
        return self.g.walk(s, self.tb[tok_id])

    def is_done(self, s):
        return bool(self.g.accept[s])


def mask_hash(mask: np.ndarray) -> int:
    """İzinli id'ler üzerinde FNV-1a (C ile aynı): h = (h ^ id) * 16777619 mod 2^32."""
    h = 2166136261
    for i in np.nonzero(mask)[0].tolist():
        h = ((h ^ i) * 16777619) & 0xFFFFFFFF
    return h


# =====================================================================
# HF generate entegrasyonu
# =====================================================================
class GrammarLogitsProcessor:
    """transformers LogitsProcessor: her satır için DFA durumu tutar.
    Satır <|im_end|> ürettikten sonra (DONE) maskelenmez (HF zaten pad basar)."""

    DONE = -1

    def __init__(self, masker: TokenMasker, prompt_len: int, batch: int):
        self.m, self.prompt_len = masker, prompt_len
        self.states = [masker.g.start] * batch
        self.seen = prompt_len
        self.seconds = 0.0
        self.steps = 0

    def __call__(self, input_ids, scores):
        import torch
        t0 = time.perf_counter()
        cur = input_ids.shape[1]
        if cur > self.seen:
            last = input_ids[:, -1].tolist()
            for i, t in enumerate(last):
                s = self.states[i]
                if s == self.DONE:
                    continue
                if t == self.m.eos and self.m.is_done(s):
                    self.states[i] = self.DONE
                else:
                    ns = self.m.advance(s, t)
                    assert ns != self.m.g.dead, f"izinsiz token üretildi: {t}"
                    self.states[i] = ns
            self.seen = cur
        V = scores.shape[1]
        rows = []
        for s in self.states:
            if s == self.DONE:
                rows.append(np.ones(V, bool))
            else:
                mk = self.m.mask(s)
                if V > len(mk):
                    mk = np.concatenate([mk, np.zeros(V - len(mk), bool)])
                rows.append(mk)
        allowed = torch.from_numpy(np.stack(rows)).to(scores.device)
        scores = scores.masked_fill(~allowed, float("-inf"))
        self.seconds += time.perf_counter() - t0
        self.steps += 1
        return scores


# =====================================================================
# CLI: kur, kaydet, kendi kendini test et
# =====================================================================
def sample_strings(g: Grammar, n, seed=0):
    """DFA'dan rastgele kabul edilen string'ler (her adımda rastgele canlı bayt)."""
    rng = random.Random(seed)
    out = []
    live = [[b for b in range(256) if g.T[s, g.cls[b]] != g.dead] for s in range(g.n_states)]
    for _ in range(n):
        s, buf = g.start, bytearray()
        while not g.accept[s]:
            b = rng.choice(live[s])
            buf.append(b)
            s = g.step(s, b)
        out.append(buf.decode("utf-8"))
    return out


def selftest(g: Grammar, S, n_samples=20000):
    ok = True
    # 1) schema.py'nin kendi örnekleri ve veri setleri
    for path in ["data/commands/test_draft.jsonl", "data/commands/val.jsonl"]:
        p = os.path.join(ROOT, path)
        if not os.path.exists(p):
            continue
        n = n_ok = n_valid = 0
        rej = []
        for line in open(p, encoding="utf-8"):
            j = json.loads(line)["json"]
            if not S.validate_str(j)[0]:
                continue                           # bu şemaya göre geçersiz altını sayma
            n_valid += 1
            if g.accepts(j):
                n_ok += 1
            else:
                rej.append(j)
        print(f"  {path}: şemaya uyan {n_valid} altın JSON'dan gramerin kabul ettiği {n_ok}")
        for j in rej[:5]:
            print("    REDDEDİLDİ:", j)
        ok &= not rej
    # 2) gramerden örnekle -> hepsi şemaya uymalı
    samples = sample_strings(g, n_samples)
    bad = [s for s in samples if not S.validate_str(s)[0]]
    print(f"  gramerden {len(samples)} rastgele örnek: şemaya uymayan {len(bad)}")
    for s in bad[:5]:
        print("    GEÇERSİZ:", s, S.validate_str(s)[1])
    ok &= not bad
    # 3) bilinen hatalı model çıktıları reddedilmeli
    for s in ['{"intent":"light","slots":{"action":"kill","room":"garage"}}',
              '{"intent":"media","slots":{"action":"on","query":"taylor swift"}}',
              '{"intent":"weather","slots":{"day":"weekends"}}',
              '{"intent":"set_alarm","slots":{"time":"26:00"}}',
              '{"intent":"reminder","slots":{"text":"email Sarah","time":"16:30"}}']:
        if g.accepts(s):
            print("    KABUL EDİLMEMELİYDİ:", s)
            ok = False
    print("  selftest:", "TAMAM" if ok else "HATA")
    return ok


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="", help='schema.py yolu ya da "git:<rev>" (varsayılan train/schema.py)')
    ap.add_argument("--out", default=os.path.join(ROOT, "checkpoints/constrained/grammar.bin"))
    ap.add_argument("--c_header", default="", help="ayrıca const C dizileri olarak yaz (ESP)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    S, label, sha = load_schema(args.schema)
    print(f"şema: {label} sha={sha}")
    g = build_grammar(S, label, sha)
    g.save(args.out)
    g2 = Grammar.load(args.out)
    assert (g2.T == g.T).all() and g2.start == g.start
    print(f"yazıldı: {args.out} ({os.path.getsize(args.out)} bayt)")
    if args.c_header:
        g.export_c_header(args.c_header)
        print(f"yazıldı: {args.c_header}")
    if args.selftest and not selftest(g, S):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
