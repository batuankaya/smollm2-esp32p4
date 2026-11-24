"""Kural tabanlı İngilizce süre ayrıştırıcı (şema v2: "bileşenler söylendiği gibi").

    from duration_parse import find_durations, parse_duration, total_seconds
    find_durations("timer for an hour and a half")   -> [({"hours":1,"minutes":30}, (start,end))]
    parse_duration("set a timer for 90 secs")         -> {"seconds":90}

v2 kuralı (train/command_schema.md):
  - Bileşenler söylendiği gibi kopyalanır, birimler arası dönüşüm YOK:
        "90 minutes" -> {"minutes":90},  "ninety seconds" -> {"seconds":90}
  - Yalnızca kesirli ifadeler bir alt birime açılır:
        "half an hour" -> {"minutes":30}, "a quarter of an hour" -> {"minutes":15},
        "two and a half minutes" -> {"minutes":2,"seconds":30},
        "an hour and a half" -> {"hours":1,"minutes":30}, "1.5 hours" -> {"hours":1,"minutes":30}
  - Art arda gelen terimler ("1 hour 15 minutes", "1h 15m", "2 min and 30 sec") tek süre olur;
    birleşme yalnızca birimler büyükten küçüğe giderse yapılır.

Belirsiz ifadeler ("a few minutes", "a couple of minutes" hariç "several") bir süre
OLARAK DÖNMEZ; bunun yerine find_durations sonucunda {"ambiguous": True} işaretli
bir kayıt döner -- dönüştürücü bu örnekleri atar (yanlış etiket üretmektense).

Nasıl çalışır (sunum için kısa özet):
  1. tokenize(): küçük harf, "1h15m" -> "1 h 15 m", "twenty-five" -> "twenty five".
  2. Her konumda _term() denenir: [sayı] [and a half/quarter] BİRİM [and a half/quarter]
     ya da "half (an|a) BİRİM", "(a) quarter (of) (an) hour", "three quarters of an hour".
  3. Bir terimden sonra (isteğe bağlı "and" / ",") daha küçük birimli yeni bir terim
     gelirse aynı süreye eklenir.
"""
from __future__ import annotations

import re

UNITS = {}
for w in ["h", "hr", "hrs", "hour", "hours", "hour's", "hous", "hors", "houres", "huors", "horus"]:
    UNITS[w] = "hours"
for w in ["m", "min", "mins", "minute", "minutes", "minuts", "minits", "mintues", "minuets",
          "minuites", "mnutes", "minues", "minuts", "minte", "mintes"]:
    UNITS[w] = "minutes"
for w in ["s", "sec", "secs", "second", "seconds", "secnds", "seconsd", "secconds", "sconds", "secods"]:
    UNITS[w] = "seconds"
SHORT_UNITS = {"h", "m", "s"}          # yalnızca hemen önünde rakam varsa birim sayılır
SUB = {"hours": "minutes", "minutes": "seconds", "seconds": None}
RANK = {"hours": 0, "minutes": 1, "seconds": 2}

ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
        "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
        "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
        "seventy": 70, "eighty": 80, "ninety": 90}
AMBIG = {"few", "several", "some", "couple-ish"}

FRAC = {"half": 30, "quarter": 15}     # alt birim cinsinden (60'ın yarısı / çeyreği)


def tokenize(text: str):
    t = text.lower()
    t = t.replace("’", "'")
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", t)                 # twenty-five, half-hour
    t = re.sub(r"(\d+(?:\.\d+)?)([a-z]+)", r"\1 \2", t)          # 15min, 1h
    t = re.sub(r"([a-z]+)(\d)", r"\1 \2", t)                     # h15 -> h 15
    t = re.sub(r"[^a-z0-9.' ]+", " , ", t)                       # noktalama -> ayırıcı
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " , ", t)                  # cümle sonu noktası
    return t.split()


def _num(tok, i):
    """Konum i'de bir sayı varsa (değer, yeni_i) döndür; değer 'AMBIG' olabilir."""
    n = len(tok)
    if i >= n:
        return None
    w = tok[i]
    if re.fullmatch(r"\d+(\.\d+)?", w):
        return (float(w) if "." in w else int(w)), i + 1
    if w in ("a", "an"):
        if i + 1 < n and tok[i + 1] == "couple":
            j = i + 2
            if j < n and tok[j] == "of":
                j += 1
            return 2, j
        if i + 1 < n and tok[i + 1] in AMBIG:
            return "AMBIG", i + 2
        if i + 1 < n and tok[i + 1] == "hundred":
            return _hundred(tok, i + 2, 1)
        return 1, i + 1
    if w == "couple":
        j = i + 1
        if j < n and tok[j] == "of":
            j += 1
        return 2, j
    if w in AMBIG:
        return "AMBIG", i + 1
    if w in TENS:
        v = TENS[w]
        if i + 1 < n and tok[i + 1] in ONES and 0 < ONES[tok[i + 1]] < 10:
            return v + ONES[tok[i + 1]], i + 2
        return v, i + 1
    if w in ONES:
        if i + 1 < n and tok[i + 1] == "hundred":
            return _hundred(tok, i + 2, ONES[w])
        return ONES[w], i + 1
    return None


def _hundred(tok, j, mult):
    v = 100 * mult
    if j < len(tok) and tok[j] == "and":
        r = _num(tok, j + 1)
        if r and isinstance(r[0], int) and r[0] < 100 and tok[j + 1] not in ("a", "an"):
            return v + r[0], r[1]
    r = _num(tok, j)
    if r and isinstance(r[0], int) and r[0] < 100 and tok[j] not in ("a", "an"):
        return v + r[0], r[1]
    return v, j


def _unit(tok, i):
    if i < len(tok) and tok[i] in UNITS:
        if tok[i] in SHORT_UNITS and not (i > 0 and re.fullmatch(r"\d+(\.\d+)?", tok[i - 1])):
            return None
        return UNITS[tok[i]]
    return None


def _and_frac(tok, i):
    """'and a half' / 'and a quarter' / 'and half' -> (alt-birim değeri, yeni_i)."""
    if i < len(tok) and tok[i] == "and":
        j = i + 1
        if j < len(tok) and tok[j] in ("a", "an"):
            j += 1
        if j < len(tok) and tok[j] in FRAC:
            return FRAC[tok[j]], j + 1
    return None


def _add(comp, unit, val):
    comp[unit] = comp.get(unit, 0) + val


def _term(tok, i):
    """Konum i'den başlayan tek bir süre terimi: (comp, yeni_i, en_küçük_birim) ya da None.
    comp {"ambiguous": True} olabilir."""
    n = len(tok)
    w = tok[i] if i < n else None
    # "three quarters of an hour"
    r = _num(tok, i)
    if r and isinstance(r[0], int) and r[1] < n and tok[r[1]] in ("quarters", "quarter"):
        j = r[1] + 1
        if j < n and tok[j] == "of":
            j += 1
        if j < n and tok[j] in ("a", "an"):
            j += 1
        if _unit(tok, j) == "hours" and r[0] in (1, 3):
            return {"minutes": 15 * r[0]}, j + 1, "minutes"
    # "half (an|a) UNIT", "a half UNIT", "(a) quarter (of) (an) hour"
    j = i
    if w in ("a", "an") and j + 1 < n and tok[j + 1] in FRAC:
        j += 1
    if j < n and tok[j] in FRAC:
        f = tok[j]
        k = j + 1
        if k < n and tok[k] == "of":
            k += 1
        if k < n and tok[k] in ("a", "an"):
            k += 1
        u = _unit(tok, k)
        if u and SUB[u]:
            return {SUB[u]: FRAC[f]}, k + 1, SUB[u]
        return None
    # NUM [and a half] UNIT [and a half]
    if r is None:
        return None
    val, j = r
    pre = _and_frac(tok, j)
    if pre:
        j = pre[1]
    u = _unit(tok, j)
    if not u:
        return None
    j += 1
    if val == "AMBIG":
        return {"ambiguous": True}, j, u
    comp, low = {}, u
    if isinstance(val, float):
        whole, frac = int(val), val - int(val)
        # yalnızca yaygın kesirler (.5 / .25 / .75) alt birime açılır; "1.3 minutes" belirsiz sayılır
        if frac and (not SUB[u] or round(frac, 6) not in (0.5, 0.25, 0.75)):
            return {"ambiguous": True}, j, u
        if whole:
            comp[u] = whole
        if frac:
            comp[SUB[u]] = int(round(frac * 60))
            low = SUB[u]
    else:
        comp[u] = val
    post = _and_frac(tok, j)
    if pre or post:
        if pre and post or not SUB[u]:
            return {"ambiguous": True}, j, u
        _add(comp, SUB[u], (pre or post)[0])
        low = SUB[u]
        if post:
            j = post[1]
    return comp, j, low


def find_durations(text: str):
    """Metindeki bütün süreleri bul: [(comp, (tok_start, tok_end)), ...]."""
    tok = tokenize(text)
    out, i = [], 0
    while i < len(tok):
        t = _term(tok, i)
        if not t:
            i += 1
            continue
        comp, j, low = t
        start = i
        # birleşme: [and|,] daha küçük birimli terim
        while not comp.get("ambiguous"):
            k = j
            while k < len(tok) and tok[k] in ("and", ","):
                k += 1
            t2 = _term(tok, k) if k < len(tok) else None
            if not t2 or t2[0].get("ambiguous"):
                break
            c2, j2, low2 = t2
            big2 = min(c2, key=RANK.get)
            if RANK[big2] <= RANK[low]:
                break
            for u, v in c2.items():
                _add(comp, u, v)
            j, low = j2, low2
        out.append(({u: comp[u] for u in ("hours", "minutes", "seconds", "ambiguous") if u in comp},
                    (start, j)))
        i = j
    return out


def parse_duration(text: str):
    """Tam olarak bir (belirsiz olmayan) süre varsa onu döndür, yoksa None."""
    d = find_durations(text)
    if len(d) != 1 or d[0][0].get("ambiguous"):
        return None
    return d[0][0]


def total_seconds(comp) -> int:
    return comp.get("hours", 0) * 3600 + comp.get("minutes", 0) * 60 + comp.get("seconds", 0)


# ----------------------------------------------------------------------------
TESTS = [
    ("set a timer for 10 minutes", {"minutes": 10}),
    ("Timer 5 minutes", {"minutes": 5}),
    ("start a 30 second timer", {"seconds": 30}),
    ("Set a timer for ninety seconds", {"seconds": 90}),
    ("timer for half an hour", {"minutes": 30}),
    ("Give me a timer for two and a half minutes", {"minutes": 2, "seconds": 30}),
    ("set a timer for 1 hour 15 minutes", {"hours": 1, "minutes": 15}),
    ("I need a timer for a quarter of an hour", {"minutes": 15}),
    ("pizza timer for 14 min", {"minutes": 14}),
    ("count down three minutes", {"minutes": 3}),
    ("timer 45 secs", {"seconds": 45}),
    ("Set a timr for 8 minuts", {"minutes": 8}),
    ("set a timer for 1 minute and 30 seconds for the tea", {"minutes": 1, "seconds": 30}),
    ("timer forty five minutes", {"minutes": 45}),
    ("timer forty-five minutes", {"minutes": 45}),
    ("set a timer for an hour", {"hours": 1}),
    ("put a timer on for a minute", {"minutes": 1}),
    ("set a timer for 3 hours and 20 minutes for the roast", {"hours": 3, "minutes": 20}),
    ("remind me in an hour and a half to take the bread out", {"hours": 1, "minutes": 30}),
    ("get me up in an hour and a half", {"hours": 1, "minutes": 30}),
    ("90 minutes timer", {"minutes": 90}),
    ("1h 15m", {"hours": 1, "minutes": 15}),
    ("timer 1h15m", {"hours": 1, "minutes": 15}),
    ("90 secs", {"seconds": 90}),
    ("fifteen min", {"minutes": 15}),
    ("can u set timer 15 min", {"minutes": 15}),
    ("1.5 hours", {"hours": 1, "minutes": 30}),
    ("2.5 minutes", {"minutes": 2, "seconds": 30}),
    ("one and a half hours", {"hours": 1, "minutes": 30}),
    ("a minute and a half", {"minutes": 1, "seconds": 30}),
    ("half a minute", {"seconds": 30}),
    ("a half hour", {"minutes": 30}),
    ("half-hour timer", {"minutes": 30}),
    ("three quarters of an hour", {"minutes": 45}),
    ("quarter hour", {"minutes": 15}),
    ("in a couple of hours", {"hours": 2}),
    ("a couple minutes", {"minutes": 2}),
    ("two hours thirty minutes", {"hours": 2, "minutes": 30}),
    ("2 min, 30 sec", {"minutes": 2, "seconds": 30}),
    ("1 hour, 5 minutes and 10 seconds", {"hours": 1, "minutes": 5, "seconds": 10}),
    ("twenty-five minute pomodoro", {"minutes": 25}),
    ("set a 25 minute timer for my nap", {"minutes": 25}),
    ("an hour and a quarter", {"hours": 1, "minutes": 15}),
    ("in 2 hrs", {"hours": 2}),
    ("10min timer", {"minutes": 10}),
    ("45s plank", {"seconds": 45}),
    ("a hundred and twenty minutes", {"minutes": 120}),
    ("one hundred seconds", {"seconds": 100}),
    ("Wake me up in 20 minutes", {"minutes": 20}),
    ("remind me in ten minutes.", {"minutes": 10}),
    ("Timer for 5 minutes.", {"minutes": 5}),
    # süre YOK ya da belirsiz -> None
    ("set a timer for a few minutes", None),
    ("start a timer please", None),
    ("set an alarm for 7 am", None),
    ("the second song", None),
    ("in several hours", None),
    ("set a timer for 1.3 minutes", None),
    ("remind me in 5 minutes to boil eggs for 10 minutes", None),   # iki süre
    ("half past six", None),
    ("quarter to eight", None),
]


if __name__ == "__main__":
    fail = 0
    for text, exp in TESTS:
        got = parse_duration(text)
        ok = got == exp
        fail += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {text!r:60} -> {got}" + ("" if ok else f"   (beklenen {exp})"))
    # find_durations: iki süreli cümle
    d = find_durations("remind me in 5 minutes to boil eggs for 10 minutes")
    ok = [c for c, _ in d] == [{"minutes": 5}, {"minutes": 10}]
    fail += not ok
    print(f"{'OK  ' if ok else 'FAIL'} find_durations iki süre -> {[c for c, _ in d]}")
    print(f"{len(TESTS) + 1} test, hata: {fail}")
    raise SystemExit(1 if fail else 0)
