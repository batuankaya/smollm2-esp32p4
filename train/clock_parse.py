"""Kural tabanlı saat ifadesi ayrıştırıcı -- yalnızca etiket TUTARLILIK kontrolü için.

Amaç saati üretmek değil, JSON'daki time/ampm ile cümlenin çelişip çelişmediğini yakalamak
(ör. "quarter to eight" -> "08:00" ya da "midnight" -> "12:00" gibi hakemin kaçırdığı hatalar).
Emin olmadığı her durumda (saat bulunamadı, birden fazla farklı saat var) None döner ve
örneğe dokunulmaz.

    clock_conflict("set an alarm for quarter to eight", "08:00") -> "minute 45 != 00"
    clock_conflict("alarm at 7 pm", "19:00")                      -> None (tutarlı)
"""
from __future__ import annotations

import re

ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
        "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50}
SMALL = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}

AM_RE = re.compile(r"(?<![a-z])a\.?m\.?(?![a-z])|\bmorning\b")
PM_RE = re.compile(r"(?<![a-z])p\.?m\.?(?![a-z])|\b(afternoon|evening|tonight|night)\b")
DUR_AFTER = r"(?![:.]\d)(?!\s*(?:min|mins|minutes?|hours?|hrs?|secs?|seconds?|percent|%|degrees?|°|\d))"


def words_to_digits(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", t)
    t = re.sub(r"\b(" + "|".join(TENS) + r")\s+(" + "|".join(SMALL) + r")\b",
               lambda m: str(TENS[m.group(1)] + ONES[m.group(2)]), t)
    t = re.sub(r"\b(" + "|".join(TENS) + r")\b", lambda m: str(TENS[m.group(1)]), t)
    t = re.sub(r"\b(" + "|".join(ONES) + r")\b", lambda m: str(ONES[m.group(1)]), t)
    t = re.sub(r"\b(\d{1,2})\s+o(?:h)?\s+(\d)\b", r"\1:0\2", t)        # six oh five -> 6:05
    return t


def find_clocks(text: str):
    """[(h, m, kind)] -- kind: 'hm' (h 0-23 duyulduğu gibi), 'noon', 'midnight'."""
    t = words_to_digits(text)
    found = []
    used = []

    def add(span, h, m, kind="hm"):
        if any(a < span[1] and span[0] < b for a, b in used):
            return
        used.append(span)
        found.append((h, m, kind))

    for m in re.finditer(r"\b(noon|midday)\b", t):
        add(m.span(), 12, 0, "noon")
    for m in re.finditer(r"\bmidnight\b", t):
        add(m.span(), 0, 0, "midnight")
    # half past six / quarter to eight / 20 past 6 / 10 to 7
    for m in re.finditer(r"\b(?:a\s+)?(half|quarter|\d{1,2})\s+(?:minutes?\s+)?(past|after|to|till|til)\s+"
                         r"(\d{1,2}|noon|midnight)\b", t):
        a, rel, hh = m.groups()
        mins = {"half": 30, "quarter": 15}.get(a) or int(a)
        if rel in ("to", "till", "til") and a == "half":
            continue
        if not 1 <= mins <= 59:
            continue
        h = {"noon": 12, "midnight": 0}.get(hh)
        h = int(hh) if h is None else h
        if h > 24:
            continue
        if rel in ("past", "after"):
            add(m.span(), h, mins)
        else:
            add(m.span(), (h - 1) % 24 if h else 23, 60 - mins)
    for m in re.finditer(r"\b(\d{1,2})[:.](\d{2})(?!\d)", t):
        h, mi = int(m.group(1)), int(m.group(2))
        if h <= 23 and mi <= 59 and (":" in m.group(0) or re.match(r"\s*[ap]\.?m", t[m.end():])):
            add(m.span(), h, mi)
    # spoken "7 10 pm" (seven ten pm), "4 15 am" -- tek saatli am/pm kalıbından ÖNCE
    for m in re.finditer(r"\b(\d{1,2})\s+(\d{2})\s*(?:a\.?m\.?|p\.?m\.?|o'?clock)(?![a-z])", t):
        h, mi = int(m.group(1)), int(m.group(2))
        if 1 <= h <= 12 and 0 <= mi <= 59:
            add(m.span(), h, mi)
    for m in re.finditer(r"\b(\d{1,2})\s*(?:o'?clock|a\.?m\.?|p\.?m\.?)(?![a-z])", t):
        h = int(m.group(1))
        if 0 <= h <= 23:
            add(m.span(), h, 0)
    # spoken "7 30" (seven thirty), "6 15" -- herhangi bir yerde, ardından birim yoksa
    for m in re.finditer(r"\b(\d{1,2})\s+(\d{2})\b" + DUR_AFTER, t):
        h, mi = int(m.group(1)), int(m.group(2))
        if 1 <= h <= 12 and 10 <= mi <= 59:
            add(m.span(), h, mi)
    # bare "at 7" / "for 7" (sonrasında birim yoksa)
    for m in re.finditer(r"\b(?:at|for|until|by|around)\s+(\d{1,2})\b" + DUR_AFTER, t):
        h = int(m.group(1))
        if 1 <= h <= 23:
            add(m.span(1), h, 0)
    return found


def clock_conflict(text: str, time_str: str, ampm_flag=None):
    """Cümledeki tek saat ifadesi JSON'daki time ile çelişiyorsa açıklama döndür, yoksa None."""
    clocks = set(find_clocks(text))
    if len(clocks) != 1:
        return None
    h, m, kind = next(iter(clocks))
    H, M = int(time_str[:2]), int(time_str[3:])
    if kind == "noon":
        return None if (H, M) == (12, 0) else f"noon != {time_str}"
    if kind == "midnight":
        return None if (H, M) == (0, 0) else f"midnight != {time_str}"
    if m != M:
        return f"minute {m:02d} != {M:02d}"
    if h >= 13 or (h == 0):
        return None if H == h else f"24h {h} != {H}"
    if h % 12 != H % 12:
        return f"hour {h} != {H}"
    low = text.lower()
    am, pm = bool(AM_RE.search(low)), bool(PM_RE.search(low))
    if am and not pm and H >= 12:
        return f"am context but {time_str}"
    if pm and not am and H < 12:
        # "12 at night" / "night" belirsizliği: 12 -> 00 da olabilir; dokunma
        if h == 12:
            return None
        return f"pm context but {time_str}"
    return None


TESTS = [
    ("set an alarm for quarter to eight", "07:45", None),
    ("set an alarm for quarter to eight", "08:00", "minute"),
    ("wake me at half past five", "05:30", None),
    ("Alarm for noon please", "12:00", None),
    ("Alarm for noon please", "10:00", "noon"),
    ("Set an alarm for midnight", "12:00", "midnight"),
    ("Set an alarm for midnight", "00:00", None),
    ("please set an alarm for twenty past six", "06:20", None),
    ("um wake me up at quarter past nine tonight", "21:15", None),
    ("um wake me up at quarter past nine tonight", "21:30", "minute"),
    ("um wake me up at quarter past nine tonight", "09:15", "pm"),
    ("alarm at 9pm", "21:00", None),
    ("alarm at 9pm", "09:00", "pm"),
    ("set alarm 10:15 pm", "22:15", None),
    ("alarm 14:30", "14:30", None),
    ("wake me up at seven thirty", "07:30", None),
    ("remind me at 9 tomorrow to send the report", "09:00", None),
    ("set a timer for 10 minutes", "07:00", None),              # saat yok
    ("remind me at 5 to call mom at 6", "05:00", None),         # iki saat -> dokunma
    ("set an alarm for six in the evening", "18:00", None),
    ("set an alarm for six in the evening", "06:00", "pm"),
    ("Alarm at 12 pm", "12:00", None),
    ("alarm at 12 am", "00:00", None),
    ("six oh five alarm", "06:05", None),
    ("Could you please set an alarm for seven ten pm", "19:10", None),
    ("Could you please set an alarm for seven ten pm", "21:10", "hour"),
    ("set an alarm for six fifteen am every day", "06:15", None),
    ("set an alarm for half past six repeating on weekdays", "06:45", "minute"),
    ("alarm seven forty five", "07:45", None),
    ("remind me at 5:45pm today", "17:45", None),
]

if __name__ == "__main__":
    fail = 0
    for text, t, exp in TESTS:
        got = clock_conflict(text, t)
        ok = (got is None) if exp is None else (got is not None and exp in got)
        fail += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {text!r:50} {t} -> {got}")
    print(f"{len(TESTS)} test, hata: {fail}")
    raise SystemExit(1 if fail else 0)
