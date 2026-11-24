"""v1.1 komut verisini şema v2'ye dönüştürür ve kural tabanlı temizlik yapar.

    python train/convert_v2.py
Girdi : data/commands/train.jsonl + val.jsonl (v1.1, dokunulmaz)
Çıktı : data/commands/v2/converted.jsonl   (temizlenmiş, v2 etiketli; bölme gen_data.py finalize_v2'de)
        data/commands/v2/dropped_convert.jsonl (atılanlar + neden; elle inceleme için)
        results/convert_v2_stats.csv

Temizlik kuralları (clean_v2 -- gen_data.py ek üretimi de AYNI fonksiyonu kullanır):
 1. Süre: set_timer / göreli alarm-reminder örneklerinde cümle duration_parse ile ayrıştırılır.
    v1 -> v2 dönüşümünde ayrıştırılan toplam eski etiketin toplamına (seconds / in_minutes*60)
    EŞİTSE bileşenli etiket yazılır; eşit değilse ya da ayrıştırılamıyorsa örnek atılır
    (hakemin kaçırdığı "half an hour" -> 360 türü süre hatalarını temizler).
    Yeni (zaten v2) örneklerde bileşenlerin birebir aynı olması istenir.
    Etikette süre yokken cümlede süre bulunursa (ör. missing:["duration"] ama "for 5 minutes") atılır.
 2. Saat: cümledeki tek saat ifadesi (7 am, 7:30, quarter to eight, half past six, noon, midnight,
    tonight at 8 ...) clock_parse ile ayrıştırılır; JSON time ile çelişiyorsa atılır. Ayrıştırılamazsa dokunulmaz.
 3. Dolaylı yön: aşağıdaki DIRECTION_RULES; etiket kurala TERS ise atılır.
 4. Metin slotlarındaki (room, location, query, text, label, color) büyük harf küçük harfe çevrilir.
 5. Üslup talimatı sızıntısı ("... but i typped 'stduy'", "no punctuation at all") atılır.
 6. weather/reminder'da söylenen gün (today/tomorrow/weekday) slotta yoksa ya da farklıysa atılır;
    reminder'da "tonight" -> day "today" yoksa atılır (test seti kararı).
 7. query'de "X music" -> "X" kısaltması atılır (query kullanıcının kelimeleriyle yazılır).
Son olarak schema.validate (v2) geçmeyen örnekler atılır.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clock_parse import clock_conflict  # noqa: E402
from duration_parse import find_durations, total_seconds  # noqa: E402
from schema import SLOT_ORDER, dumps, validate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "commands"
OUT = DATA / "v2"
TEXT_SLOTS = ("room", "location", "query", "text", "label", "color")
DAYS = ("today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# ----------------------------------------------------------------------------
# 3. Dolaylı yön kuralları. (desen, intent, yasak etiket koşulu, gerekçe)
# Gerekçe: dolaylı cümlede kullanıcı bir DURUMU şikâyet eder; doğru eylem o durumu
# gideren eylemdir. Hem eğitim verisinde elle bulunan hem de modelin test setinde yaptığı
# hatalar ("too dark" -> off, "chilly" -> delta -1, "can't hear" -> pause) tam olarak bu
# yönün tersine çevrilmesidir. Kurallar yalnızca açıkça TERS olan etiketi yasaklar;
# "freezing, turn off the AC" gibi geçerli kombinasyonları atmamak için thermostat'ta yalnızca
# delta işareti, medyada yalnızca karşı yöndeki ses eylemleri kontrol edilir. Bir cümlede iki
# zıt ipucu birden varsa (ör. "it was cold, now it's too hot") kural uygulanmaz.
# ----------------------------------------------------------------------------
STATE = r"(?:it's|it is|its|i'm|i am|im|so|too|very|really|kinda|kind of|getting|feels?|bit|little|rather|pretty|way)"
DARK = re.compile(r"\b(too dark|so dark|very dark|it's dark|its dark|it is dark|getting dark|pitch black|"
                  r"can't see|cant see|cannot see|can not see|hard to see|barely see|gloomy|need (?:some |more )?light|"
                  + STATE + r"\s+dim)\b")
BRIGHT = re.compile(r"\b(too bright|so bright|very bright|blinding|hurts? my eyes|hurting my eyes|glare|"
                    r"way too bright|really bright)\b")
COLD = re.compile(r"\b(freezing|chilly|shivering|frozen|brr+|nippy|icy|" + STATE + r"\s+(?:a\s+)?(?:bit\s+|little\s+)?cold)\b")
HOT = re.compile(r"\b(stuffy|boiling|sweating|roasting|sweltering|baking|melting|" + STATE
                 + r"\s+(?:a\s+)?(?:bit\s+|little\s+)?(?:hot|warm|humid))\b")
QUIET = re.compile(r"\b(can't hear|cant hear|cannot hear|can not hear|barely hear|hard to hear|too quiet|so quiet|"
                   r"too soft|very quiet|can't make out)\b")
LOUD = re.compile(r"\b(too loud|so loud|very loud|really loud|deafening|hurting my ears|hurts my ears|ears hurt|"
                  r"blasting|way loud)\b")

DIRECTION_RULES = [
    # (olumlu ipucu, olumsuz ipucu, intent, olumlu ipucunda yasak, olumsuz ipucunda yasak)
    (DARK, BRIGHT, "light",
     lambda s: s.get("action") in ("off", "dim"), lambda s: s.get("action") in ("on", "brighten")),
    (COLD, HOT, "thermostat",
     lambda s: isinstance(s.get("delta"), (int, float)) and s["delta"] < 0,
     lambda s: isinstance(s.get("delta"), (int, float)) and s["delta"] > 0),
    (QUIET, LOUD, "media",
     lambda s: s.get("action") in ("volume_down", "pause", "stop"), lambda s: s.get("action") == "volume_up"),
]
# Cümle eylemi açıkça söylüyorsa ("I need to pause the music ... I can't hear the call") dolaylı kural uygulanmaz.
EXPLICIT = {"media": re.compile(r"\b(pause|stop)\b")}


def direction_issue(text, obj):
    low = text.lower().replace("’", "'")
    for pos, neg, intent, bad_pos, bad_neg in DIRECTION_RULES:
        if obj["intent"] != intent:
            continue
        p, n = bool(pos.search(low)), bool(neg.search(low))
        if p and n:
            return None
        if intent in EXPLICIT and EXPLICIT[intent].search(low) and obj["slots"].get("action") in ("pause", "stop"):
            return None
        if p and bad_pos(obj["slots"]):
            return f"direction_{intent}"
        if n and bad_neg(obj["slots"]):
            return f"direction_{intent}"
    return None


def reorder(obj):
    order = SLOT_ORDER[obj["intent"]]
    obj["slots"] = {k: obj["slots"][k] for k in order if k in obj["slots"]}
    return obj


def lowercase_slots(obj):
    changed = False
    for k in TEXT_SLOTS:
        v = obj["slots"].get(k)
        if isinstance(v, str) and v != v.lower():
            obj["slots"][k] = v.lower()
            changed = True
    return changed


def _dur_candidates(text):
    return [c for c, _ in find_durations(text)]


def to_v2(text, obj):
    """v1.1 etiketini v2'ye çevir. (obj_v2, None) ya da (None, neden)."""
    obj = json.loads(json.dumps(obj))
    it, sl = obj["intent"], obj["slots"]
    cands = _dur_candidates(text)
    if it == "set_timer":
        if "seconds" in sl:
            old = sl.pop("seconds")
            good = [c for c in cands if not c.get("ambiguous") and total_seconds(c) == old]
            if not cands:
                return None, "duration_unparsed"
            if len(good) != 1:
                return None, ("duration_mismatch" if not any(c.get("ambiguous") for c in cands) and not good
                              else "duration_ambiguous")
            sl.update(good[0])
        else:
            if cands:
                return None, "duration_in_text_but_missing"
            obj["missing"] = ["duration" if m == "seconds" else m for m in obj.get("missing", [])]
    elif it in ("set_alarm", "reminder"):
        if "in_minutes" in sl:
            old = sl.pop("in_minutes") * 60
            good = [c for c in cands if not c.get("ambiguous") and total_seconds(c) == old]
            if not cands:
                return None, "duration_unparsed"
            if len(good) != 1:
                return None, ("duration_mismatch" if not good and not any(c.get("ambiguous") for c in cands)
                              else "duration_ambiguous")
            c = good[0]
            if "seconds" in c:
                return None, "relative_with_seconds"
            if "hours" in c:
                sl["in_hours"] = c["hours"]
            if "minutes" in c:
                sl["in_minutes"] = c["minutes"]
    return reorder(obj), None


# 5. Üslup talimatı sızıntısı: "typo" / "lower_nopunct" üslubu istenince LLM bazen yazım hatası
# YAPMAK yerine ondan BAHSEDİYOR ("... but i typped 'stduy' by accident", "no punctuation at all").
# Bu cümleler gerçek kullanıcı girdisine benzemez ve ek bilgi içerir -> atılır.
STYLE_LEAK = re.compile(r"\b(typ(?:p\w*|o\w*|ed|ing|e it)|mistyp\w*|misspel\w*|punctuation|spell\w*)\b|typo'd", re.I)


def clean_v2(text, obj, from_v1=False):
    """Ortak temizlik. (obj_v2, None, lowercase_changed) ya da (None, neden, False)."""
    if STYLE_LEAK.search(text):
        return None, "style_instruction_leak", False
    if from_v1:
        obj, why = to_v2(text, obj)
        if why:
            return None, why, False
    else:
        obj = json.loads(json.dumps(obj))
        it, sl = obj["intent"], obj["slots"]
        cands = _dur_candidates(text)
        if it == "set_timer" or (it in ("set_alarm", "reminder") and any(k in sl for k in ("in_hours", "in_minutes"))):
            keys = ("hours", "minutes", "seconds") if it == "set_timer" else ("in_hours", "in_minutes")
            lab = {k.replace("in_", ""): sl[k] for k in keys if k in sl}
            if lab:
                if not cands:
                    return None, "duration_unparsed", False
                good = [c for c in cands if c == lab]
                if len(good) != 1:
                    return None, "duration_mismatch", False
            elif cands:
                return None, "duration_in_text_but_missing", False
    sl = obj["slots"]
    if "time" in sl:
        if clock_conflict(text, sl["time"], sl.get("ampm")):
            return None, "time_mismatch", False
    d = direction_issue(text, obj)
    if d:
        return None, d, False
    # Test setindeki karar: reminder'da "tonight" -> day "today". Bunu taşımayan eski örnekler
    # çelişkili sinyal verir; yeniden etiketlemek yerine atılır.
    if (obj["intent"] == "reminder" and re.search(r"\btonight\b", text.lower()) and "day" not in sl
            and not any(k in sl for k in ("in_hours", "in_minutes"))):
        return None, "tonight_without_day", False
    # 6. Söylenen gün slotta yok / farklı (weather, reminder): "weather in boston today" -> day eksik.
    # Test setindeki t147 hatası ("Will it rain tomorrow?" -> day yok) bu etiket gürültüsünden geliyor.
    if obj["intent"] in ("weather", "reminder") and not any(k in sl for k in ("in_hours", "in_minutes")):
        said = [d for d in DAYS if re.search(r"\b" + d + r"\b", text.lower())]
        if said and ("day" not in sl or sl["day"] not in said):
            return None, "day_said_not_in_slot", False
    # 8. cancel: hedef açıkça söylenmişken ("cancel the coffee alarm") missing:["target"] yazılmış -> at.
    #    "an alarm or a timer" gibi belirsiz cümleler (birden fazla hedef ya da "or") korunur.
    if obj["intent"] == "cancel" and "target" in obj.get("missing", []):
        low = text.lower()
        named = {t for t in ("alarm", "timer", "reminder") if re.search(r"\b" + t + r"s?\b", low)}
        if len(named) == 1 and not re.search(r"\bor\b", low):
            return None, "cancel_target_said_but_missing", False
    # 7. query kullanıcının kelimeleriyle yazılır: "play some rock music" -> "rock music" (test kuralı);
    #    "bts music" -> "bts" kısaltması atılır.
    q = sl.get("query")
    if isinstance(q, str) and not q.endswith("music") and re.search(re.escape(q.lower()) + r" music\b", text.lower()):
        return None, "query_truncated", False
    lc = lowercase_slots(obj)
    ok, reason = validate(obj)
    if not ok:
        return None, "v2_invalid", False
    return obj, None, lc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("train", "val"):
        for l in open(DATA / f"{name}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            rows.append((name, r))
    drops, kept, n_lc, n_dur_conv = Counter(), [], 0, Counter()
    dropped = []
    for src, r in rows:
        obj = json.loads(r["json"])
        new, why, lc = clean_v2(r["text"], obj, from_v1=True)
        if why:
            drops[why] += 1
            dropped.append({"src": src, "text": r["text"], "json_v1": r["json"], "reason": why})
            continue
        n_lc += lc
        # süre içeren ve bileşenli etikete çevrilen örnekler (seconds:N -> seconds:N gibi aynı kalanlar dahil)
        if (obj["intent"] == "set_timer" and "seconds" in obj["slots"]) or "in_minutes" in obj["slots"]:
            n_dur_conv[obj["intent"]] += 1
        kept.append({"text": r["text"], "json": dumps(new), "intent": new["intent"], "src": src})
    with open(OUT / "converted.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "dropped_convert.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = [("total", "input", len(rows)), ("total", "kept", len(kept)), ("total", "dropped", len(dropped)),
             ("total", "lowercased", n_lc)]
    stats += [("duration_converted", k, v) for k, v in sorted(n_dur_conv.items())]
    stats += [("dropped_reason", k, v) for k, v in drops.most_common()]
    dur_by = Counter(json.loads(d["json_v1"])["intent"] for d in dropped)
    stats += [("dropped_by_intent", k, v) for k, v in sorted(dur_by.items())]
    with open(ROOT / "results" / "convert_v2_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "value"])
        w.writerows(stats)
    for s in stats:
        print(*s, sep=",")


if __name__ == "__main__":
    main()
