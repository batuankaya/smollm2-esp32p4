"""Elle yazılmış test kaynağını (data/commands/test_draft_src.txt) JSONL + gözden geçirme tablosuna çevirir.

Kaynak satır biçimi:  cümle || json || zorluk || not     (# ile başlayan satırlar yorum)
Çıktılar: data/commands/test_draft.jsonl, data/commands/test_draft_review.md
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/commands/test_draft_src.txt"
OUT = ROOT / "data/commands/test_draft.jsonl"
MD = ROOT / "data/commands/test_draft_review.md"


def main():
    rows = []
    for ln, line in enumerate(SRC.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("||")]
        if len(parts) != 4:
            raise SystemExit(f"satır {ln}: 4 alan bekleniyordu, {len(parts)} bulundu")
        text, js, diff, note = parts
        obj = json.loads(js)  # anahtar sırası korunur (dict ekleme sırası)
        rows.append({
            "id": f"t{len(rows) + 1:03d}",
            "text": text,
            "json": json.dumps(obj, separators=(",", ":"), ensure_ascii=False),
            "intent": obj["intent"],
            "difficulty": diff,
            "note": note,
        })

    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    esc = lambda s: s.replace("|", "\\|")
    lines = ["# Test seti taslağı (gözden geçirme)", "",
             "| id | cümle | beklenen JSON | zorluk | not |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {esc(r['text'])} | `{r['json']}` | {r['difficulty']} | {esc(r['note'])} |")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} örnek yazıldı → {OUT.relative_to(ROOT)}, {MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
