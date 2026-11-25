"""Elle yazılmış test kaynağını (data/commands/test_draft_src.txt) JSONL + gözden geçirme tablosuna çevirir.

Kaynak satır biçimi:  cümle || json || zorluk || not     (# ile başlayan satırlar yorum)
Çıktılar: data/commands/test_draft.jsonl, data/commands/test_draft_review.md
Örnek (v3): python eval/build_testset.py --src data/commands/test_v3_part1_src.txt data/commands/test_v3_part2_src.txt
    --out data/commands/test_v3.jsonl --review data/commands/test_v3_review.md --id_prefix u
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/commands/test_draft_src.txt"
OUT = ROOT / "data/commands/test_draft.jsonl"
MD = ROOT / "data/commands/test_draft_review.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", default=[str(SRC)], help="bir ya da daha çok kaynak dosya (art arda eklenir)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--review", default=str(MD))
    ap.add_argument("--id_prefix", default="t")
    args = ap.parse_args()
    out, md = Path(args.out), Path(args.review)
    out.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    entries = [(Path(sp), ln, line) for sp in args.src
               for ln, line in enumerate(Path(sp).read_text(encoding="utf-8").splitlines(), 1)]
    for sp, ln, line in entries:
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("||")]
        if len(parts) != 4:
            raise SystemExit(f"{sp.name} satır {ln}: 4 alan bekleniyordu, {len(parts)} bulundu")
        text, js, diff, note = parts
        obj = json.loads(js)  # anahtar sırası korunur (dict ekleme sırası)
        rows.append({
            "id": f"{args.id_prefix}{len(rows) + 1:03d}",
            "text": text,
            "json": json.dumps(obj, separators=(",", ":"), ensure_ascii=False),
            "intent": obj["intent"],
            "difficulty": diff,
            "note": note,
        })

    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    esc = lambda s: s.replace("|", "\\|")
    lines = ["# Test seti taslağı (gözden geçirme)", "",
             "| id | cümle | beklenen JSON | zorluk | not |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {esc(r['text'])} | `{r['json']}` | {r['difficulty']} | {esc(r['note'])} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} örnek yazıldı → {out}, {md}")


if __name__ == "__main__":
    main()
