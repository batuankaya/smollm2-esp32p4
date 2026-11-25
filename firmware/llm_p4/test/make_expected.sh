#!/usr/bin/env bash
# PC referansini uretir: orijinal llama2.c run.c (pc_ref.c) ile greedy uretim -> expected_260k.txt
# Ayrica ESP portunu (main/llm.c) PC'de derleyip ayni token'lari urettigini kontrol eder.
#
# Kullanim (Git Bash):  bash firmware/llm_p4/test/make_expected.sh
# Ternary v3 (flash bolumu modu):  bash firmware/llm_p4/test/make_expected.sh ternary [check_ternary_pc.py args]
#   -> firmware'in llm.c'sini PC'de runt.exe ile bayt bayt karsilastirir (results/esp_ternary_pc_check.csv),
#      models/ altina tokenizer/gramer/prompt id'lerini koyar, test/expected_ternary.txt'yi yazar.
# Derleyici: CC ortam degiskeni; yoksa w64devkit gcc (C:/Users/user/esp/w64devkit) ya da PATH'teki gcc.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "${1:-}" = "ternary" ]; then
    shift
    PY="${PYTHON:-C:/Users/user/venvs/smollm-esp/Scripts/python.exe}"
    PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES= exec "$PY" "$HERE/check_ternary_pc.py" "$@"
fi
ROOT="$HERE/.."
MODELS="$ROOT/models"
OUT="$HERE/out"
mkdir -p "$OUT"

if [ -z "${CC:-}" ]; then
    if [ -x /c/Users/user/tools/w64devkit/bin/gcc.exe ]; then CC=/c/Users/user/tools/w64devkit/bin/gcc.exe
    elif [ -x /c/Users/user/esp/w64devkit/bin/gcc.exe ]; then CC=/c/Users/user/esp/w64devkit/bin/gcc.exe; else CC=gcc; fi
fi
PROMPT="${PROMPT:-Once upon a time}"
STEPS="${STEPS:-256}"
MODEL="$MODELS/stories260K.bin"
TOK="$MODELS/tok512.bin"
[ -f "$MODEL" ] && [ -f "$TOK" ] || { echo "models/stories260K.bin ve tok512.bin yok (idf.py build onlari indirir)"; exit 1; }

# -ffast-math YOK, -ffp-contract=off: IEEE float, FMA birlestirme yok (ESP'deki LLM_STRICT_FP ile ayni)
CFLAGS=(-O2 -ffp-contract=off -std=gnu11)
EXTRA=()
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*|Windows_NT*)
    # Orijinal win.c/win.h yeni mingw-w64 ile cakisiyor: clock_gettime iki kez bildiriliyor
    # (IN_WINPTHREAD bunu onler) ve GCC>=14 VirtualProtect isaretci tipini hata sayiyor.
    EXTRA=("$ROOT/third_party/llama2c/win.c" -DIN_WINPTHREAD -Wno-error=incompatible-pointer-types -w) ;;
esac

echo "[1/3] orijinal run.c derleniyor ($CC)"
"$CC" "${CFLAGS[@]}" -o "$OUT/pc_ref" "$HERE/pc_ref.c" "${EXTRA[@]}" -lm
echo "[2/3] ESP portu (main/llm.c) PC icin derleniyor"
"$CC" "${CFLAGS[@]}" -o "$OUT/host_llm" "$HERE/host_main.c" "$ROOT/main/llm.c" "$ROOT/main/constrained.c" -lm

"$OUT/pc_ref" "$MODEL" "$TOK" "$PROMPT" "$STEPS" > "$OUT/pc_ref.log"
"$OUT/host_llm" "$MODEL" "$TOK" "$PROMPT" "$STEPS" > "$OUT/host_llm.log"

sha() { sha256sum "$1" | cut -d' ' -f1; }
{
  echo "# PC referansi: orijinal llama2.c run.c (commit 350e04f, third_party/llama2c) + test/pc_ref.c"
  echo "# model=stories260K.bin sha256=$(sha "$MODEL")"
  echo "# tokenizer=tok512.bin sha256=$(sha "$TOK")"
  echo "# prompt=\"$PROMPT\" steps=$STEPS temperature=0.0 (greedy)"
  echo "# derleyici: $("$CC" --version | head -1) | bayraklar: ${CFLAGS[*]}"
  echo "# uretim: bash test/make_expected.sh  ($(date -u +%Y-%m-%dT%H:%MZ))"
  grep '^LLM_TOKENS:' "$OUT/pc_ref.log"
} > "$HERE/expected_260k.txt"
sed -n '/^LLM_TEXT_BEGIN$/,/^LLM_TEXT_END$/p' "$OUT/pc_ref.log" | sed '1d;$d' > "$HERE/expected_260k_text.txt"
echo "yazildi: test/expected_260k.txt ($(grep '^LLM_TOKENS:' "$HERE/expected_260k.txt" | wc -w | awk '{print $1-1}') token)"

echo "[3/3] ESP portu (PC'de) vs orijinal run.c:"
python "$HERE/compare_tokens.py" "$OUT/host_llm.log" "$HERE/expected_260k.txt"
