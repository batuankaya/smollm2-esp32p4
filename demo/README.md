# Akıllı ev demosu (sunucu + three.js)

ESP32-P4 üzerindeki ternary SmolLM2 komutu JSON'a çevirir, WiFi ile bu sunucuya `POST` eder; sunucu ev durumunu günceller ve tarayıcıdaki 3B eve canlı (SSE) yansıtır. İnternet gerekmez (three.js `web/vendor/` içinde, sürüm 0.160.0).

## Çalıştırma

```
C:/Users/user/venvs/smollm-esp/Scripts/python.exe demo/server.py
```

Açılışta PC'nin LAN IP'si yazılır → tarayıcıda `http://<ip>:8000/`, ESP menuconfig'te sunucu = bu IP, port 8000. Seçenekler: `--port`, `--threads` (runt OpenMP), `--model/--tokenizer_bin/--hf_tokenizer/--grammar/--runt` (yollar). Windows güvenlik duvarı ilk açılışta izin sorarsa "özel ağ"a izin verin.

Kart yoksa sağdaki kutuya yazılan cümle **aynı modelle** PC'de çalışır (`/api/simulate` → `export/c_ref/runt.exe QA_v8k_L24_t2.bin -g grammar_v2.bin`, greedy). `runt.exe` yoksa: `export PATH=/c/Users/user/tools/w64devkit/bin:$PATH && make -C export/c_ref runt.exe`.

## Protokol

| Uç | Gövde / çıktı |
|---|---|
| `POST /api/command` | `{"source":"esp32p4"\|"pc","text":"...","json":"<ham model çıktısı>","stats":{"n_tokens","ms","tok_s","cores"}}` → `{"ok":true,"reply":"..."}` |
| `POST /api/simulate` | `{"text":"..."}` → modeli PC'de çalıştırır, sonra `/api/command` gibi (`source:"pc"`) |
| `GET /api/events` | SSE; her olay `{"command","state","reply"}` (alarm/zamanlayıcı çalınca `alert`) |
| `GET /api/state`, `GET /api/history`, `POST /api/reset` | durum, son komutlar, sıfırlama |

## Anlam kararları
- Odalar: living room, kitchen, bedroom, bathroom, hallway, office (eş anlamlılar: lounge→living room, study→office, kids room→bedroom…). Evde olmayan oda (garage) → "There is no garage".
- **Oda söylenmeyen ışık/termostat komutu tüm odalara uygulanır.** dim/brighten ±25, set → parlaklık/renk.
- `ampm:false` → en yakın gelecek saat (sabah/akşam); `in_hours/in_minutes` şimdiye eklenir; süreler `h*3600+m*60+s` sunucuda.
- `missing` → cevap geri soru sorar, ekranda soru kutusu; `unknown` → "I can't do that yet".
- Hava durumu çevrimdışı yer tutucudur (konum/gün gösterilir, tahmin yok).

## Test
`python demo/smoke_test.py` — kendi sunucusunu 8765'te açar, test setinden cümleleri PC modeliyle gönderir, ESP gibi elle (ve bozuk JSON'lu) `/api/command` yollar; durum değişimini, SSE olaylarını ve web dosyalarını kontrol eder → `results/demo_smoke.csv`.
