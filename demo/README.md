# Akıllı ev demosu (sunucu + three.js)

ESP32-P4 üzerindeki ternary SmolLM2 komutu JSON'a çevirir, WiFi ile bu sunucuya `POST` eder; sunucu ev durumunu günceller ve tarayıcıdaki 3B eve canlı (SSE) yansıtır. İnternet gerekmez (three.js `web/vendor/` içinde, sürüm 0.160.0; bloom için `vendor/postprocessing/` + `vendor/shaders/` aynı sürümün `examples/jsm` dosyaları).

## Çalıştırma

```
C:/Users/user/venvs/smollm-esp/Scripts/python.exe demo/server.py
```

Açılışta PC'nin LAN IP'si yazılır → tarayıcıda `http://<ip>:8000/`, ESP menuconfig'te sunucu = bu IP, port 8000. Seçenekler: `--port`, `--threads` (runt OpenMP), `--model/--tokenizer_bin/--hf_tokenizer/--grammar/--runt` (yollar). Windows güvenlik duvarı ilk açılışta izin sorarsa "özel ağ"a izin verin.

Kart yoksa sağdaki kutuya yazılan cümle **aynı modelle** PC'de çalışır (`/api/simulate` → `export/c_ref/runt.exe QA4_v8k_L24_e16_t2.bin -g grammar_v2.bin`, greedy). `runt.exe` yoksa: `export PATH=/c/Users/user/tools/w64devkit/bin:$PATH && make -C export/c_ref runt.exe`.

## Protokol

| Uç | Gövde / çıktı |
|---|---|
| `POST /api/command` | `{"source":"esp32p4"\|"pc","text":"...","json":"<ham model çıktısı>","stats":{"n_tokens","ms","tok_s","cores"}}` → `{"ok":true,"reply":"..."}` |
| `POST /api/simulate` | `{"text":"..."}` → modeli PC'de çalıştırır, sonra `/api/command` gibi (`source:"pc"`) |
| `GET /api/events` | SSE; her olay `{"command","state","reply"}` (alarm/zamanlayıcı çalınca `alert`) |
| `GET /api/state`, `GET /api/history`, `POST /api/reset` | durum, son komutlar, sıfırlama |

## Anlam kararları
- **İki katlı ev.** Zemin kat: living room, kitchen, hallway (merdiven), downstairs bathroom (WC), garage. Üst kat: bedroom, kids room, office, bathroom.
- Eş anlamlılar `server.py` → `ROOM_SYNONYMS` (lounge→living room, study→office, nursery→kids room, toilet/wc/guest bathroom→downstairs bathroom…). **Yalın "bathroom" = üst kattaki ana banyo**; "downstairs/ground floor" niteleyicisi varsa ("the bathroom downstairs") WC'ye gider.
- Kat grupları: "upstairs / upper floor / first floor" → üst kattaki 4 oda; "downstairs / ground floor" → zemin kattaki 5 oda ("first floor" İngiliz/Türk kullanımıyla üst kat). Evde olmayan oda (attic, basement) → "There is no attic in this house."
- **Oda söylenmeyen ışık/termostat komutu tüm odalara uygulanır.** dim/brighten ±25, set → parlaklık/renk.
- `ampm:false` → en yakın gelecek saat (sabah/akşam); `in_hours/in_minutes` şimdiye eklenir; süreler `h*3600+m*60+s` sunucuda.
- `missing` → cevap geri soru sorar, ekranda soru kutusu; `unknown` → "I can't do that yet".
- Hava durumu çevrimdışı yer tutucudur (konum/gün gösterilir, tahmin yok).

## 3B sahne (web/app.js)
- Bebek evi kesiti: ön duvarlar alçak, çatı yok, iç bölmeler 1.3 m. Sağ üstteki çubuk: **Floors** Both (üst kat 2.6 m kaldırılmış) / Ground (üst kat gizli) / Upper (kat yerinde); **Sky** Auto (odaların yarısından azı yanıyorsa gece) / Day / Night; **Quality** High (gölge + gece bloom, piksel oranı ≤1.5) / Low (gölge ve bloom yok, piksel oranı 1); **Auto camera**: her komutta etkilenen odaya yaklaşır, 6 sn sonra geri döner (fareyle kamerayı tutunca geri dönmez); zemin kat odasına odaklanırken üst kat geçici olarak yukarı kalkar. Kısayollar: 1/2/3 kat, d/n/a gökyüzü, h genel görünüm. Ayarlar tarayıcıda saklanır; URL ile de verilebilir (`/?floor=upper&sky=night&q=low&autocam=0`).
- Animasyonlar: hoparlör notaları + ekolayzır + TV ışığı (müzik çalarken), oda termostat panelleri (turuncu ısıtma >21.25°, mavi soğutma <20.75°, yeşil sabit), çalan alarmda titreyen saat (yatak odası), fırında zamanlayıcı ışığı + mutfak etiketinde ilerleme halkası, gece pencerelerden ve lambalardan sızan ışık.
- Performans: statik geometri malzeme başına tek mesh'e birleştirilir (vertex color), dokular canvas'ta üretilir; ~75 draw call. Ekranda fps sayacı var; dizüstü iGPU'da takılırsa **Low**.

## Test
`python demo/smoke_test.py` — kendi sunucusunu 8765'te açar, test setinden cümleleri PC modeliyle gönderir, ESP gibi elle (ve bozuk JSON'lu) `/api/command` yollar; durum değişimini (hedef dışı odalar değişmemeli), oda adı → oda eşleme tablosunu (`room_map` satırları), SSE olaylarını ve web dosyalarını kontrol eder → `results/demo_smoke.csv`.
