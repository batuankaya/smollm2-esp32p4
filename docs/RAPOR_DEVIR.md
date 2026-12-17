# Tez tarzı rapor — yeni sohbete devir notu

**Biçim: bitirme tezi** (kapak, onay/etik sayfası, özet–abstract, içindekiler, şekil/tablo listeleri, simge ve kısaltmalar, bölümler, kaynakça, ekler). Üniversitenin (Afyon Kocatepe Üniversitesi) tez yazım kılavuzu varsa kullanıcıdan iste; yoksa standart Türkçe bitirme tezi düzeni.

Amaç: `docs/report_draft.md` (573 satır, 10 bölüm taslağı) temel alınarak tez biçiminde nihai rapor yazmak. Proje bitti; tüm kod, ölçüm ve commit'ler `main`'de.

## Kaynaklar
- Taslak: `docs/report_draft.md` (Bölüm 6.7 = PFor özeti, tam metin `docs/pfor_comparison.md`)
- Ana tablolar: `results/main_table.md` (+ `main_table_A.csv`, `main_table_B*.csv`); rapordaki Tablo 1/2/5 bununla hücre hücre eşit
- Tüm ölçümler: `results/*.csv` (ptq_bits, qat_bpb, lineB_bpb_ctx1024, e2e_latency, esp_bench, env_info, hparams_final, task_eval...)
- Proje bağlamı: `CLAUDE.md`, `PLAN.md`, `README.md`

## Kurallar (CLAUDE.md'den)
- Her sayı bir CSV'den, kaynağıyla; elle yazma/tahmin yok.
- Perplexity bits-per-byte olarak (ctx 1024/stride 512 ana; ctx 2048/stride 1024 baseline protokolü — karıştırma).
- Hat A (komut→JSON) ve Hat B (düz metin) ikisi de her tabloda; başlamayan varsa açıkça "yapılmadı".
- test_v3 yalnız raporlama; seçim dev_v3 ile (ara adayların test_v3'ü de görünür, sınırlılık olarak yazıldı).
- WiFi SSID/şifre rapora/loglara yazılmaz.
- Kısa, sade Türkçe; kullanıcı kodu sunumda açıklayabilmeli.

## Açık kalemler
- Colab GPU adı/VRAM kayıtlı değil (`{{TODO}}`, satır 126) — kullanıcıdan öğren ya da "bilinmiyor" yaz.
- Kaynakça: SmolLM2 (COLM 2025) ve WikiText (ICLR 2017) künyeleri doğrulanmadı.
- PFor'un gerçek yazar adı depoda yok; kaynakçada GitHub kullanıcısı `cyfrit`.
- PC_tok_s birkaç satırda "aynı şekilli ternary" eşleşmesiyle geliyor (dipnotlu).
- Kart hızı: 2.878 tok/s (20 gramerli koşu medyanı); 2.885 aynı logun 40 koşu medyanı.
- Slayt iskeleti (Bölüm 10) tez metninden ayrı tutulabilir.
