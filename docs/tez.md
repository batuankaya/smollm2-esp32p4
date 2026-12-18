<div align="center">

**T.C.**<br>
**AFYON KOCATEPE ÜNİVERSİTESİ**<br>
**{{FAKÜLTE ADI}}**<br>
**{{BÖLÜM ADI}}**<br>
<br>
**BİTİRME TEZİ**<br>
<br>
**SmolLM2-135M DİL MODELİNİN SIKIŞTIRILARAK ESP32-P4 MİKRODENETLEYİCİSİNDE ÇEVRİMDIŞI ÇALIŞTIRILMASI**<br>
<br>
**{{AD SOYAD}}**<br>
**{{ÖĞRENCİ NO}}**<br>
<br>
**Danışman**<br>
**{{UNVAN AD SOYAD}}**<br>
<br>
**AFYONKARAHİSAR**<br>
**{{AY YIL}}**<br>

</div>


---


<div align="center">

**T.C.**<br>
**AFYON KOCATEPE ÜNİVERSİTESİ**<br>
**{{FAKÜLTE ADI}}**<br>
**{{BÖLÜM ADI}}**<br>
<br>
**SmolLM2-135M DİL MODELİNİN SIKIŞTIRILARAK ESP32-P4 MİKRODENETLEYİCİSİNDE ÇEVRİMDIŞI ÇALIŞTIRILMASI**<br>
<br>
**{{AD SOYAD}}**<br>
<br>
**BİTİRME TEZİ**<br>
<br>
**Danışman**<br>
**{{UNVAN AD SOYAD}}**<br>
<br>
**AFYONKARAHİSAR**<br>
**{{AY YIL}}**<br>

</div>


---


# ONAY SAYFASI

{{AD SOYAD}} tarafından hazırlanan "SmolLM2-135M Dil Modelinin Sıkıştırılarak ESP32-P4 Mikrodenetleyicisinde Çevrimdışı Çalıştırılması" başlıklı bu çalışma, {{TARİH}} tarihinde yapılan sınav sonucunda oy birliği / oy çokluğu ile {{BÖLÜM ADI}} bitirme tezi olarak kabul edilmiştir.

Danışman: {{UNVAN AD SOYAD}}

| Jüri | Unvan, Ad Soyad | Kurum | İmza |
|---|---|---|---|
| Başkan | {{...}} | {{...}} | |
| Üye | {{...}} | {{...}} | |
| Üye | {{...}} | {{...}} | |


---


# BİLİMSEL ETİK BİLDİRİM SAYFASI

Bu tezin yazımında bilimsel etik kurallarına uyulduğunu; başkalarının eserlerinden yararlanılması durumunda bilimsel normlara uygun olarak atıfta bulunulduğunu; kullanılan verilerde herhangi bir tahrifat yapılmadığını; tezin herhangi bir kısmının bu üniversite veya başka bir üniversitedeki başka bir tez çalışması olarak sunulmadığını beyan ederim.

Tezde raporlanan tüm sayısal sonuçlar, proje deposundaki ölçüm betiklerinin `results/` klasörüne yazdığı CSV dosyalarından alınmıştır. Her sayının kaynağı Ek A'da listelenmiştir.

{{Yapay zekâ destekli araçların (kod yazımı, kod denetimi, metin düzenleme) kullanımına ilişkin beyan: üniversitenin ve danışmanın kuralına göre doldurunuz.}}

{{TARİH}}

{{AD SOYAD}}


---


# ÖNSÖZ

Bu çalışmada, hazır bir küçük dil modelinin hangi sıkıştırma adımlarıyla bir mikrodenetleyiciye sığdırılabileceği ve sığdırıldıktan sonra ne kadar doğru ve ne kadar hızlı çalıştığı uçtan uca incelenmiştir. Çalışmanın her aşamasında sonuçların ölçülebilir, yeniden üretilebilir ve kaynağıyla gösterilebilir olmasına özen gösterilmiştir.

{{Teşekkür metni: danışman, aile, destek veren kişi ve kurumlar.}}

{{AY YIL}}

{{AD SOYAD}}


---


# ÖZET

**SmolLM2-135M DİL MODELİNİN SIKIŞTIRILARAK ESP32-P4 MİKRODENETLEYİCİSİNDE ÇEVRİMDIŞI ÇALIŞTIRILMASI**

{{AD SOYAD}}

Afyon Kocatepe Üniversitesi, {{BÖLÜM ADI}}, Bitirme Tezi

Danışman: {{UNVAN AD SOYAD}}

Bu tezde, 134.5 milyon parametreli SmolLM2-135M dil modeli sıkıştırılarak 32 MiB PSRAM belleğe sahip ESP32-P4 mikrodenetleyicisinde internet bağlantısı olmadan çalıştırılmıştır. Modelin FP16 ağırlıkları 256.634 MiB tuttuğu için karta doğrudan sığmamaktadır. Bu sorunu çözmek için altı aşamalı bir sıkıştırma hattı kurulmuştur: görev odaklı ince ayar (SFT), BPE birleştirme ağacını koruyan sözlük küçültme (49152 → 8192 token), Block Influence ölçütüyle katman budama (30 → 24 katman), 360M parametreli öğretmenden sözlüğe göre yeniden normalize edilmiş bilgi damıtma, satır başı absmean ölçekli ternary (1.58-bit) kuantizasyon farkındalıklı eğitim (QAT) ve 2 bit/trit paketli dışa aktarma. Sonuçta model 25.364 MiB'a indirilmiştir.

Çalışmada iki hat izlenmiştir. Hat A'da model, doğal dildeki akıllı ev komutlarını şemaya uygun JSON'a çevirir. Final model, eğitim ve model seçiminde kullanılmayan test_v3 kümesinde (n = 223) 0.8565 tam eşleşme oranına ulaşmıştır; kartta çalışan int8 gömmeli dosya, kartla birebir aynı çıktıyı veren PC C motorunda gramerli kipte 0.8520 almıştır. Şemadan üretilen bayt düzeyinde bir sonlu otomatla kısıtlı çözümleme yapıldığında final modelde değerlendirilen kümelerin tamamında şemaya uygunluk oranı 1.0000 ölçülmüştür. Hat B'de görev ince ayarı yapılmamış temel model aynı yöntemle sıkıştırılmıştır. Bu modelin WikiText-2 test kümesindeki bits-per-byte değeri, 1 milyar tokenlık kademeli QAT ile 1.2536 olarak ölçülmüştür (bağlam 1024). Orijinal modelin aynı protokoldeki değeri 0.9151'dir.

ESP32-P4 üzerinde llama2.c tabanlı bir C çıkarım motoru yazılmıştır. Motor; PIE SIMD komutları, iki çekirdekli paralel çalışma ve sabit önek KV önbelleği kullanır ve gramerli kipte 2.878 token/s hıza ulaşmıştır. Kayan nokta fonksiyonlarındaki platform farkları deterministik bir matematik kütüphanesiyle giderilmiş, böylece kart çıktıları PC referansıyla token düzeyinde birebir eşleşmiştir (Hat A 40/40, Hat B 12/12). Model, Wi-Fi ve HTTP üzerinden Three.js tabanlı bir 3B akıllı ev demosuna bağlanmıştır. Bu demoda seçilmiş 14 komutun üçer tekrarında (42 deneme) 42 doğru JSON üretilmiş ve uçtan uca medyan süre 10131.25 ms olarak ölçülmüştür. Gecikmenin büyük kısmı modelin çıktı üretmesinden gelmektedir.

**Anahtar kelimeler:** Küçük dil modeli, model sıkıştırma, ternary kuantizasyon, bilgi damıtma, katman budama, kısıtlı çözümleme, ESP32-P4, gömülü yapay zekâ.


---


# ABSTRACT

**OFFLINE EXECUTION OF THE SmolLM2-135M LANGUAGE MODEL ON THE ESP32-P4 MICROCONTROLLER THROUGH COMPRESSION**

{{NAME SURNAME}}

Afyon Kocatepe University, {{DEPARTMENT}}, Graduation Thesis

Supervisor: {{TITLE NAME SURNAME}}

In this thesis, the 134.5-million-parameter SmolLM2-135M language model was compressed and run fully offline on an ESP32-P4 microcontroller with 32 MiB of PSRAM. In FP16 the weights alone take 256.634 MiB, so the model does not fit on the board as is. To make it fit, a six-stage compression pipeline was built: task-oriented supervised fine-tuning (SFT), vocabulary trimming that preserves the BPE merge tree (49,152 → 8,192 tokens), layer pruning by Block Influence (30 → 24 layers), knowledge distillation from a 360M teacher with probabilities renormalized over the reduced vocabulary, ternary (1.58-bit) quantization-aware training (QAT) with per-row absmean scaling, and export with 2 bits per trit. The final model is 25.364 MiB.

The work follows two lines. In Line A, the model translates natural-language smart-home commands into schema-valid JSON. On the held-out test_v3 set (n = 223), which was used neither for training nor for model selection, the final model reaches an exact-match score of 0.8565; the int8-embedding file that runs on the board scores 0.8520 with grammar on the PC C engine, whose output matches the board token for token. With constrained decoding through a byte-level automaton generated from the schema, schema validity measured 1.0000 on every set evaluated for the final model. In Line B, the base model without task fine-tuning is compressed in the same way. With 1 billion tokens of ramped QAT it reaches 1.2536 bits per byte on WikiText-2 test (context 1024). The original model scores 0.9151 under the same protocol.

A C inference engine based on llama2.c was written for the ESP32-P4. Using PIE SIMD instructions, both CPU cores and a fixed-prefix KV cache, it reaches 2.878 tokens/s with grammar enabled. Platform differences in floating-point library functions were removed with a deterministic math library, so the board's output matches the PC reference token for token (Line A 40/40, Line B 12/12). The model is connected over Wi-Fi and HTTP to a Three.js 3D smart-home demo. In the demo, three repetitions of 14 selected commands (42 trials) all produced the correct JSON, with a median end-to-end time of 10,131.25 ms. Most of the latency comes from generation by the model itself.

**Keywords:** Small language model, model compression, ternary quantization, knowledge distillation, layer pruning, constrained decoding, ESP32-P4, embedded AI.


---


# İÇİNDEKİLER

- SİMGELER VE KISALTMALAR DİZİNİ
- 1. GİRİŞ
  - 1.1 Problemin Tanımı ve Motivasyon
  - 1.2 Amaç ve Kapsam
  - 1.3 Katkılar
  - 1.4 Tezin Düzeni
- 2. KURAMSAL TEMEL VE İLGİLİ ÇALIŞMALAR
  - 2.1 SmolLM2 Model Ailesi
  - 2.2 Kuantizasyon, BitNet b1.58 ve Straight-Through Estimator
  - 2.3 Tablo Tabanlı Düşük Bitli Çıkarım (T-MAC)
  - 2.4 Bilgi Damıtma
  - 2.5 Block Influence ile Katman Budama
  - 2.6 Sözlük Küçültme
  - 2.7 Kısıtlı Çözümleme
  - 2.8 Dil Modelleme Değerlendirmesi: WikiText ve Bits-per-Byte
  - 2.9 llama2.c
  - 2.10 ESP32-P4 Üzerindeki Benzer Çalışma: PFor
- 3. MATERYAL VE YÖNTEM
  - 3.1 Genel Yaklaşım
  - 3.2 Veri Kümeleri, Şema ve Sızıntı Denetimi
    - 3.2.1 Görev şeması
    - 3.2.2 Eğitim verisi sürümleri
    - 3.2.3 Test kümeleri ve seçim disiplini
  - 3.3 Denetimli İnce Ayar (SFT)
  - 3.4 Sözlük Küçültme (49152 → 16384 / 8192)
  - 3.5 Block Influence ile Katman Budama
  - 3.6 Sözlüğe Uyumlu Bilgi Damıtma
  - 3.7 Ternary Kuantizasyon Farkındalıklı Eğitim
  - 3.8 Dışa Aktarma Biçimi
  - 3.9 C Çıkarım Motoru ve ESP32-P4 Çekirdekleri
  - 3.10 Flash ve PSRAM Yerleşimi
  - 3.11 Deterministik Matematik ve Kart–PC Eşleşme Testi
  - 3.12 JSON Grameri ile Kısıtlı Çözümleme
  - 3.13 Wi-Fi, HTTP Sunucusu ve 3B Akıllı Ev Demosu
- 4. DENEY DÜZENİ
  - 4.1 Donanım ve Yazılım Ortamı
  - 4.2 Hat A Değerlendirme Protokolü
  - 4.3 Hat B Değerlendirme Protokolü (bpb)
  - 4.4 C ve ESP32-P4 Doğrulama Protokolü
  - 4.5 Uçtan Uca Süre Ölçümü
- 5. BULGULAR
  - 5.1 Ana Karşılaştırma Tabloları
    - 5.1.1 Hat A: Komut → JSON
    - 5.1.2 Hat B: Genel Metin
  - 5.2 Hat A: Aşamalı Sıkıştırma Sonuçları
  - 5.3 Eğitim Sonrası Kuantizasyon (PTQ) ile Ternary QAT'ın Karşılaştırılması
  - 5.4 Hat A: Ternary QAT ve Kısıtlı Çözümleme
  - 5.5 Hat B: Genel Dil Modelleme Sonuçları
  - 5.6 Bellek Bütçesi
  - 5.7 Doğrulama Sonuçları
  - 5.8 Çıkarım Hızı
  - 5.9 Uçtan Uca Demo ve Gecikme
- 6. TARTIŞMA
  - 6.1 Ternary PTQ Neden Başarısız Oldu ve QAT Neden Gerekliydi?
  - 6.2 Sözlük ve Katman Ödünleşimleri
  - 6.3 Hat B: Uzun Kademeli QAT, Yalnız CE Ablasyonu ve Kalite Sınırları
  - 6.4 Uçtan Uca Süre: Model mi, Ağ mı?
  - 6.5 Kart–PC Eşleşmesi ve Deterministik Matematik
  - 6.6 MQTT Yerine HTTP Seçimi
  - 6.7 Benzer Çalışmayla Karşılaştırma: PFor
- 7. SONUÇ VE ÖNERİLER
  - 7.1 Sonuçlar
  - 7.2 Sınırlılıklar
  - 7.3 Gelecek Çalışmalar
- KAYNAKLAR
- EKLER
  - Ek A. Sayıların Veri Kaynakları
  - Ek B. Ana Karşılaştırma Tablolarının Tam Hâli
    - B.1 Hat A tam tablosu
    - B.2 Hat B tam tablosu
    - B.3 Hat B vocab × katman alt tablosu
    - B.4 PC hızı (PC_tok_s) notu
    - B.5 Kart hızı (kart_tok_s) notu
  - Ek C. Final Modellerin Hiperparametreleri
  - Ek D. Ölçüm Notları
- ÖZGEÇMİŞ


---


# ŞEKİLLER DİZİNİ

- **Şekil 3.1.** Sıkıştırma ve dağıtım hattı.
- **Şekil 5.1.** Hat A'da test_v3 (n = 223) tam eşleşme oranının sıkıştırma aşamalarına göre değişimi.
- **Şekil 5.2.** Hat B'de altı vocab × katman mimarisi için FP damıtma ve ternary QAT bpb değerleri (ctx 1024 / stride 512).
- **Şekil 5.3.** ESP32-P4 kartında Hat A çıkarım hızının optimizasyon adımlarına göre değişimi (her çubuk 40 koşunun medyanı, tüm adımlarda kart = PC 40/40; ilk iki adım eski v2 modeliyle yapılmıştır, kontrollü ablasyon değildir).
- **Şekil 5.4.** Uçtan uca sürenin bileşenleri (medyan, n = 42).


---


# TABLOLAR DİZİNİ

- **Tablo 3.1.** Hat A eğitim verisi sürümleri.
- **Tablo 4.1.** Donanım ve yazılım ortamı.
- **Tablo 5.1.** Hat A ana karşılaştırması (özet görünüm).
- **Tablo 5.2.** Hat B ana karşılaştırması (özet görünüm).
- **Tablo 5.3.** Hat A'da PTQ bit genişliği ile ternary QAT'ın karşılaştırılması (`A2_v8k_L24`).
- **Tablo 5.4.** Hat B'de PTQ bit genişliği ile ternary QAT'ın karşılaştırılması (WikiText-2 test, ctx 1024 / stride 512).
- **Tablo 5.5.** v4 ternary QAT adaylarının dev_v3 (n = 200) ve test_v3 (n = 223) sonuçları (normal çözümleme).
- **Tablo 5.6.** Tüm Hat B adaylarının WikiText-2 test bpb değerleri (ctx 1024 / stride 512).
- **Tablo 5.7.** Hat B adaylarının vocab × katman hız–kalite karşılaştırması.
- **Tablo 5.8.** Ternary v3 adaylarının boyutu ve 32 MiB PSRAM'e sığma durumu (seq_len = 128).
- **Tablo 5.9.** Final `.bin` dosyasının PC C motorundaki görev kalitesi (int8 gömme, 64 token sınırı).
- **Tablo 5.10.** PC host derlemesi ile PC referansının eşleşme testleri (2026-12-03).
- **Tablo 5.11.** Kart üzerinde 1 ve 2 çekirdek ile TMAC ve PIE karşılaştırması.
- **Tablo 5.12.** ESP32-P4 uçtan uca gecikme özeti (14 komut × 3 tekrar, n = 42).
- **Tablo 6.1.** Hat A ve Hat B'nin ana aşamalardaki özet değerleri.
- **Tablo 6.2.** PFor ile bu tezin karşılaştırılması.
- **Tablo B.1.** Hat A: komut → JSON ana karşılaştırma (tam).
- **Tablo B.2.** Hat B: genel metin ana karşılaştırma (tam).
- **Tablo B.3.** Hat B adayları: vocab × katman hız–kalite alt tablosu (tam).
- **Tablo C.1.** Final modellerin eğitim hiperparametreleri.


---


# SİMGELER VE KISALTMALAR DİZİNİ

**Simgeler**

| Simge | Açıklama |
|---|---|
| α | Damıtma kaybında KL teriminin ağırlığı |
| T | Damıtma sıcaklığı |
| w_s | Satır başı absmean ağırlık ölçeği |
| x_s | Token başı int8 aktivasyon ölçeği |
| h_in, h_out | Bir dönüştürücü bloğunun giriş ve çıkış gizli durumu |
| {−1, 0, +1} | Ternary (üçlü) ağırlık kümesi |

**Kısaltmalar**

| Kısaltma | Açıklama |
|---|---|
| BI | Block Influence (blok etkisi) |
| BPE | Byte Pair Encoding (bayt çifti kodlaması) |
| bpb | bits-per-byte (bayt başına bit) |
| CE | Cross Entropy (çapraz entropi) |
| DFA | Deterministic Finite Automaton (deterministik sonlu otomat) |
| EM | Exact Match (tam eşleşme) |
| FP16 / FP32 | 16 / 32 bit kayan nokta |
| GQA | Grouped-Query Attention |
| KD | Knowledge Distillation (bilgi damıtma) |
| KL | Kullback–Leibler ıraksaması |
| KV | Key–Value (anahtar–değer) önbelleği |
| LLM | Large Language Model (büyük dil modeli) |
| LUT | Look-Up Table (arama tablosu) |
| PIE | Processor Instruction Extensions (ESP32-P4 SIMD eklentisi) |
| PSRAM | Pseudo-Static RAM (kart üzerindeki harici bellek) |
| PTQ | Post-Training Quantization (eğitim sonrası kuantizasyon) |
| QAT | Quantization-Aware Training (kuantizasyon farkındalıklı eğitim) |
| RoPE | Rotary Position Embedding |
| SFT | Supervised Fine-Tuning (denetimli ince ayar) |
| SIMD | Single Instruction, Multiple Data |
| SSE | Server-Sent Events |
| STE | Straight-Through Estimator |
| ULP | Unit in the Last Place (son basamak birimi) |

*Not:* Bu tezde ondalık ayırıcı olarak nokta kullanılmıştır. Böylece sayılar kaynak CSV dosyalarıyla birebir karşılaştırılabilir. MiB = 2²⁰ bayt.


# 1. GİRİŞ

## 1.1 Problemin Tanımı ve Motivasyon

Büyük dil modelleri (LLM) doğal dili anlayabildikleri ve yapılandırılmış çıktı üretebildikleri için akıllı ev otomasyonu, sesli asistanlar ve metin tabanlı arayüzler gibi gömülü sistem uygulamalarında kullanılmaya elverişlidir. Ancak bu modellerin çoğu bugün bulut sunucularında çalışmaktadır. Bu da sürekli internet bağlantısı, ağ gecikmesi, gizlilik riski ve sunucu maliyeti gibi sorunlar doğurur. Örneğin bir ışığı açmak için kullanıcının cümlesinin evden çıkıp bir veri merkezine gitmesi hem gereksizdir hem de bağlantı kesildiğinde sistemi çalışmaz hâle getirir.

Bu tezin motivasyonu, modern bir küçük dil modelini doğrudan bir mikrodenetleyicide, tamamen çevrimdışı çalıştırmaktır. Hedef donanım Waveshare ESP32-P4-WIFI6 kartıdır. Kartta çift çekirdekli bir RISC-V işlemci, PIE (Processor Instruction Extensions) adlı SIMD komut seti, 32 MiB harici PSRAM ve 32 MiB flash bellek bulunur. Başlangıç modeli olarak seçilen SmolLM2-135M; 49152 tokenlık sözlüğe, 30 dönüştürücü (transformer) katmanına ve 134515008 parametreye sahiptir. Model FP16 biçimde bile 256.634 MiB ağırlık belleği gerektirir. Bu değer, KV önbelleği ve çalışma tamponları hesaba katılmadan bile 32 MiB'lık PSRAM'in yaklaşık sekiz katıdır. Dolayısıyla model olduğu gibi karta sığmaz.

## 1.2 Amaç ve Kapsam

Tezin amacı, SmolLM2-135M modelini ESP32-P4'e sığacak biçimde sıkıştırmak, kart üzerinde doğru ve ölçülebilir biçimde çalıştırmak ve gerçek bir uygulamaya bağlamaktır. Bu amaçla aşağıdaki sorulara yanıt aranmıştır:

1. Hangi sıkıştırma adımları birlikte uygulanınca model 32 MiB PSRAM'e (KV önbelleği ve ağ tamponlarıyla birlikte) sığar?
2. Her adım kaliteyi ne kadar düşürür ve kayıp nasıl geri kazanılır?
3. Eğitimsiz kuantizasyon (PTQ) 1.58-bit düzeyinde yeterli midir, yoksa kuantizasyon farkındalıklı eğitim (QAT) gerekli midir?
4. Kart üzerindeki çıkarım PC referansıyla birebir aynı çıktıyı verir mi?
5. Uçtan uca bir akıllı ev senaryosunda gecikmenin hangi kısmı modelden, hangi kısmı ağdan gelir?

Çalışma iki paralel hat üzerinden yürütülmüştür:

- **Hat A (komut → JSON):** Doğal dildeki akıllı ev komutlarını (alarm, zamanlayıcı, ışık, termostat vb.) kanonik bir JSON şemasına çeviren, görev için ince ayarlanmış model.
- **Hat B (temel metin tamamlama):** Görev ince ayarı yapılmamış temel modelin aynı sıkıştırma yöntemiyle küçültülmesi. Bu hat, sıkıştırmanın genel dil modelleme kalitesine etkisini dar görevden bağımsız olarak ölçmek için kullanılmıştır.

Kapsam dışında kalanlar şunlardır: modelin sıfırdan eğitilmesi, ses tanıma ve ses sentezi, İngilizce dışındaki diller ve çok turlu uzun sohbet.

## 1.3 Katkılar

Tezin başlıca katkıları şunlardır:

1. **Uçtan uca sıkıştırma hattı:** SFT, BPE birleştirme ağacını koruyan sözlük küçültme, Block Influence ile katman budama, küçültülmüş sözlüğe göre yeniden normalize edilen bilgi damıtma ve ternary QAT adımları tek bir hatta birleştirilmiştir. Model 256.634 MiB'tan 25.364 MiB'a indirilmiştir.
2. **PTQ ile QAT'ın aynı model üzerinde karşılaştırılması:** int8, int4 ve ternary eğitimsiz kuantizasyon aynı checkpoint üzerinde ölçülmüştür. Ternary PTQ'nun her iki hatta tamamen çöktüğü, QAT'ın ise kaliteyi büyük ölçüde geri kazandırdığı gösterilmiştir.
3. **ESP32-P4 çıkarım motoru:** llama2.c tabanlı bir C motoru yazılmıştır. Motorda LUT4, TMAC ve PIE SIMD olmak üzere üç eşdeğer ternary çekirdek, iki çekirdekli paralel çalışma ve sabit önek KV önbelleği bulunur. Hız 1.561 tok/s'den gramerli kipte 2.878 tok/s'ye çıkarılmıştır (adımlar arasında model de değişmiştir, Bölüm 5.8).
4. **Kart ile PC'nin token düzeyinde birebir eşleşmesi:** Platformlar arası `libm` farkları deterministik bir matematik başlığıyla giderilmiş ve kart çıktısı PC referansıyla birebir eşlenmiştir.
5. **Şemaya uygun çıktı:** Şemadan otomatik üretilen bayt düzeyinde bir DFA ile kısıtlı çözümleme yapılmış, final modelde değerlendirilen kümelerin tamamında şemaya uygunluk 1.0000 ölçülmüştür.
6. **Uçtan uca demo ve gecikme ölçümü:** Model Wi-Fi ve HTTP üzerinden 3B akıllı ev arayüzüne bağlanmış, gecikme tek saat yaklaşımıyla bileşenlerine ayrılarak ölçülmüştür.

## 1.4 Tezin Düzeni

Bölüm 2'de kullanılan yöntemlerin kuramsal temeli ve ilgili çalışmalar özetlenmiştir. Bölüm 3'te veri kümeleri, sıkıştırma adımları, dışa aktarma biçimi ve ESP32-P4 çıkarım motoru anlatılmıştır. Bölüm 4'te donanım ortamı ve ölçüm protokolleri verilmiştir. Bölüm 5'te bulgular, Bölüm 6'da bu bulguların tartışması yer almaktadır. Bölüm 7'de sonuçlar, sınırlılıklar ve gelecek çalışmalar sunulmuştur. Tablolardaki ve metindeki sayıların kaynak CSV dosyaları Ek A'da, ana karşılaştırma tablolarının tam hâli Ek B'de, final modellerin hiperparametreleri Ek C'de verilmiştir.

# 2. KURAMSAL TEMEL VE İLGİLİ ÇALIŞMALAR

Bu bölümde, sıkıştırma hattının her adımının dayandığı yöntemler ve aynı donanım ailesindeki benzer bir çalışma özetlenmiştir.

## 2.1 SmolLM2 Model Ailesi

SmolLM2, veri merkezli bir eğitim yaklaşımıyla kenar ve cihaz üstü uygulamalar için geliştirilmiş, tamamen açık ağırlıklı bir dil modeli ailesidir. Aile; 135M (2T token), 360M (4T token) ve 1.7B (11T token) olmak üzere üç ölçekten oluşur [15]. Llama benzeri bir mimariye sahiptir: RMSNorm, döner konum gömmesi (RoPE), gruplanmış sorgu dikkati (GQA) ve SwiGLU ileri besleme katmanları kullanır. Giriş gömmesi ile çıkış katmanı (`lm_head`) aynı ağırlığı paylaşır. Bu çalışmada öğrenci olarak SmolLM2-135M, öğretmen olarak SmolLM2-360M kullanılmıştır. İki model aynı tokenizer'ı kullandığı için damıtma sırasında token hizalaması kolaydır.

## 2.2 Kuantizasyon, BitNet b1.58 ve Straight-Through Estimator

Kuantizasyon, ağırlıkların ve aktivasyonların daha az bitle gösterilmesidir. Eğitim sonrası kuantizasyon (PTQ) hazır modele ek eğitim yapmadan uygulanır. Kuantizasyon farkındalıklı eğitim (QAT) ise kuantizasyonu eğitimin ileri geçişine katar ve modelin bu gürültüye uyum sağlamasına izin verir.

BitNet [1], 1-bit ağırlıklı `BitLinear` katmanlarını 8-bit aktivasyon kuantizasyonu ile birleştirip sıfırdan eğitilen bir dönüştürücü mimarisidir. BitNet b1.58 [2] ağırlık kümesini {−1, 0, +1} olarak genişletir. Her parametre bilgi kuramsal olarak log₂3 ≈ 1.58 bit taşır. Ağırlık ölçeği matris düzeyinde `absmean` (mutlak değerlerin ortalaması) ile hesaplanır. Aktivasyonlar token başına ölçeklenen 8-bit tamsayılarla gösterilir. Bu tasarımda matris–vektör çarpımındaki kayan noktalı çarpmalar tamsayı toplama ve çıkarmaya dönüşür. Bellek bant genişliği kısıtlı donanımlarda bu önemli bir avantaj sağlar [2].

Yuvarlama işlemi türevlenemez. Bu nedenle QAT'ta gradyan, Straight-Through Estimator (STE) [3] ile geçirilir: ileri geçişte kuantize değer kullanılır, geri geçişte yuvarlama birim fonksiyon gibi davranır. Bu tezde BitNet b1.58 yaklaşımı sıfırdan eğitim yerine önceden eğitilmiş bir modele uygulanmıştır. Matris düzeyi yerine satır başı `absmean` ölçek kullanılmıştır.

## 2.3 Tablo Tabanlı Düşük Bitli Çıkarım (T-MAC)

T-MAC [4], düşük bitli ağırlıklarla daha yüksek hassasiyetli aktivasyonların çarpımını (mpGEMM) arama tablosu (LUT) üzerinden hesaplar. Bu yöntemde ağırlıkları geri nicemleme (dequantization) ve çarpma maliyeti ortadan kalkar. Aktivasyon gruplarının olası tüm ağırlık kombinasyonlarıyla toplamları önceden hesaplanır. Çarpma işlemi, paketlenmiş ağırlık baytının tabloya indis olarak kullanılmasına indirgenir. Bu tezdeki TMAC çekirdeği, aynı fikri 4 tritlik paketler üzerinde uygular.

## 2.4 Bilgi Damıtma

Bilgi damıtma (knowledge distillation, KD) [6], büyük bir öğretmen modelin çıkış dağılımını küçük bir öğrenciye aktaran bir sıkıştırma çerçevesidir. Öğretmenin logit'leri T sıcaklığıyla yumuşatılır. Böylece öğrenci yalnızca doğru sınıfı değil, öğretmenin yanlış sınıflar arasındaki göreli tercihlerini de öğrenir. Kayıp, T² ile ölçeklenmiş yumuşak hedef terimi ile gerçek etiketin çapraz entropisinin ağırlıklı toplamıdır. Öğretmen dağılımı sabit tutulduğunda yumuşak hedef çapraz entropisi, KL ıraksamasıyla aynı gradyanı verir.

## 2.5 Block Influence ile Katman Budama

ShortGPT [7], büyük dil modellerindeki katmanların beklenenden daha fazla tekrar içerdiğini gösterir. Bir katmanın önemini Block Influence (BI) ölçütüyle hesaplar. BI, bloğun giriş ve çıkış gizli durumları arasındaki kosinüs benzerliğinin 1'den farkıdır. Giriş ile çıkış neredeyse aynıysa katman artık akışı (residual stream) pek değiştirmiyor demektir ve budanabilir. Yöntem eğitim gerektirmez ve kuantizasyonla birlikte kullanılabilir.

## 2.6 Sözlük Küçültme

Küçük dil modellerinde gömme ve çıkış matrisleri toplam parametrenin büyük bir bölümünü oluşturur. Bu nedenle hedef alanda kullanılmayan tokenları çıkarıp bu matrisleri küçültmek etkili bir sıkıştırma yoludur [8, 9, 10]. Ancak BPE sözlüklerinde yalnızca frekans eşiğine dayanan kaba budamanın başarımı düşürebildiği gösterilmiştir [11]. Bayt düzeyinde BPE'de bir token, iki "ebeveyn" tokenın birleştirilmesiyle oluşur. Ebeveyni silinen bir tokena tokenizer hiçbir zaman ulaşamaz. Bu tezde bu sorun, ebeveyn kapanışı (closure) kuralıyla çözülmüştür (Bölüm 3.4).

## 2.7 Kısıtlı Çözümleme

Kısıtlı çözümleme (constrained decoding), her üretim adımında biçimsel bir gramere veya sonlu durum makinesine göre geçersiz tokenların logit'lerini −∞ yapar. Böylece üretilen her önek gramere uygun kalır. Çıktının tamamlanmış ve şemaya uygun olması ise üretimin uzunluk sınırına ulaşmadan bitmesine bağlıdır. Outlines [12], sözlük indeksleme ile düşük ek yükte sonlu otomat yönlendirmesi sunar. GCD [13], ince ayar gerektirmeden girdiye bağımlı gramerlerle yapılandırılmış çıktı üretir. `llama.cpp` ise yerel C/C++ çıkarımında GBNF gramerleriyle örneklemeyi kısıtlar [14]. Bu tezde aynı fikir, şemadan otomatik üretilen bayt düzeyinde bir DFA ile mikrodenetleyiciye taşınmıştır.

## 2.8 Dil Modelleme Değerlendirmesi: WikiText ve Bits-per-Byte

WikiText-2 ve WikiText-103 derlemleri, Pointer Sentinel Mixture Models çalışmasıyla tanıtılmıştır [16]. Perplexity değeri token başına hesaplandığı için sözlüğü farklı iki modeli karşılaştırmaya uygun değildir. Sözlük küçüldükçe aynı metin daha fazla tokena bölünür ve token başına kayıp yapay olarak değişir. Bits-per-byte (bpb) ölçütü toplam kaybı ham UTF-8 bayt sayısına böler. Bu sayede tokenizasyondan bağımsız hâle gelir [17]:

```denklem
bpb = NLL_nats / (ln 2 · n_bytes)        (2.1)
```

Burada NLL_nats metnin toplam negatif log-olabilirliği (nat cinsinden), n_bytes ise metnin bayt sayısıdır.

## 2.9 llama2.c

llama2.c [5], Llama 2 mimarili modelleri harici bağımlılık olmadan tek dosyalık saf C koduyla çalıştıran minimalist bir çıkarım motoru ve ikili model biçimidir. `run.c` FP32, `runq.c` ise Q8_0 kuantize çıkarım yapar. Bu tezde hem PC referans motoru hem de ESP32-P4 çıkarım portu llama2.c üzerine kurulmuştur.

## 2.10 ESP32-P4 Üzerindeki Benzer Çalışma: PFor

Aynı mikrodenetleyici ailesinde açık kaynaklı PFor projesi [18], ESP32-P4 için sıfırdan eğitilmiş bir model sunar. Model 180.9M parametreli ve 12 katmanlıdır. Mimarisi PLE-MoE'dir, W1.58A8 kuantizasyon ve 32768'lik sözlük kullanır. Proje kendi kartında (WT9932P4-Tiny, çip v1.3, 360 MHz) yaklaşık 9 tok/s hız bildirir. Ancak ölçüm protokolünü ve nicel bir kalite sonucunu paylaşmaz. Yazar, model çıktılarının çoğu zaman anlamsız olduğunu da belirtir [18].

Bu tez ise hazır bir modeli sıkıştırır ve dar bir komut → JSON görevine odaklanır. Ölçülmüş doğruluk, bpb ve kart–PC token eşleşmesi raporlar. Görev, mimari, donanım revizyonu ve ölçüm protokolü farklı olduğu için iki çalışma doğrudan sıralanamaz. Ayrıntılı karşılaştırma Bölüm 6.7'de verilmiştir.

# 3. MATERYAL VE YÖNTEM

## 3.1 Genel Yaklaşım

Sıkıştırma hattının genel akışı Şekil 3.1'de verilmiştir. Hat, orijinal modelden başlar ve kart üzerinde çalışan, gramerle kısıtlanmış çıkarım motoruyla biter. Her adımın çıktısı bir sonraki adımın girdisidir. Her adımdan sonra kalite yeniden ölçülmüştür.

![Şekil 3.1. Sıkıştırma ve dağıtım hattı. Turuncu kutular başlangıç ve hedefi, mavi kutular sıkıştırma adımlarını gösterir. Boyut etiketleri memory_budget.csv ve ternary_size.csv dosyalarından okunmuştur.](tez/figures/sekil_3_1_hat.png)

*Şekil 3.1. Sıkıştırma ve dağıtım hattı. Turuncu kutular başlangıç ve hedefi, mavi kutular sıkıştırma adımlarını gösterir. Boyut etiketleri memory_budget.csv ve ternary_size.csv dosyalarından okunmuştur.*

İki hattın başlangıç ve öğretmen modelleri şunlardır:

- **Hat A:** Öğrenci `HuggingFaceTB/SmolLM2-135M-Instruct` (134515008 parametre), öğretmen `HuggingFaceTB/SmolLM2-360M-Instruct` (361821120 parametre). Öğrenci ve öğretmen, komut verisiyle ayrı ayrı ince ayarlanmıştır.
- **Hat B:** Öğrenci `HuggingFaceTB/SmolLM2-135M` (134515008 parametre), öğretmen `HuggingFaceTB/SmolLM2-360M` (361821120 parametre; 32 katman, gizli boyut 960, ara boyut 2560, 15 dikkat başlığı, 5 KV başlığı, 49152 sözlük). SFT yapılmaz. Model genel İngilizce metin tamamlama üzerinde sıkıştırılır.

## 3.2 Veri Kümeleri, Şema ve Sızıntı Denetimi

### 3.2.1 Görev şeması

Hat A'da dokuz niyet tanımlanmıştır: `set_alarm`, `set_timer`, `cancel`, `light`, `thermostat`, `media`, `reminder`, `weather` ve `unknown`. Her niyetin slot sırası sabittir. Zorunlu slotlar için bir `missing` listesi ve her slot için değer aralıkları makine tarafından okunabilir biçimde (`train/schema.py`) tanımlanmıştır. Örneğin "set an alarm for 7 am" cümlesinin kanonik çıktısı `{"intent":"set_alarm","slots":{"time":"07:00"}}` biçimindedir.

### 3.2.2 Eğitim verisi sürümleri

Eğitim verisi üç sürümde geliştirilmiştir (Tablo 3.1).

**Tablo 3.1.** Hat A eğitim verisi sürümleri.

| Sürüm | Üretim yöntemi | Eğitim | Doğrulama | Not |
|---|---|---|---|---|
| v1 | Yerel `qwen3:14b` ile 8400 taslak; kural ve hakem filtresi | 5847 | 308 | 6155 örnek korunmuş |
| v2 | Süre ifadelerinin bileşenlere ayrılması, kural tabanlı temizlik, hedefli ek üretim | 7378 | 388 | Sözlük dar: 21 oda, 30 konum, 47 hatırlatma metni, 12 renk |
| v4 | Colab'da `qwen3:14b`; geniş slot sözlükleri ve 16 üslup ekseni, 14000 yeni örnek, 2623 gürültü artırımı; temizlenmiş v2 ile birleştirme | 21404 | 988 | 151 oda, 219 konum, 208 hatırlatma metni, 67 renk, 237 etiket, 280 medya sorgusu |

*Kaynak:* `results/data_stats.csv`, `results/data_stats_v2.csv`, `results/v4_colab/data_stats_v4.csv`.

v4 sürümünün üretilme nedeni şudur: v2 verisiyle eğitilen modeller, eğitimde görülmemiş slot değerlerinde (yeni oda adları, hatırlatma metinleri) belirgin biçimde başarısız oluyordu (Bölüm 5.4). v4'te slot sözlükleri genişletilmiş, üslup çeşitliliği artırılmıştır.

### 3.2.3 Test kümeleri ve seçim disiplini

Üç değerlendirme kümesi kullanılmıştır:

- **test_draft (n = 206):** Geliştirme sırasında hızlı kontrol için kullanılan küme.
- **dev_v3 (n = 200):** v4 hattında SFT, damıtma ve QAT aşamalarında erken durdurma ve en iyi checkpoint seçimi için kullanılan geliştirme kümesi.
- **test_v3 (n = 223):** Eğitimde, sözlük seçiminde ve budama kalibrasyonunda kullanılmayan kalıcı held-out küme. Kontrol noktası seçimi dev_v3 ile yapılmıştır (`hparams_final.csv`, satır 2; `lineA_v4_qat_queue_v4.csv`, satır 7). Ancak test_v3 yöntem geliştirme sırasında görülmüştür: v2 modelinin test_v3 hata analizi v4 veri tasarımına geri bildirim vermiştir (Bölüm 5.4).

Bu nedenle test_v3 bu tezde "yöntem geliştirmede görülmüş bir değerlendirme kümesi" olarak ele alınmalıdır; bağımsız genelleme iddiası için yeni ve dondurulmuş bir test kümesi gerekir. Ara adayların test_v3 sonuçları da tablolarda görünmektedir; uzatma kararının bu sonuçlara bakılarak verilip verilmediği kayıtlardan doğrulanamamıştır (Bölüm 7.2).

Sızıntı denetiminde test_v3 ile v2 eğitim/doğrulama kümeleri ve test_draft arasında tam eşleşme sayısı 0 bulunmuştur. 5-gram ve token benzerliği 0.8'i aşan çift de bulunmamıştır. Final modelin eğitildiği v4 verisi oluşturulurken 629 referans metne karşı sızıntı filtresi uygulanmıştır. Bu filtreyle yeni üretimden 28 tam ve 9 yakın eşleşme, v2 eğitim verisinden de 6 yakın eşleşme çıkarılmıştır.

## 3.3 Denetimli İnce Ayar (SFT)

Hat A'da hem öğrenci hem öğretmen ChatML sohbet şablonuyla ince ayarlanmıştır:

```
<|im_start|>system\nConvert the command to JSON.<|im_end|>\n
<|im_start|>user\n{cümle}<|im_end|>\n<|im_start|>assistant\n
```

Kayıp maskelemede sistem öneki ve kullanıcı cümlesi `-100` ile maskelenmiştir. Çapraz entropi yalnızca JSON cevabı ve durdurma tokenı `<|im_end|>` üzerinde hesaplanır. Böylece model girdiyi tekrar etmeyi değil, yalnızca cevabı üretmeyi öğrenir. Eğitimde FP32 ana ağırlıklar üzerinde `bf16` autocast, AdamW, kosinüs öğrenme oranı çizelgesi ve sabır (patience) tabanlı erken durdurma kullanılmıştır.

## 3.4 Sözlük Küçültme (49152 → 16384 / 8192)

SmolLM2'de gömme matrisi `lm_head` ile ağırlık paylaşır ve toplam parametrenin önemli bir kısmını oluşturur. 49152 sözlüklü, 30 katmanlı modelin FP16 boyutu 256.634 MiB'tır. Bunun 56623104 baytı yalnızca gömme matrisine aittir. Sözlük dört adımda küçültülmüştür:

1. **Zorunlu tokenlar:** 17 özel token (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>` vb.), 235 temel bayt tokenı, sohbet şablonu tokenları ve şema ile eğitim JSON'larında geçen tüm tokenlar önce korunur. v2 SFT koşularında bunlar 102 şema ve 343 görev JSON tokenıdır. Kapanışla birlikte toplam 1129 zorunlu token korunmuştur.
2. **Frekans seçimi:** Kalan bütçe, Hat A'da görev ve genel metin karışımının frekanslarıyla doldurulur (görev ağırlığı 0.5). Hat B'de yalnızca genel metin frekansları kullanılır: WikiText-2 train, Cosmopedia-v2 ve FineWeb-Edu (görev ağırlığı 0.0).
3. **Ebeveyn kapanışı:** BPE birleştirme ağacında korunan her tokenın iki ebeveyni de özyinelemeli olarak korunur. Böylece sözlükte tokenizer'ın hiç ulaşamayacağı "ölü" satır kalmaz. Çıkarılan tokenları içeren metinler daha kısa alt parçalara bölünür.
4. **Yeniden indeksleme:** Korunan tokenlar orijinal ID sırasıyla 0..N−1 aralığına eşlenir (`new2old` ve `old2new` haritaları). Yeni gömme matrisi eski satırların bir alt kümesidir. Bu nedenle küçültme anında, korunan tokenlar üzerindeki logit'ler orijinal modelle bit düzeyinde aynıdır (en büyük mutlak fark 0.0).

Görev JSON çıktılarının orijinal tokenizasyonla birebir aynı tokenlara bölünme oranı şöyledir: Hat A'da 16k için 206/206 ve 8k için 203/206, Hat B'de 16k için 204/206 ve 8k için 202/206. Genel İngilizce metinde (WikiText-2 test) bayt başına token sayısı 16k'da %10.572 (Hat A) / %10.37 (Hat B), 8k'da %22.557 (Hat A) / %22.233 (Hat B) artmıştır.

Küçültme sonunda 30 katmanlı modelin parametresi 16384 sözlükte 115640640'a, 8192 sözlükte 110922048'e iner. Dışa aktarım biçimi gömme matrisinde satır başına bir FP32 ölçek (4 bayt) sakladığı için gerçek int8 gömme boyutu 16384 sözlükte 9502720 bayt (9.0625 MiB), 8192 sözlükte 4751360 bayttır (4.531 MiB).

## 3.5 Block Influence ile Katman Budama

Katman sayısı 30'dan 24'e (k = 6), 20'ye (k = 10) veya 15'e (k = 15) indirilmiştir. Katmanların önemi ShortGPT'deki Block Influence ölçütüyle hesaplanmıştır:

```denklem
BI_i = 1 − E_token[ cos(h_in,i , h_out,i) ]        (3.1)
```

Bir bloğun giriş ve çıkış gizli durumları arasındaki kosinüs benzerliği 1'e yakınsa (BI küçükse), blok temsili neredeyse değiştirmiyor demektir. Böyle bir bloğu budamanın maliyeti düşüktür. Kalibrasyon Hat A'da sohbet şablonlu komut eğitim verisinin 13170 tokenı (v2 zincirindeki 8k sözlüklü model, `checkpoints/pruned/v8192_smol135v2_L24/prune_meta.json`), Hat B'de WikiText-2 eğitim kesitinin 32768 tokenı üzerinde yapılmıştır.

En düşük BI değerleri orta katmanlarda çıkmıştır. k = 6 budamada Hat A'nın v2 8k modelinde 12–17. katmanlar (`bi_scores.csv`, satır 92–121), Hat B'de 12–17. katmanlar seçilmiştir. 49k sözlüklü ilk denemede (`bi_scores.csv`, satır 2–31; 13116 token) ise 5, 12, 13, 14, 15 ve 17. katmanlar çıkmıştı. Final v4 zincirinin budama kaydı sonuç dosyalarında bulunmadığından v4'te silinen katmanlar doğrulanamamıştır. Karşılaştırma için son katmanları silme stratejisi de denenmiştir.

## 3.6 Sözlüğe Uyumlu Bilgi Damıtma

Sözlük küçültme ve budama sonrasında kaybedilen kalite, 360M öğretmenden damıtma ile geri kazanılmıştır. Kayıp fonksiyonu şöyledir:

```denklem
L = α · T² · KL( p_öğretmen^T ‖ p_öğrenci^T ) + (1 − α) · CE(öğrenci, etiket)        (3.2)
```

Varsayılan değerler α = 0.5 ve T = 2.0'dır. Karşılaştırma için Hat B'de α = 0.0 ile yalnızca CE kullanan bir ablasyon (`B_v16k_L24_CEonly`) da eğitilmiştir. Yöntemin üç ayrıntısı önemlidir:

- **Öğretmen dağılımının yeniden normalize edilmesi:** Öğretmenin 49152 boyutlu çıkış katmanından yalnızca öğrencide korunan N tokena karşılık gelen satırlar (`W_T[new2old]`) seçilir. softmax(z_T / T) bu N token üzerinde hesaplanır. Böylece silinen tokenların olasılık kütlesi atılır ve öğretmen dağılımı öğrencinin sözlüğü üzerinde geçerli bir olasılık dağılımına dönüşür.
- **Token hizalama:** Küçük sözlük aynı metni daha fazla parçaya bölebilir. Bu nedenle metin önce öğrenci tokenizer'ı ile bölünür (`ids_S`). Öğretmene `ids_T = new2old[ids_S]` verilir. Böylece iki model her adımda birebir aynı bağlamı ve aynı sonraki token hedefini görür.
- **Bellek verimliliği:** Eğitimin 12 GB GPU'ya sığması için öğretmen `bf16` ve gradyansız çalıştırılmıştır. Öğrenci logit'leri yalnızca kayıp hesaplanan konumlarda, parçalar (chunk) hâlinde ve `torch.utils.checkpoint` ile hesaplanmıştır.

## 3.7 Ternary Kuantizasyon Farkındalıklı Eğitim

Damıtılmış modellerin ağırlıkları QAT ile {−1, 0, +1} kümesine indirilmiştir. Gömme matrisi (ve ona bağlı `lm_head`) ternary yapılmaz, dışa aktarmada satır başı int8 olarak saklanır. Her bloktaki yedi doğrusal katmana (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) şu işlemler uygulanır:

- **Satır başı absmean ağırlık kuantizasyonu:** Her çıkış satırı i için

```denklem
w_s[i] = max( mean(|W_i|), 10⁻⁵ )
T_i    = clamp( round(W_i / w_s[i]), −1, 1 ) ∈ {−1, 0, +1}
W_q,i  = T_i · w_s[i]        (3.3)
```

- **Token başı int8 aktivasyon kuantizasyonu:** Her doğrusal katman girdisi için

```denklem
x_s = max( max_j |x_j| / 127 , 10⁻⁵ )
X_q = clamp( round(x / x_s), −128, 127 )        (3.4)
```

  Bu sayede çıkarımda ağırlık çarpımları ortadan kalkar: iç döngü LUT4 ve TMAC'ta tamsayı toplama/çıkarmaya, PIE'da int8 çarp-topla işlemlerine dönüşür.

- **STE ve gölge ağırlıklar:** Optimizer güncellemeleri FP32 gölge ağırlıklarda birikir. İleri geçişte `W_q.detach() + (W − W.detach())` ifadesi kullanılır. Bu ifadenin değeri W_q'ya eşittir, ancak gradyanı doğrudan W'ye akar.
- **Kademeli QAT:** İleri geçiş, W + λ(W_q − W) biçiminde adım adım sertleştirilebilir (`--qat_ramp_steps`). Hat A'da doğrudan sert geçiş (0 adım) kullanılmıştır. Hat B'de ilk QAT kuyruğu her mimari için yaklaşık 100M token ile eğitilmiştir. Buna ek olarak 8k × 24 mimarisinde 1B tokenlık, 2000 adım kademeli bir koşu (`QB_v8k_L24_1B_ramp`) yapılmıştır.
- **Ek seçenekler:** v4 dışa aktarma biçimi için grup ölçekli ternary (G = 128, isteğe bağlı FP16 ölçek) ve seçili blokları int8 bırakan karışık hassasiyet de desteklenmiştir.

## 3.8 Dışa Aktarma Biçimi

Eğitilen HuggingFace checkpoint'leri, C ve ESP32-P4 motorunun okuyabileceği ikili `.bin` dosyalarına dönüştürülmüştür:

- **v0 / v2:** Standart FP32 (v0) ve grup bazlı Q8_0 (v2, grup boyu 64). SmolLM2'nin `rope_theta = 100000` ve `rms_norm_eps` değerlerini taşımak için v2 başlığının dolgu alanına `"smx1"` adlı bir uzantı eklenmiştir.
- **v3 (ternary):** Gövdedeki doğrusal ağırlıklar 2 bit/trit (bayt başına 4 trit) olarak paketlenir. Her çıkış satırı için bir FP32 absmean ölçeği saklanır. Gömme matrisi satır başı int8 ve FP32 ölçekle, RMSNorm ağırlıkları FP32 olarak yazılır.
- **v4 (grup ölçeği / karışık hassasiyet):** Başlıkta katman başına biçim, grup boyu (G = 128) ve ölçek tipi (FP16/FP32) bulunur. v3 dosyaları v4 okuyucusuyla aynen okunur.
- **RoPE permütasyonu:** HuggingFace Llama modelleri döndürmede (j, j + d/2) eşlemesini kullanır (*rotate-half*). llama2.c ise ardışık (2j, 2j + 1) çiftlerini kullanır. Bu fark, W_q (`n_heads`) ve W_k (`n_kv_heads`, GQA uyumlu) satırları dışa aktarmada ters permüte edilerek giderilmiştir.

## 3.9 C Çıkarım Motoru ve ESP32-P4 Çekirdekleri

llama2.c tabanlı motorun iki kopyası vardır: PC referansı (`export/c_ref/runt.c`) ve ESP32-P4 donanım yazılımı (`firmware/llm_p4/main/llm.c`). İki kopya aynı matematiği kullanır ve token düzeyinde aynı çıktıyı verir (Bölüm 5.7).

**Üç eşdeğer ternary çekirdek.** Çekirdeklerin toplama sırası farklıdır (TMAC dört ayrı birikimci, PIE SIMD çarp-topla kullanır). Ancak birikim tamsayıdır ve taşma oluşmadığı sürece toplama sırası sonucu değiştirmez; bu yüzden üçü de aynı sonucu verir:

1. **LUT4:** Paketlenmiş bayttan 4 trit açıp 4 çarp-topla işlemi yapan skaler referans çekirdek.
2. **TMAC:** 4 tritlik paketleri, aktivasyon dörtlülerinin önceden hesaplanmış toplamlarına eşleyen tablo tabanlı çekirdek. Tablo 196608 bayt yer kaplar ve kart açılış logunda "TMAC tablosu dahili RAM'de" olarak bildirilir (`serial_20261203_165346.log`, satır 87).
3. **PIE (SIMD):** ESP32-P4'ün 128 bitlik vektör eklentisini (`esp.vld.128.ip`, `esp.vmulas.s8.xacc`) kullanan hızlandırılmış çekirdek. Açılışta kendini sınar, sınav başarısız olursa otomatik olarak LUT4'e döner.

**İki çekirdekli paralel çalışma.** Ternary matris–vektör çarpımları, sınıflandırıcı ve dikkat satırları, CPU0 ile CPU1'de sürekli çalışan bir işçi görevi arasında satır bazında bölünür. Her satırın sonucu tek bir çekirdekte hesaplandığı için çıktı, tek çekirdekli çalışmayla bit düzeyinde aynıdır.

**Sabit önek KV önbelleği.** Hat A'daki her istek aynı sistem ve kullanıcı başlangıç şablonuyla (14 token) başlar. Bu önek açılışta bir kez işlenir ve KV önbelleği saklanır. Sonraki her istekte yalnızca değişen kullanıcı komutu hesaplanır.

## 3.10 Flash ve PSRAM Yerleşimi

ESP-IDF'te `esp_partition_mmap` ile eşlenebilen adres penceresi 16 MiB ile sınırlıdır. `model` bölümü 2162688 bayt (0x210000) ofsetinden başladığı için bu bölümden eşlenebilen kısım 14614528 bayttır (≈ 13.94 MiB). Oysa 8k × 24 v3 modeli 26595840 bayttır (25.364 MiB) ve 16 MiB sınırını aşar. Bu nedenle model, açılışta `esp_partition_read` ile parça parça okunup tamamen PSRAM'e kopyalanır. seq_len = 128 için KV önbelleği 4718592 bayttır (4.500 MiB) ve PSRAM'de tutulur. Çalışma durumu için dahili bellekte 258944 bayt ayrılmıştır. TMAC tablosunun hangi bellekte tutulduğu ölçüm kayıtlarında belirtilmemiştir.

## 3.11 Deterministik Matematik ve Kart–PC Eşleşme Testi

ESP32-P4'teki her değişiklikten sonra kartın, aynı istem ve greedy çözümleme altında PC referans motoruyla (`runt.exe`) birebir aynı token dizisini ürettiği sınanmıştır.

İlk denemede Hat B'nin serbest metin testlerinde kart ile PC yalnızca 6/12 istemde eşleşmiştir. Olası neden, ESP-IDF'in `newlib` ve PC'nin `mingw/msvcrt` `libm` kütüphanelerindeki `expf`, `sinf`, `cosf` ve `powf` fonksiyonlarının son bitte (ULP) farklı sonuç verebilmesidir. Ayrışma anındaki logit izleri kaydedilmediği için bu mekanizma doğrudan gösterilmemiştir; kesin olan, deterministik matematiğe geçildikten sonra eşleşmenin sağlanmasıdır. Gramer maskesi olmayan serbest metinde en olası iki tokenın olasılıkları çok yakın olabilir. Bu durumda 1 ULP'lik fark argmax seçimini değiştirir ve sonraki tüm tokenlar farklılaşır.

Sorun, `firmware/llm_p4/main/llm_math.h` dosyasıyla çözülmüştür. Bu dosyada yalnızca temel IEEE kayan nokta işlemlerini ve bit kopyalamayı kullanan deterministik `llm_expf`, `llm_sinf`, `llm_cosf` ve `llm_inv_pow` fonksiyonları yazılmıştır (commit `b985e8e`). FMA birleştirme `-ffp-contract=off` ile kapatılmıştır. Hem `llm.c` hem `runt.c` bu ortak uygulamaya geçirilmiştir.

Ardından opus ve Gemini Neon modelleriyle iki bağımsız kod denetimi yapılmıştır. Bu denetimlerin bulgularına göre şu ek düzeltmeler uygulanmıştır (commit `95c9d55`):

- ESP32-P4'te `double` işlemleri ROM'daki `rvfplib` yerine IEEE uyumlu `libgcc`'ye yönlendirilmiştir.
- `STRICT_FP` kapalıyken derleme zamanında `#error` verilmesi zorunlu kılınmıştır.
- PC `Makefile`'ında `-ffp-contract=off` bayrağının ezilmesi engellenmiştir.
- `llm_math.h` içine NaN ve büyük girişler için tanımsız davranış korumaları eklenmiştir.
- Geçersiz `rope_theta` değerleri reddedilmiştir.

## 3.12 JSON Grameri ile Kısıtlı Çözümleme

Modelin şema dışı veya bozuk JSON üretmesini önlemek için `train/schema.py` içindeki kurallardan programatik olarak bir bayt düzeyinde DFA üretilmiştir. Bu kurallar; geçerli slot alt kümeleri, enum değerleri, sayı ve saat aralıkları ile serbest metin alanlarının karakter kısıtlarıdır (`MAX_STR = 48` bayt). Kurallar önce bir trie ve NFA'ya, ardından küçültülmüş bir DFA'ya dönüştürülür. Bayt sınıflarıyla sıkıştırılmış tablo (`grammar_v2.bin`) 1970 durumlu ve 175.4 KiB boyutundadır.

Her çözümleme adımında, mevcut DFA durumundan başlayıp ölü duruma düşmeyen tokenlar geçerli sayılır. Diğer tokenların logit'leri −∞ yapılır. Kabul durumuna ulaşıldığında yalnızca `<|im_end|>` tokenına izin verilir. Python değerlendirme hattı ile C/ESP donanım yazılımı aynı `grammar_v2.bin` dosyasını kullanır.

## 3.13 Wi-Fi, HTTP Sunucusu ve 3B Akıllı Ev Demosu

ESP32-P4 yongasında yerleşik radyo yoktur. Kart, üzerindeki ESP32-C6 yardımcı modülüne SDIO üzerinden bağlanır ve `esp_hosted` / `esp_wifi_remote` katmanı aracılığıyla yerel Wi-Fi ağına katılır.

Etkileşimli asistan kipinde akış şöyledir:

1. Cihaz üstündeki BPE tokenizer, kullanıcı komutunu sohbet şablonuna sarar.
2. Model, gramerle kısıtlanmış greedy çözümleme ile JSON üretir.
3. Kart, sonucu yerel ağdaki Python demo sunucusuna (`demo/server.py`) `POST /api/command` isteğiyle gönderir.
4. Sunucu yalnızca standart kütüphane kullanır. Komutu iki katlı, dokuz odalı sanal ev durumuna uygular. Bu adımda oda eşanlamlılarını, kat gruplarını, eksik slot sorularını ve alarm/zamanlayıcı sayımlarını işler.
5. Sunucu, güncel durumu Server-Sent Events (`GET /api/events`) ile tarayıcıdaki internetsiz Three.js (v0.160.0) 3B ev sahnesine canlı olarak iletir.

# 4. DENEY DÜZENİ

## 4.1 Donanım ve Yazılım Ortamı

Deneylerde kullanılan donanım ve yazılım Tablo 4.1'de özetlenmiştir.

**Tablo 4.1.** Donanım ve yazılım ortamı.

| Ortam | Bileşen | Değer |
|---|---|---|
| Yerel PC | GPU | NVIDIA GeForce RTX 4070, 11.99 GiB (12282 MiB) VRAM |
| | CPU | AMD Ryzen 5 7600 6-Core, 12 mantıksal çekirdek |
| | Yazılım | CUDA 12.6, PyTorch 2.14.1+cu126, Transformers 5.24.0, Python 3.11.9 |
| | C derleyicisi | w64devkit GCC |
| Google Colab | Hat A v4 hattı | A100 GPU (proje notlarından; ölçüm CSV'lerinde kayıtlı değil) |
| | Veri v4 üretimi | T4 GPU + Ollama `qwen3:14b` (proje notlarından; CSV'de kayıtlı değil) |
| | Hat B 1B kademeli QAT | Colab GPU (GPU adı kayıtlı değil) |
| Hedef kart | Kart | Waveshare ESP32-P4-WIFI6 |
| | Çip, saat | ESP32-P4 revizyon v3.2, 400 MHz |
| | Bellek | 32 MiB PSRAM (200 MHz), 32 MiB flash |
| | Yazılım | ESP-IDF v5.5.6 |

*Kaynak:* `results/env_info.csv`, `results/ternary_c_speed.csv`, `results/esp_mem_budget.csv`. Yerel PC GPU bilgisi `results/env_info.csv` satır 2–3'tendir. Colab GPU adları `README.md` ve `CLAUDE.md` proje notlarından alınmıştır; Colab GPU'larının VRAM ve sürücü bilgisi kayıtlı değildir.

## 4.2 Hat A Değerlendirme Protokolü

Tüm modeller `max_new_tokens = 64` ve greedy çözümleme ile değerlendirilmiştir. Kullanılan metrikler şunlardır:

- **json_valid:** Çıktının geçerli JSON olma oranı.
- **schema_valid:** Çıktının `train/schema.py` doğrulamasından geçme oranı.
- **exact_match (EM):** Çıktının altın kanonik dizeyle birebir aynı olma oranı. Ana kalite ölçütüdür.
- **intent_acc:** Niyetin doğru bulunma oranı.
- **slot_f1:** Slot ve `missing` çiftleri üzerinde hesaplanan mikro F1.

SFT, sözlük, budama ve damıtma satırları `bf16` ile, PTQ, QAT ve kısıtlı çözümleme satırları `fp32` ile ölçülmüştür. HuggingFace (HF) üzerindeki QAT değerlendirmesinde gömme katmanı FP32 kalır, çünkü QAT sırasında gömme kuantize edilmemektedir. Dışa aktarılan `.bin` dosyası ve kart ise int8 gömme kullanır. Bu nedenle iki ayrı doğrulama yapılmıştır: kart ile PC C motorunun token eşleşmesi ve HF ile C motoru arasındaki fark (Bölüm 4.4, Ek D).

## 4.3 Hat B Değerlendirme Protokolü (bpb)

Sözlük değiştiğinde aynı metnin token sayısı da değişir. WikiText-2 test metni 49152 sözlükte 303268, 16384 sözlükte 334717, 8192 sözlükte 370693 tokendır. Bu nedenle perplexity yerine bits-per-byte (bpb, Denklem 2.1) raporlanmıştır. Metnin uzunluğu n_bytes = 1292013 bayttır.

İki kayan pencere protokolü kullanılmıştır:

- **Ana protokol (ctx = 1024, stride = 512):** Tüm Hat B adaylarının ortak karşılaştırması, 1B kademeli QAT koşusu ve PTQ bit deneyi bu protokolle ölçülmüştür. 1B koşusunun eğitim bağlamı da 1024'tür (seq_len = 1024).
- **Başlangıç protokolü (ctx = 2048, stride = 1024):** Orijinal model, sözlük, budama, 100M token damıtma ve ilk QAT ölçümleri bu protokolle alınmıştır.

İki protokolde aynı metin kullanılmıştır. Ancak bağlam uzunluğu ve kayma adımı farklı olduğu için iki protokolün değerleri birbirinin yerine kullanılmamalıdır. Tablolarda iki protokol her zaman ayrı sütunlarda verilmiştir.

## 4.4 C ve ESP32-P4 Doğrulama Protokolü

- **Çekirdek birim testi:** Python referansı ile C ternary çekirdeği 130 durumda karşılaştırılmıştır.
- **PC ↔ kart referans testi:** Hat A için 20 istem × 2 kip (düz ve gramerli) = 40 durum, Hat B için 12 serbest metin istemi kullanılmıştır. Kart çıktıları seri porttan yakalanmış ve PC çıktılarıyla token token karşılaştırılmıştır.
- **PC host ↔ PC referans testi:** Donanım yazılımı `llm.c` PC'de derlenmiş ve `runt.exe` ile karşılaştırılmıştır. Bu testler ternary çekirdek, Hat B ve etkileşimli kip (tokenizer, uçtan uca, cevap ayrıştırma) için ayrı ayrı yapılmıştır.

## 4.5 Uçtan Uca Süre Ölçümü

Gerçek kartla Wi-Fi ve HTTP üzerinden 14 komut 3'er kez çalıştırılmıştır (toplam 42 koşu). Ölçümde tek saat yaklaşımı kullanılmıştır: seri gönderim ve satır varış zamanları PC'de `time.time()` ile, sunucu alış zamanı aynı PC'deki `server.py` geçmişinden alınmıştır. Prefill ve decode süreleri kartın `STATS` çıktısından türetilmiştir. Her koşuda üretilen JSON'un altın çıktıyla aynı olup olmadığı ve sunucuda uygulanıp uygulanmadığı da kaydedilmiştir.

# 5. BULGULAR

Bu bölümde önce iki hattın ana karşılaştırma tabloları verilmiş, ardından her aşamanın sonuçları ayrıntılandırılmıştır. Ana tablolar `eval/main_table.py` betiği tarafından doğrudan `results/*.csv` dosyalarından üretilmiştir. CSV'de karşılığı olmayan hücreler "ölçülmedi" olarak bırakılmış, karta sığmayan modellerin kart hücrelerine "sığmaz" yazılmıştır. Ana tabloların tüm sütunlarını içeren tam hâli ve her hücrenin kaynağı Ek B'de verilmiştir.

## 5.1 Ana Karşılaştırma Tabloları

### 5.1.1 Hat A: Komut → JSON

Tablo 5.1, Hat A'daki sıkıştırma aşamalarını sırasıyla göstermektedir. v4 zincirinde ayrı sözlük-yalnız ve budama-yalnız ölçümü yapılmamıştır; bu aşamalar yalnız v2 zincirinden gösterilmiştir. Aşama sırası: orijinal model → SFT → sözlük → budama → damıtma → PTQ → ternary QAT → gramer → kart. "Veri" sütununda v2 ilk veri zincirini, v4 Colab'da yeniden eğitilen zinciri gösterir. Final model v4 zincirindendir. "draft" sütunları test_draft (n = 206), "v3 EM" sütunu ise kalıcı held-out test_v3 (n = 223) sonuçlarıdır. İki kümenin büyüklüğü ve zorluğu farklıdır. v4 zincirinde ayrı bir sözlük-yalnız veya budama-yalnız ölçümü yoktur, bu aşamalar v2 zincirinden gösterilmiştir.

**Tablo 5.1.** Hat A ana karşılaştırması (özet görünüm).

| # | Aşama | Veri | Vocab × katman | Boyut (MiB) | draft EM | draft slot F1 | v3 EM | PC tok/s | Kart tok/s | Kart = PC |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Orijinal (SFT öncesi) | – | 49152 × 30 | 256.6 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 2 | SFT 135M | v2 | 49152 × 30 | 256.6 | 0.9223 | 0.9623 | 0.7489 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | SFT 135M | v4 | 49152 × 30 | 256.6 | 0.9612 | 0.9760 | 0.9058 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | SFT öğretmen 360M | v2 | 49152 × 32 | ölçülmedi | 0.9223 | 0.9576 | 0.8296 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | SFT öğretmen 360M | v4 | 49152 × 32 | ölçülmedi | 0.9417 | 0.9660 | 0.9327 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | Sözlük küçültme | v2 | 16384 × 30 | 220.6 | 0.9223 | 0.9640 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | Sözlük küçültme | v2 | 8192 × 30 | 211.6 | 0.9126 | 0.9538 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | Budama (damıtmasız) | v2 | 8192 × 24 | 171.1 | 0.4612 | 0.6104 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | Damıtma | v2 | 8192 × 24 | 171.1 | 0.9126 | 0.9448 | 0.6009 | ölçülmedi | sığmaz | uygulanamaz |
| 10 | Damıtma | v4 | 8192 × 24 | 171.1 | 0.9709 | 0.9829 | 0.9148 | ölçülmedi | sığmaz | uygulanamaz |
| 11 | PTQ ternary (eğitimsiz) | v2 | 16384 × 30 | 35.10 | 0.0000 | 0.0000 | ölçülmedi | 54.40 | sığmaz | uygulanamaz |
| 12 | PTQ int8_row | v2 | 8192 × 24 | 85.9 | 0.9223 | 0.9501 | 0.5964 | ölçülmedi | sığmaz | uygulanamaz |
| 13 | PTQ int4_row | v2 | 8192 × 24 | 48.2 | 0.9029 | 0.9432 | 0.5022 | ölçülmedi | sığmaz | uygulanamaz |
| 14 | PTQ int4_g64 | v2 | 8192 × 24 | 48.2 | 0.9029 | 0.9468 | 0.5605 | ölçülmedi | sığmaz | uygulanamaz |
| 15 | PTQ t_row | v2 | 8192 × 24 | 38.83 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 16 | PTQ t_row_a8 | v2 | 8192 × 24 | 38.83 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 17 | Ternary QAT | v2 | 8192 × 24 | 25.36 | 0.8689 | 0.9107 | 0.3946 | 79.35 | 2.887 | 20/20 |
| 18 | Ternary QAT | v4 | 8192 × 24 | 25.36 | 0.9466 | 0.9677 | 0.8251 | ölçülmedi | ölçülmedi | ölçülmedi |
| 19 | Ternary QAT, e16 (FINAL) | v4 | 8192 × 24 | 25.36 | 0.9515 | 0.9694 | 0.8565 | 77.40 | kart satırında | kart satırında |
| 20 | Kısıtlı çözümleme (gramer) | v4 | 8192 × 24 | 25.36 | 0.9612 | 0.9744 | 0.8520 | 77.40 | kart satırında | kart satırında |
| 21 | ESP32-P4 kartı (gramerli) | v4 | 8192 × 24 | 25.36 | 0.9563ᵇ | 0.9710ᵇ | 0.8520ᵇ | 77.40 | 2.878 | 20/20 |
| 22 | ESP32-P4 kartı (gramersiz) | v4 | 8192 × 24 | 25.36 | 0.9515ᵇ | 0.9694ᵇ | 0.8520ᵇ | 77.40 | 2.890 | 20/20 |

*Kaynak:* `results/main_table.md`, `results/main_table_A.csv` (tam tablo ve hücre kaynakları: Ek B, Tablo B.1).

ᵇ Kart satırlarının kalite sütunları HF değil, kartta çalışan `.bin` dosyasının (int8 gömme) kartla token düzeyinde aynı çıktıyı veren PC C motorundaki (`runt.exe`) ölçümüdür (`results/c_task_eval.csv`). Satır 20 ile 21 arasında draft EM'de fark gözlenmiştir (0.9612 / 0.9563); gömme biçimi ile değerlendirme motoru birlikte değiştiğinden fark ayrıştırılmamıştır. test_v3 EM ikisinde de 0.8520'dir.

Hız ve "kart = PC" sütunları yalnızca o satırın kendi `.bin` dosyası ölçülmüşse doludur; aynı şekilli başka bir modelin değeri yazılmamıştır (Ek B.4, B.5). PC hızı `runt.exe` ile 1 iş parçacığında, 64 token üretimde ölçülmüştür. Kart hızı EOS'ta duran üretimde ölçüldüğünden üretim uzunluğuna bağlıdır. Final QAT ve gramer satırlarında "kart satırında" yazar; bu `.bin`'in kart ölçümü satır 21–22'dedir. Satır 17'deki v2 QAT modeli, karşılaştırma için 2026-12-18'de güncel donanım yazılımıyla kartta koşturulmuştur. Koşu ile model eşlemesi `results/esp_run_models.csv` dosyasındadır.

"sığmaz": mevcut yükleme yöntemi modelin tamamını PSRAM'e kopyaladığından, ağırlıkları tek başına kartın 32 MiB'lık PSRAM'inden (33554432 bayt, `esp_mem_budget.csv`) büyük olan model kartta çalışamaz; bu satırlarda "kart = PC" uygulanamaz. PTQ t_row satırları: kart motorunda fp32 aktivasyon yolu vardır, ancak bu yapılandırmalarda gömme fp32'dir ve `.bin` olarak dışa aktarılmamıştır. Boyutları, ternary gövdeye fp32 gömme eklenerek hesaplanmıştır (teorik); 8k × 24'te bile PSRAM'i aştıkları için kart hücreleri "sığmaz"dır, PC hızı ölçülmemiştir.

Kart değerleri, ilgili `.bin` dosyasının tüm denemeleri eşleşen en yeni kart koşusundandır. Final model için bu koşu, kart güncel donanım yazılımıyla yeniden yüklendikten sonra yapılan `serial_20261218_035658.log`'dur: gramerli 20 denemenin medyanı 2.8785 (tabloda 2.878), gramersiz 20 denemenin medyanı 2.89. Bu değerler 2026-12-03 koşusuyla (`serial_20261203_165346.log`) aynıdır (Ek D.5).

### 5.1.2 Hat B: Genel Metin

Tablo 5.2, temel modelin aynı sıkıştırma adımlarından geçtikten sonraki genel dil modelleme kalitesini gösterir. bpb değerlerinde düşük değer daha iyidir.

**Tablo 5.2.** Hat B ana karşılaştırması (özet görünüm).

| # | Aşama | Vocab × katman | Boyut (MiB) | bpb ctx1024 | bpb ctx2048 | PC tok/s | Kart tok/s | Kart = PC |
|---|---|---|---|---|---|---|---|---|
| 1 | Orijinal temel model | 49152 × 30 | 256.6 | 0.9151 | 0.8906 | ölçülmedi | sığmaz | uygulanamaz |
| 2 | Sözlük küçültme | 16384 × 30 | 220.6 | ölçülmedi | 1.0619 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | Sözlük küçültme | 8192 × 30 | 211.6 | ölçülmedi | 1.2581 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | Budama (damıtmasız) | 49152 × 24 | 216.1 | ölçülmedi | 1.3183 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | Damıtma | 8192 × 24 | 171.1 | 1.1684 | 1.1393 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | PTQ int8_row | 8192 × 24 | 85.9 | 1.1682 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | PTQ int4_row | 8192 × 24 | 48.2 | 1.4794 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | PTQ int4_g64 | 8192 × 24 | 48.2 | 1.2850 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | PTQ t_row | 8192 × 24 | 38.83 | 6.9497 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 10 | PTQ t_row_a8 | 8192 × 24 | 38.83 | 7.0681 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 11 | PTQ int8_row | 16384 × 30 | 110.7 | 1.0164 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 12 | PTQ int4_row | 16384 × 30 | 62.1 | 1.2903 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 13 | PTQ int4_g64 | 16384 × 30 | 62.1 | 1.1255 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 14 | PTQ t_row | 16384 × 30 | 62.04 | 5.5828 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 15 | PTQ t_row_a8 | 16384 × 30 | 62.04 | 5.6158 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 16 | Ternary QAT (eski, 100M token) | 8192 × 24 | 25.36 | 1.4467 | 1.4533 | 78.85 | 2.895 | 12/12 |
| 17 | Ternary QAT (yeni, 1B token, kademeli) | 8192 × 24 | 25.36 | 1.2536 | 1.4917 | 79.15 | kart satırında | kart satırında |
| 18 | ESP32-P4 kartı | 8192 × 24 | 25.36 | ölçülmedi | ölçülmedi | 79.15 | 2.891 | 12/12 |

*Kaynak:* `results/main_table.md`, `results/main_table_B.csv` (tam tablo: Ek B, Tablo B.2). bpb ctx1024 = ctx 1024 / stride 512, bpb ctx2048 = ctx 2048 / stride 1024 protokolü. Tüm bpb ölçümleri `fp32` ile yapılmıştır.

Kart satırında (18) bpb kartta ya da C motorunda ölçülmemiştir; HF değeri satır 17'dedir. Satır 16'daki eski 100M QAT modeli de 2026-12-18'de dışa aktarılıp kartta koşturulmuştur. Hız sütunları, "ölçülmedi", "sığmaz" ve t_row için Tablo 5.1'in altındaki açıklamalar geçerlidir.

## 5.2 Hat A: Aşamalı Sıkıştırma Sonuçları

**SFT öncesi ve sonrası.** İnce ayar yapılmamış SmolLM2-135M-Instruct, test_draft üzerinde yalnızca 0.0049 json_valid ve 0.0000 EM almıştır. Model görevi hiç bilmemektedir. v2 verisiyle yapılan SFT sonrasında test_draft EM 0.9223 (intent 0.9854, slot F1 0.9623), test_v3 EM 0.7489 olmuştur. v4 verisiyle yeniden eğitilen `smol135_v4` ise test_draft'ta 0.9612, test_v3'te 0.9058 EM almıştır (schema_valid 1.0000). v4 öğretmeni `smol360_v4`, test_v3'te 0.9327 EM elde etmiştir.

**Sözlük küçültme (eğitimsiz).** v2 SFT modelinde yalnızca sözlük 49152'den 16384'e indirildiğinde test_draft EM 0.9223 olarak aynen korunmuştur. 8192'de EM 0.9126 olmuştur (intent 0.9806, slot F1 0.9538).

**Katman budama ve damıtma.** 8192 sözlüklü v2 modelden 6 katman silindiğinde, damıtma yapılmadan test_draft EM 0.4612'ye düşmüştür. 10 katman silindiğinde (L20) EM 0.0340'a çökmüştür. Damıtma sonrasında (`A2_v8k_L24`) test_draft EM 0.9126'ya geri kazanılmıştır. v4 zincirinde damıtılan `A4_v8k_L24` modeli test_draft'ta 0.9709, test_v3'te 0.9148 EM almıştır.

Şekil 5.1, test_v3 üzerindeki EM'in iki veri zincirinde aşamalara göre değişimini gösterir.

![Şekil 5.1. Hat A'da test_v3 (n = 223) tam eşleşme oranının sıkıştırma aşamalarına göre değişimi. v2 zincirinde 16 epoch'luk QAT yapılmamıştır; v2 QAT'ın gramerli test_v3 değerlendirmesi (EM 0.3901, `task_eval.csv`, satır 93) şekilde gösterilmemiştir. Kaynak: task_eval.csv, v4_colab/lineA_v4_task_eval_v4.csv.](tez/figures/sekil_5_1_hatA_em.png)

*Şekil 5.1. Hat A'da test_v3 (n = 223) tam eşleşme oranının sıkıştırma aşamalarına göre değişimi. v2 zincirinde 16 epoch'luk QAT yapılmamıştır; v2 QAT'ın gramerli test_v3 değerlendirmesi (EM 0.3901, `task_eval.csv`, satır 93) şekilde gösterilmemiştir. Kaynak: task_eval.csv, v4_colab/lineA_v4_task_eval_v4.csv.*

## 5.3 Eğitim Sonrası Kuantizasyon (PTQ) ile Ternary QAT'ın Karşılaştırılması

Aynı 8k × 24 FP32 checkpoint'ine eğitimsiz PTQ uygulanmış ve sonuç aynı mimarideki ternary QAT modelleriyle karşılaştırılmıştır. PTQ yalnızca bloklardaki doğrusal ağırlıklara uygulanmış, gömme FP32 bırakılmıştır.

**Tablo 5.3.** Hat A'da PTQ bit genişliği ile ternary QAT'ın karşılaştırılması (`A2_v8k_L24`).

| Yapılandırma | Ağırlık | Aktivasyon | Küme (n) | EM | json_valid | intent_acc | slot_f1 | answer_ce |
|---|---|---|---|---|---|---|---|---|
| fp | fp32 | fp32 | test_draft (206) | 0.9175 | 1.0000 | 0.9757 | 0.9483 | 0.0223 |
| fp | fp32 | fp32 | test_v3 (223) | 0.5964 | 1.0000 | 0.8969 | 0.7399 | 0.1575 |
| int8_row | int8, satır | fp32 | test_draft (206) | 0.9223 | 1.0000 | 0.9806 | 0.9501 | 0.0224 |
| int8_row | int8, satır | fp32 | test_v3 (223) | 0.5964 | 1.0000 | 0.8924 | 0.7352 | 0.1565 |
| int4_row | int4, satır | fp32 | test_draft (206) | 0.9029 | 1.0000 | 0.9709 | 0.9432 | 0.0292 |
| int4_row | int4, satır | fp32 | test_v3 (223) | 0.5022 | 1.0000 | 0.9013 | 0.6926 | 0.2069 |
| int4_g64 | int4, g64 | fp32 | test_draft (206) | 0.9029 | 1.0000 | 0.9757 | 0.9468 | 0.0239 |
| int4_g64 | int4, g64 | fp32 | test_v3 (223) | 0.5605 | 1.0000 | 0.9148 | 0.7228 | 0.1911 |
| t_row | ternary, satır | fp32 | test_draft (206) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.2473 |
| t_row | ternary, satır | fp32 | test_v3 (223) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.2612 |
| t_row_a8 | ternary, satır | int8 | test_draft (206) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15.0171 |
| t_row_a8 | ternary, satır | int8 | test_v3 (223) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15.0456 |
| QAT (`QA_v8k_L24`, v2) | ternary QAT | int8 | test_draft (206) | 0.8689 | 1.0000 | 0.9660 | 0.9107 | 0.0748 |
| QAT (`QA_v8k_L24`, v2) | ternary QAT | int8 | test_v3 (223) | 0.3946 | 0.9776 | 0.8117 | 0.5814 | 0.7518 |
| QAT (`QA4_v8k_L24_e16`, v4) | ternary QAT | int8 | test_draft (206) | 0.9563 | 1.0000 | 0.9951 | 0.9728 | 0.0132 |
| QAT (`QA4_v8k_L24_e16`, v4) | ternary QAT | int8 | test_v3 (223) | 0.8520 | 1.0000 | 0.9641 | 0.9073 | 0.0395 |

*Kaynak:* `results/ptq_bits.csv`, satır 2–17. Tüm satırlarda gömme FP32'dir ve ölçüm `fp32` ile yapılmıştır.

int8 PTQ, FP32 ile neredeyse aynı sonucu vermiştir. int4 PTQ yalnızca sınırlı bir kayba yol açmıştır. Buna karşılık eğitimsiz ternary PTQ her iki kümede de 0.0000 json_valid ve 0.0000 EM ile tamamen çökmüştür. Cevap üzerindeki çapraz entropi (answer_ce) 0.0223'ten 14.2473–15.0171 aralığına çıkmıştır. Aynı çöküş 16k × 30 modelinde (`A2_v16k_L30`) de gözlenmiştir: EM 0.0000, answer_ce 0.0148'den 16.4128–18.7741 aralığına.

**Tablo 5.4.** Hat B'de PTQ bit genişliği ile ternary QAT'ın karşılaştırılması (WikiText-2 test, ctx 1024 / stride 512).

| Model | Yapılandırma | Ağırlık | Aktivasyon | n_tokens | bpb | token_ppl |
|---|---|---|---|---|---|---|
| B_v8k_L24 | fp | fp32 | fp32 | 370693 | 1.1681 | 16.8108 |
| B_v8k_L24 | int8_row | int8 | fp32 | 370693 | 1.1682 | 16.8162 |
| B_v8k_L24 | int4_row | int4 | fp32 | 370693 | 1.4794 | 35.6629 |
| B_v8k_L24 | int4_g64 | int4 | fp32 | 370693 | 1.2850 | 22.2965 |
| B_v8k_L24 | t_row | ternary | fp32 | 370693 | 6.9497 | 19573164.1690 |
| B_v8k_L24 | t_row_a8 | ternary | int8 | 370693 | 7.0681 | 26056009.8972 |
| B_v8k_L24 (`QB_v8k_L24`) | QAT | ternary QAT | int8 | 370693 | 1.4467 | 32.9551 |
| B_v16k_L30 | fp | fp32 | fp32 | 334717 | 1.0161 | 15.1591 |
| B_v16k_L30 | int8_row | int8 | fp32 | 334717 | 1.0164 | 15.1731 |
| B_v16k_L30 | int4_row | int4 | fp32 | 334717 | 1.2903 | 31.5679 |
| B_v16k_L30 | int4_g64 | int4 | fp32 | 334717 | 1.1255 | 20.3131 |
| B_v16k_L30 | t_row | ternary | fp32 | 334717 | 5.5828 | 3069784.1501 |
| B_v16k_L30 | t_row_a8 | ternary | int8 | 334717 | 5.6158 | 3352904.7674 |
| B_v16k_L30 (`QB_v16k_L30`) | QAT | ternary QAT | int8 | 334717 | 1.3401 | 36.0719 |

*Kaynak:* `results/ptq_bits.csv`, satır 18–31 (gömme FP32).

Hat B'de de benzer bir örüntü görülmüştür: int8 bpb'yi yalnızca 0.0001–0.0003 artırmıştır (1.1681 → 1.1682, 1.0161 → 1.0164), int4 belirgin kayıp vermiştir (8k × 24'te satır ölçekle 1.4794, g64 ile 1.2850), ternary PTQ ise bpb'yi 5.58–7.07 aralığına çıkararak modeli kullanılamaz hâle getirmiştir. Bu sonuçlar, incelenen absmean tabanlı ternary PTQ yapılandırmalarının yetersiz kaldığını ve QAT'ın kaliteyi büyük ölçüde geri kazandırdığını göstermektedir (Bölüm 6.1); tüm olası ternary PTQ yöntemleri denenmemiştir.

## 5.4 Hat A: Ternary QAT ve Kısıtlı Çözümleme

**v2 QAT.** v2 verisiyle eğitilen `QA_v8k_L24`, test_draft'ta 0.8689 EM almasına karşın test_v3'te yalnızca 0.3946 EM'de kalmıştır. Hata analizinde test_v3'te eğitimde görülmemiş slot değeri içeren 90 örnek bulunmuştur. Gramerli `QA_v8k_L24` bu örneklerin yalnızca 2'sinde (2/90) tam eşleşme sağlayabilmiştir. Bu bulgu v4 verisinin üretilmesine yol açmıştır (Bölüm 3.2.2). Dolayısıyla test_v3, yöntem geliştirmeye geri bildirim vermiş bir kümedir (Bölüm 3.2.3).

**v4 QAT adayları.** Tablo 5.5, v4 verisiyle eğitilen QAT adaylarının dev_v3 (seçim kümesi, n = 200) ve test_v3 sonuçlarını göstermektedir. dev_v3'te en yüksek EM final modele aittir (0.8150).

**Tablo 5.5.** v4 ternary QAT adaylarının dev_v3 (n = 200) ve test_v3 (n = 223) sonuçları (normal çözümleme).

| Aday | Vocab × katman | Ölçek | Eğitim bütçesi | dev_v3 EM | test_v3 EM |
|---|---|---|---|---|---|
| `QA4_v8k_L24` | 8192 × 24 | satır | standart (6690 adım) | 0.7950 | 0.8251 |
| `QA4_v8k_L24_e16` (FINAL) | 8192 × 24 | satır | en fazla 16 epoch, erken durdurma | 0.8150 | 0.8565 |
| `QA4_v16k_L24` | 16384 × 24 | satır | standart | 0.7700 | 0.8610 |
| `QA4_v16k_L20` | 16384 × 20 | satır | standart | 0.7600 | 0.8341 |
| `QA4_v16k_L30` | 16384 × 30 | satır | standart | 0.7500 | 0.8206 |
| `QA4_v8k_L30` | 8192 × 30 | satır | standart | 0.7450 | 0.7892 |
| `QA4g128_v8k_L24` | 8192 × 24 | grup 128, FP16 | standart | 0.7700 | 0.8341 |
| `QA4g128_v16k_L24` | 16384 × 24 | grup 128, FP16 | standart | 0.7850 | 0.8565 |

*Kaynak:* test_v3: `results/v4_colab/lineA_v4_task_eval_v4.csv` (satır 60, 90, 66, 84, 72, 78, 96, 102); dev_v3: `results/v4_colab/lineA_v4_v4_summary.csv` (`normal_em__dev3`, satır 9–16). Final modelin en iyi adımı 7705, durma adımı 10385'tir (Ek C).

Final model olarak `QA4_v8k_L24_e16` seçilmiştir. Seçimde dev_v3 EM'i 0.8150'dir. Model Colab FP32 değerlendirmesinde test_v3'te 0.8565, test_draft'ta 0.9515 EM almıştır. Yerel PC'deki FP32 değerlendirmede (Tablo 5.3) değerler test_draft için 0.9563, test_v3 için 0.8520'dir. İki ölçüm arasında her kümede birer örneklik fark vardır (1/206 = 0.0049, 1/223 = 0.0045). Bu farkın nedeni doğrulanmamıştır (Ek D). 8k × 24 mimarisinin seçilme gerekçesi Bölüm 6.2'de tartışılmıştır.

**Kısıtlı çözümleme.** Final modelde gramer maskesi açıldığında schema_valid test_draft'ta 0.9951'den 1.0000'a, test_v3'te 0.9955'ten 1.0000'a çıkmıştır. Gramerli çözümlemede EM test_draft'ta 0.9515'ten 0.9612'ye yükselmiş, test_v3'te 0.8565'ten 0.8520'ye düşmüştür. test_v3'teki bu tek örneklik fark (0.0045), nedeni doğrulanmamış ölçüm farkıyla aynı büyüklüktedir. Bu nedenle anlamlı bir kalite kaybı olarak yorumlanmamıştır. Kısıtlı çözümlemenin asıl kazanımı, final modelde değerlendirilen kümelerde schema_valid'in 1.0000 ölçülmesidir. Bu bir garanti değildir: DFA her adımda geçerli bir önek üretilmesini sağlar, ancak çıktı uzunluk sınırına ulaşmadan tamamlanmazsa JSON yarım kalabilir. Nitekim karışık hassasiyetli bir PTQ modelinde (`ptq_A2_v8k_L24_g128_i8L0_23_v4.bin`) 20 örneğin 15'inde çıktı şemaya uymamıştır; Python ve C çıktıları aynı olduğu hâlde JSON 48 token sınırında tamamlanmamıştır (`ternary_constrained_check.csv`, satır 142–161).

## 5.5 Hat B: Genel Dil Modelleme Sonuçları

Tablo 5.6, tüm Hat B adaylarını ana protokolde (ctx 1024 / stride 512) bpb'ye göre sıralar.

**Tablo 5.6.** Tüm Hat B adaylarının WikiText-2 test bpb değerleri (ctx 1024 / stride 512).

| Model | Vocab | Parametre | n_tokens | bpb | token_ppl |
|---|---|---|---|---|---|
| Orijinal SmolLM2-135M | 49152 | 134515008 | 303268 | 0.915076 | 14.9130 |
| Damıtma `B_v16k_L30` | 16384 | 115640640 | 334717 | 1.016088 | 15.1591 |
| Damıtma `B_v16k_L24_CEonly` | 16384 | 94400064 | 334717 | 1.080603 | 18.0152 |
| Damıtma `B_v8k_L30` | 8192 | 110922048 | 370693 | 1.085572 | 13.7719 |
| Damıtma `B_v16k_L24` | 16384 | 94400064 | 334717 | 1.096337 | 18.7898 |
| Damıtma `B_v8k_L24` | 8192 | 89681472 | 370693 | 1.168405 | 16.8229 |
| Damıtma `B_v16k_L20` | 16384 | 80239680 | 334717 | 1.181277 | 23.5842 |
| Damıtma `B_v8k_L20` | 8192 | 75521088 | 370693 | 1.250550 | 20.5158 |
| QAT `QB_v8k_L24_1B_ramp` | 8192 | 89681472 | 370693 | 1.253621 | 20.6686 |
| QAT `QB_v16k_L30` | 16384 | 115640640 | 334717 | 1.340099 | 36.0719 |
| QAT `QB_v16k_L24` | 16384 | 94400064 | 334717 | 1.388535 | 41.0630 |
| QAT `QB_v8k_L30` | 8192 | 110922048 | 370693 | 1.413087 | 30.3826 |
| QAT `QB_v16k_L20` | 16384 | 80239680 | 334717 | 1.431177 | 46.0257 |
| QAT `QB_v8k_L24` (eski) | 8192 | 89681472 | 370693 | 1.446729 | 32.9551 |
| QAT `QB_v8k_L20` | 8192 | 75521088 | 370693 | 1.481030 | 35.8023 |

*Kaynak:* `results/lineB_bpb_ctx1024.csv`, satır 2–16 (`fp32`, n_bytes = 1292013).

**Tablo 5.7.** Hat B adaylarının vocab × katman hız–kalite karşılaştırması.

| Vocab × katman | Parametre | Damıtma bpb (1024) | QAT bpb (1024) | QAT-1B bpb (1024) | Damıtma bpb (2048) | QAT bpb (2048) | QAT-1B bpb (2048) | Boyut (MiB) | Hat A şekil ref. PC tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 8192 × 30 | 110922048 | 1.0856 | 1.4131 | ölçülmedi | 1.0518 | 1.4171 | ölçülmedi | 30.57 | 64.68 |
| 8192 × 24 | 89681472 | 1.1684 | 1.4467 | 1.2536 | 1.1393 | 1.4533 | 1.4917 | 25.36 | 79.35 |
| 8192 × 20 | 75521088 | 1.2506 | 1.4810 | ölçülmedi | 1.2239 | 1.4914 | ölçülmedi | 21.89 | 87.14 |
| 16384 × 30 | 115640640 | 1.0161 | 1.3401 | ölçülmedi | 0.9863 | 1.3416 | ölçülmedi | 35.10 | 55.07 |
| 16384 × 24 | 94400064 | 1.0963 | 1.3885 | ölçülmedi | 1.0708 | 1.4003 | ölçülmedi | 29.89 | 64.95 |
| 16384 × 20 | 80239680 | 1.1813 | 1.4312 | ölçülmedi | 1.1575 | 1.4434 | ölçülmedi | 26.42 | 72.83 |

*Kaynak:* `results/main_table.md`, `results/main_table_B_sub.csv`. "QAT" sütunları ilk QAT kuyruğudur (her biri yaklaşık 100M token). Boyut, v3 `.bin` dosyasının boyutudur. Son sütun, aynı şekildeki Hat A `.bin` dosyasının (`QA_<vocab>_L<katman>_t2.bin`) PC hızıdır. 8k × 24 dışındaki Hat B adaylarının `.bin` dosyası yoktur; tutarlılık için tüm satırlarda bu referans verilmiştir (8k × 24 Hat B `.bin` dosyalarının kendi hızları Tablo 5.2'dedir) (`runt`, tek iş parçacığı, 2026-12-18); ölçülen modelin hızı değil, şeklin kaba bir referansıdır (Ek B.4).

![Şekil 5.2. Hat B'de altı vocab × katman mimarisi için FP damıtma ve ternary QAT bpb değerleri (ctx 1024 / stride 512). Düşük değer daha iyidir. Kesikli çizgi orijinal modeldir. Kaynak: lineB_bpb_ctx1024.csv.](tez/figures/sekil_5_2_hatB_bpb.png)

*Şekil 5.2. Hat B'de altı vocab × katman mimarisi için FP damıtma ve ternary QAT bpb değerleri (ctx 1024 / stride 512). Düşük değer daha iyidir. Kesikli çizgi orijinal modeldir. Kaynak: lineB_bpb_ctx1024.csv.*

Hat B'nin özet bulguları şunlardır:

- **ctx 2048 protokolünde başlangıç adımları:** Orijinal model 0.890559 bpb almıştır. Eğitimsiz sözlük küçültme bu değeri 16384'te 1.061947'ye, 8192'de 1.258128'e çıkarmıştır. Damıtmasız budama (49152 sözlük) L24'te 1.318305, L20'de 2.009835, L15'te 3.183828 bpb vermiştir.
- **100M token damıtma (ctx 2048):** Sözlük ve budama sonrasında 100007936 token damıtma ile bpb değerleri şöyle olmuştur: `B_v16k_L30` 0.986273, `B_v16k_L24` 1.070771, `B_v8k_L30` 1.051780, `B_v8k_L24` 1.139313, `B_v16k_L20` 1.157498, `B_v8k_L20` 1.223929. Öğretmensiz, yalnızca CE ile eğitilen `B_v16k_L24_CEonly` 1.054176 bpb ile aynı bütçedeki KD'li `B_v16k_L24`'ün (1.070771) biraz önünde kalmıştır. Aynı eğilim ctx 1024'te de görülmüştür (1.080603'e karşı 1.096337).
- **1B token kademeli QAT:** ctx 1024 protokolünde 8k × 24 modeli 1.253621 bpb'ye inmiş ve FP damıtma modeline (1.168405) belirgin biçimde yaklaşmıştır. Eski QAT'ın değeri 1.446729'dur. Ancak ctx 2048 protokolünde aynı model 1.491683 bpb (token_ppl 36.7357) vermiştir ve eski QAT'tan (1.453300) daha kötüdür. Eski QAT da seq_len = 1024 ile eğitildiğinden bu bozulmanın nedeni yalnızca eğitim bağlamı olamaz; token bütçesi ve kademeli geçişin etkisi ayrıştırılmamıştır.
- **Ternary PTQ:** Eğitimsiz ternary PTQ, `B_v8k_L24`'te 6.9497 (t_row) ve 7.0681 (t_row_a8) bpb, damıtılmış `B_v16k_L30`'da 5.5828 ve 5.6158 bpb vermiştir (hepsi ctx 1024 / stride 512). Ayrı bir protokolde (ctx 2048 / stride 1024) ve farklı bir modelde, damıtmasız 16k temel modelde ternary PTQ 7.4399 bpb vermiştir (`qat.csv`, satır 8). Bu değerlerle model tamamen bozulmuştur.

## 5.6 Bellek Bütçesi

8k × 24 ternary v3 dosyası 25.364 MiB'tır (26595840 bayt). Bu boyutun dağılımı şöyledir: 4751360 bayt int8 gömme, 21731328 bayt ternary gövde, 112896 bayt norm ağırlıkları ve 256 bayt başlık. Aynı model Q8_0 biçiminde 90.952 MiB tutmaktadır. Tablo 5.8, adayların 32 MiB PSRAM'e sığıp sığmadığını göstermektedir.

**Tablo 5.8.** Ternary v3 adaylarının boyutu ve 32 MiB PSRAM'e sığma durumu (seq_len = 128).

| Vocab × katman | Dosya (MiB) | Q8_0 (MiB) | KV önbelleği (MiB) | Ağırlık sığar mı | KV ile toplam sığar mı |
|---|---|---|---|---|---|
| 16384 × 30 | 35.103 | 117.275 | 5.625 | Hayır | Hayır |
| 16384 × 24 | 29.895 | 95.733 | 4.5 | Evet | Hayır |
| 16384 × 20 | 26.423 | 81.372 | 3.75 | Evet | Evet |
| 8192 × 30 | 30.571 | 112.494 | 5.625 | Evet | Hayır |
| 8192 × 24 | 25.364 | 90.952 | 4.5 | Evet | Evet |
| 8192 × 20 | 21.892 | 76.59 | 3.75 | Evet | Evet |

*Kaynak:* `results/ternary_size.csv`, satır 2–7.

`esp_mem_budget.py` ile hesaplanan bütçeye göre (kartta ölçülmüş tüketim değildir), 8k × 24 modeli seq_len = 128 ile (4.500 MiB KV önbelleği dahil) toplam 30.244 MiB (31712967 bayt) PSRAM kullanmaktadır. "ternary" yapılandırmasında yükleme sonrası 1841465 bayt boş kalır, 524288 bayt rezerv vardır. Ağ tamponları içeren "demo" yapılandırmasında toplam rezerv 1572864 bayttır (524288 bayt LLM + 1048576 bayt ağ; LLM rezervi tokenizer ve gramer tablolarını kapsar, `llm_reserve_covers_tok_grammar = True`). Betiğin yükleme koşuluna göre teorik marj 33554432 − 4718592 (KV) − 1572864 (rezerv) − 26595840 (model) = 667136 bayttır (≈ 0.64 MiB) ve model yüklenir (`load_ok = True`). Bütçe satırındaki model `QA_v8k_L24_t2.bin`'dir; final model aynı boyuttadır (26595840 bayt). Buna karşılık v4 grup-128 FP16 ölçekli model (26.260 MiB ağırlık), "ternary" yapılandırmasında sığmakta (31.140 MiB kullanım, 901433 bayt boş), ancak "demo" yapılandırmasında sığmamaktadır (`load_ok = False`).

## 5.7 Doğrulama Sonuçları

**Çekirdek testi.** Python referansı ile C ternary çekirdeği 130/130 durumda bit düzeyinde aynı sonucu vermiştir: kuantize değerler, ölçekler ve tamsayı çıktılar eşittir.

**Kart ile PC eşleşmesi.** Hat B serbest metin testinde ilk denemede yalnızca 6/12 eşleşme alınmıştır. `llm_math.h` düzeltmesinden sonra (commit `b985e8e`) Hat B'de 12/12, Hat A v4'te 40/40 eşleşme sağlanmıştır. Denetim düzeltmeleri döneminde yapılan kart yeniden koşusunda da Hat A v4 için 40/40 eşleşme alınmıştır. Bu koşunun hangi donanım yazılımı derlemesiyle yapıldığı kayıtlı değildir.

**Kartta çalışan dosyanın görev kalitesi.** HF değerlendirmeleri fp32 gömmeyle yapılır, oysa kart int8 gömmeli `.bin` dosyasını çalıştırır. Bu farkı ölçmek için kartla token düzeyinde aynı çıktıyı veren PC C motoru (`runt.exe`), final `.bin` dosyasıyla test kümelerinin tamamında koşturulmuştur (`eval/c_task_eval.py`). Tablo 5.9 sonuçları verir.

**Tablo 5.9.** Final `.bin` dosyasının PC C motorundaki görev kalitesi (int8 gömme, 64 token sınırı).

| Küme | Kip | n | json_valid | schema_valid | EM | intent | slot F1 |
|---|---|---|---|---|---|---|---|
| test_draft | gramersiz | 206 | 1.0000 | 0.9951 | 0.9515 | 0.9951 | 0.9694 |
| test_draft | gramerli | 206 | 1.0000 | 1.0000 | 0.9563 | 0.9951 | 0.9710 |
| test_v3 | gramersiz | 223 | 1.0000 | 0.9910 | 0.8520 | 0.9641 | 0.9073 |
| test_v3 | gramerli | 223 | 1.0000 | 1.0000 | 0.8520 | 0.9641 | 0.9098 |

*Kaynak:* `results/c_task_eval.csv` (model SHA-256 `f18e5097…`). Tahminler `results/preds/c_task_eval_*.jsonl` dosyalarındadır.

En uzun üretim 37 token olduğundan kartın 48 token sınırı bu kümelerde sonucu etkilemez. test_v3'te C motoru gramerli kipte 0.8520 EM almıştır; HF fp32 gömmeyle ölçülen gramersiz değer 0.8565'tir. Kart, bu motorla Hat A'nın 20 istemi × 2 kipinde birebir aynı token dizisini ürettiğinden (40/40), bu değerler kartta beklenen kaliteyi gösterir; ancak tüm kümeler kartın kendisinde koşturulmamıştır.

**PC host derlemesi ile PC referansı.** Tablo 5.10, donanım yazılımının PC'de derlenmiş hâlinin `runt.exe` ile karşılaştırmasını gösterir. Her test, `95c9d55` commit'inden (2026-12-03 16:06:04 +0300) önce ve sonra birer kez koşulmuştur. Tüm koşularda tüm durumlar özdeş çıkmıştır.

**Tablo 5.10.** PC host derlemesi ile PC referansının eşleşme testleri (2026-12-03).

| CSV | Koşu zamanı | Sonuç | Commit'e göre |
|---|---|---|---|
| `esp_ternary_pc_check.csv` | 15:39:42 | 80/80 | önce |
| `esp_ternary_pc_check.csv` | 16:40:11 | 80/80 | sonra |
| `esp_lineB_pc_check.csv` | 15:45:32 | 120/120 | önce |
| `esp_lineB_pc_check.csv` | 16:42:21 | 120/120 | sonra |
| `esp_interactive_pc_check.csv` | 15:50:18 | 8002/8002 (tokenizer 7986, uçtan uca 15, cevap ayrıştırma 1) | önce |
| `esp_interactive_pc_check.csv` | 16:46:25 | 8002/8002 (tokenizer 7986, uçtan uca 15, cevap ayrıştırma 1) | sonra |

*Kaynak:* belirtilen CSV dosyaları (satır aralıkları Ek A'da). Zaman damgaları yerel saattir.

Bu koşular sırasında çalışma ağacında commit'lenmemiş değişiklikler bulunmaktadır (`runt.c`, `llm.c`, `llm_math.h`, `Kconfig.projbuild` ve test dosyaları). Bu nedenle commit sonrası koşular, `95c9d55` sonrasındaki ek düzeltmeleri içeriyor olabilir ya da içermiyor olabilir. Daha önceki tekil kontrollerde önek önbelleği için 160/160, v4 modeli için 200/200 ve beklenen çıktı kontrolü için 120/120 eşleşme alınmıştır.

## 5.8 Çıkarım Hızı

**PC.** `runt.exe` (tek iş parçacığı, `RUNT_MATMUL=1`, 64 token, 3 tekrarın medyanı) ile 2026-12-18'de güncel derlemeyle ölçülen hızlar şöyledir: final model (8k × 24) 77.40 tok/s, Hat B 1B modeli 79.15 tok/s, 8k × 20 modelleri 87.14 ve 91.97 tok/s, 16k × 30 modelleri 54.40 ve 55.07 tok/s (`ternary_c_speed.csv`). Aynı .bin'in tekrarları arasında da 67.02–78.16 aralığında sapma görülmüştür; bu PC ölçümleri kaba bir karşılaştırma içindir. Önceki derlemeyle Kasım 2026'da ölçülen değerler (8k × 24'te 67.96, 8k × 20'de 79.25, 16k × 30'da 48.31 tok/s; LUT4 kipinde 8k × 20'de 29.67 tok/s) aynı dosyadadır.

**ESP32-P4.** Kart hızının optimizasyon adımlarına göre değişimi Şekil 5.3'te verilmiştir. Tüm adımlarda kart çıktıları o adımın PC referansıyla 40/40 eşleşmiştir. Seri loglar modelin adını yazmadığından her koşunun modeli, log tokenları eski ve yeni PC referanslarıyla karşılaştırılarak belirlenmiştir (`results/esp_run_models.csv`): ilk iki adım eski v2 modeliyle (`QA_v8k_L24_t2.bin`), sonrakiler final modelle yapılmıştır. İki model aynı şekle (8192 × 24) sahiptir, ancak adımlar arasında model, tokenizer ve istem token dizileri de değiştiği için bu bir kontrollü ablasyon değildir:

- TMAC, 2 çekirdek, öneksiz: medyan 1.561 tok/s (min 1.547, max 1.575).
- TMAC ve önek KV önbelleği: medyan 1.7695 tok/s (min 1.751, max 1.787).
- PIE SIMD ve önek KV önbelleği: medyan 2.834 tok/s (min 2.787, max 2.879).
- `llm_math.h` sonrası Hat A v4: medyan 2.902 tok/s (min 2.854, max 2.947).
- 2026-12-03 koşusu (`serial_20261203_155105.log`), Hat A v4: 40 koşunun medyanı 2.885 tok/s (min 2.838, max 2.929).
- 2026-12-03 ikinci koşu (`serial_20261203_165346.log`): 40 koşunun medyanı 2.8855; gramerli 20 koşunun medyanı 2.8785, gramersiz 20 koşunun medyanı 2.89 tok/s.
- 2026-12-18, güncel kaynaktan derlenmiş donanım yazılımı (`serial_20261218_035658.log`, ana tablonun kaynağı): 40 koşunun medyanı 2.886; gramerli 2.8785 (tabloda 2.878), gramersiz 2.89 tok/s.

Hat B (`QB_v8k_L24_1B_ramp`) ilk olarak 2026-11-27'de `llm_math.h` sonrası derlemeyle 12/12 eşleşme ve medyan 2.904 tok/s (min 2.876, max 2.913) vermiştir (`serial_20261127_003449.log`). 2026-12-18'de güncel kaynaktan derlenen donanım yazılımıyla yeniden koşturulmuş, yine 12/12 eşleşmiş ve medyan 2.891 tok/s (min 2.862, max 2.9) ölçülmüştür (`serial_20261218_023703.log`); ana tablo bu koşuyu kullanır.

Aynı gün, eski v2 Hat A modeli (`QA_v8k_L24_t2.bin`) de güncel donanım yazılımıyla kartta koşturulmuş, 40/40 eşleşmiş ve 40 koşunun medyanı 2.885 tok/s olmuştur (gramerli 20 koşu 2.8755, gramersiz 20 koşu 2.887; `serial_20261218_015331.log`). Bu değer final modelin aynı günkü 40 koşu medyanına (2.886) çok yakındır. Aynı model eski donanım yazılımıyla 1.561 ve 1.7695 tok/s verdiği için Şekil 5.3'teki ilk iki adımın düşük hızı büyük ölçüde model farkından değil, donanım yazılımı farkından gelmektedir.

![Şekil 5.3. ESP32-P4 kartında Hat A çıkarım hızının optimizasyon adımlarına göre değişimi (her çubuk 40 koşunun medyanı, tüm adımlarda kart = PC 40/40; ilk iki adım eski v2 modeliyle yapılmıştır, kontrollü ablasyon değildir). Kaynak: esp_compare.csv, esp_run_models.csv.](tez/figures/sekil_5_3_esp_hiz.png)

*Şekil 5.3. ESP32-P4 kartında Hat A çıkarım hızının optimizasyon adımlarına göre değişimi (her çubuk 40 koşunun medyanı, tüm adımlarda kart = PC 40/40; ilk iki adım eski v2 modeliyle yapılmıştır, kontrollü ablasyon değildir). Kaynak: esp_compare.csv, esp_run_models.csv.*

Tablo 5.11, kart üzerindeki yalıtılmış `LLM_BENCH` ölçümlerini verir. Bu ölçümlerde çekirdek sayısının ve çekirdek türünün etkisi ayrı ayrı görülebilir.

**Tablo 5.11.** Kart üzerinde 1 ve 2 çekirdek ile TMAC ve PIE karşılaştırması.

| Kart koşusu | Hat | Çekirdek | 1 çekirdek (tok/s) | 2 çekirdek (tok/s) | 2/1 hızlanma | PIE/TMAC (2 çekirdek) |
|---|---|---|---|---|---|---|
| `serial_20261203_155105` | A | PIE | 1.815 | 2.879 | 1.586× | 1.615× |
| `serial_20261203_155105` | A | TMAC | 1.077 | 1.783 | 1.655× | |
| `serial_20261127_004659` | A | PIE | 1.820 | 2.896 | 1.591× | 1.618× |
| `serial_20261127_004659` | A | TMAC | 1.079 | 1.790 | 1.660× | |
| `serial_20261127_003449` | B | PIE | 1.898 | 3.006 | 1.584× | 1.631× |
| `serial_20261127_003449` | B | TMAC | 1.105 | 1.843 | 1.667× | |

*Kaynak:* `results/esp_bench.csv`, satır 9–14. Tüm satırlarda 1 ve 2 çekirdek çıktıları token düzeyinde aynıdır (`tokens_identical = 1`).

## 5.9 Uçtan Uca Demo ve Gecikme

Demo sunucusunun duman testinin son koşusunda 60/60 senaryo geçmiştir. Bu senaryoların 22'si PC modeli simülasyonu, 27'si oda haritası testidir. Kalan 11'i, `demo/smoke_test.py` betiğinin sabit istatistiklerle gönderdiği simüle ESP POST istekleridir. Bu 11 istek gerçek karttan gelmemektedir. Gerçek kartla Wi-Fi ve HTTP üzerinden ölçülen uçtan uca süreler Tablo 5.11'de verilmiştir.

**Tablo 5.12.** ESP32-P4 uçtan uca gecikme özeti (14 komut × 3 tekrar, n = 42).

| Bileşen | CSV sütunu | Medyan | Min | Max | Birim |
|---|---|---|---|---|---|
| İstem uzunluğu | `n_prompt` | 26.5 | 21 | 31 | token |
| Üretilen çıktı uzunluğu | `n_tokens` | 19.5 | 11 | 26 | token |
| Seri → kart başlangıcı | `serial_to_start_ms` | 29.0 | 15.5 | 33.3 | ms |
| Prefill süresi | `prefill_ms` | 4115.75 | 2293.4 | 5623.1 | ms |
| Decode süresi | `decode_ms` | 6260.3 | 3344.5 | 8620.7 | ms |
| Model üretimi (prefill + decode) | `gen_ms` | 10064.75 | 5637.9 | 14243.8 | ms |
| İlk token gecikmesi | `first_token_ms` | 4144.7 | 2310.6 | 5655.4 | ms |
| Model üretim hızı | `tok_s` | 2.94 | 2.9 | 2.99 | tok/s |
| HTTP POST gidiş (kart → sunucu) | `post_up_ms` | 48.9 | 17.5 | 155.2 | ms |
| HTTP POST dönüş (sunucu → kart) | `post_down_ms` | 165.8 | 32.8 | 264.7 | ms |
| HTTP POST gidiş-dönüş | `post_rtt_ms` | 255.9 | 77.9 | 382.1 | ms |
| Toplam (Enter → sunucu alış) | `total_ms` | 10131.25 | 5702.0 | 14434.6 | ms |
| Cevaba kadar toplam (Enter → kart REPLY) | `to_reply_ms` | 10216.75 | 5962.7 | 14483.3 | ms |
| Altın JSON doğruluğu | `json_gold_ok` | 42/42 | – | – | doğru / toplam |
| Sunucuda uygulanma | `server_applied` | 42/42 | – | – | uygulandı / toplam |

*Kaynak:* `results/e2e_latency.csv`, satır 44 (medyan), 45 (min), 46 (max).

![Şekil 5.4. Uçtan uca sürenin bileşenleri (medyan, n = 42). Her bileşenin medyanı ayrı hesaplanmıştır; medyanlar toplanamaz. Model üretimi medyanı (10064.75 ms), toplam süre medyanına (10131.25 ms) yakındır. Kaynak: e2e_latency.csv.](tez/figures/sekil_5_4_e2e.png)

*Şekil 5.4. Uçtan uca sürenin bileşenleri (medyan, n = 42). Her bileşenin medyanı ayrı hesaplanmıştır; medyanlar toplanamaz. Model üretimi medyanı (10064.75 ms), toplam süre medyanına (10131.25 ms) yakındır. Kaynak: e2e_latency.csv.*

# 6. TARTIŞMA

İki hattın aynı sıkıştırma adımlarındaki durumu Tablo 6.1'de yan yana verilmiştir. Hat A'nın sözlük satırı v2 zincirinden, diğer Hat A satırları v4 zincirindendir; kart satırında Hat A gramerli, Hat B gramersiz koşulmuştur.

**Tablo 6.1.** Hat A ve Hat B'nin ana aşamalardaki özet değerleri.

| Aşama | Hat A test_v3 EM | Hat A draft EM | Hat B bpb ctx1024 | Hat B bpb ctx2048 | Boyut (MiB) | Kart tok/s (A / B) | Kart = PC (A / B) |
|---|---|---|---|---|---|---|---|
| Orijinal model | ölçülmedi | 0.0000 | 0.9151 | 0.8906 | 256.6 | sığmaz / sığmaz | uygulanamaz / uygulanamaz |
| Sözlük küçültme (8192 × 30) | ölçülmedi | 0.9126 | ölçülmedi | 1.2581 | 211.6 | sığmaz / sığmaz | uygulanamaz / uygulanamaz |
| Damıtma (8192 × 24) | 0.9148 | 0.9709 | 1.1684 | 1.1393 | 171.1 | sığmaz / sığmaz | uygulanamaz / uygulanamaz |
| Ternary QAT (final) | 0.8565 | 0.9515 | 1.2536 | 1.4917 | 25.36 | kart satırında / kart satırında | kart satırında / kart satırında |
| ESP32-P4 kartı | 0.8520 | 0.9563 | ölçülmedi | ölçülmedi | 25.36 | 2.878 / 2.891 | 20/20 / 12/12 |

*Kaynak:* `results/main_table_A.csv`, `results/main_table_B.csv` (Tablo 5.1 ve 5.2'nin ilgili satırları). Hat A kart satırının kalitesi PC C motorundandır (Tablo 5.9).

## 6.1 Ternary PTQ Neden Başarısız Oldu ve QAT Neden Gerekliydi?

Bit genişliği deneyi (Tablo 5.3 ve 5.4), kuantizasyonun hangi noktada kırıldığını açıkça göstermektedir. 8 bit ve 4 bit PTQ'da modelin ağırlık dağılımı hâlâ yeterince ince temsil edilir. Bu nedenle kalite ya hiç düşmez (int8) ya da sınırlı ölçüde düşer (int4). Ternary düzeyde ise her satırın ağırlıkları yalnızca üç değere ({−s, 0, +s}) yuvarlanır. absmean ölçeği altında ağırlıkların yaklaşık üçte biri sıfıra düşer. Bu oran `A2_v16k_L30` için 0.3180, 16k temel model için 0.3181'dir. Geri kalan ağırlıkların göreli büyüklük bilgisi de kaybolur. Bu gürültü, eğitim olmadan geri alınamayacak kadar büyüktür. Sonuçta Hat A'da EM 0.0000'a düşer, Hat B'de bpb 5.58–7.07 aralığına çıkar.

QAT'ta ise FP32 gölge ağırlıklar, STE üzerinden gradyan almaya devam eder. Model hem ağırlık işaretlerini hem de int8 aktivasyon ölçeklemesine uyumunu yeniden düzenler. Bu sayede `ptq_bits.csv` ölçümlerinde şu iyileşmeler elde edilmiştir:

- Hat A'da EM 0.0000'dan v2 QAT ile 0.8689 / 0.3946'ya (test_draft / test_v3), v4 QAT ile 0.9563 / 0.8520'ye çıkmıştır.
- Hat B 8k × 24'te bpb, ilk QAT ile 7.0681'den 1.4467'ye, 1B tokenlık kademeli QAT ile 1.253621'e inmiştir.

QAT'ın optimizasyona duyarlı olduğu öğrenme oranı taramasında da görülmüştür. 200 adımlık kısa denemelerde lr = 5e-4 (0.4029 EM), hem 1e-4'ten (0.0825) hem 1e-3'ten (0.1068) hem de tensör başı ölçekten (0.3058) açıkça daha iyi sonuç vermiştir.

## 6.2 Sözlük ve Katman Ödünleşimleri

Mimari seçimdeki belirleyici kısıt, modelin 32 MiB PSRAM'e KV önbelleği ve ağ tamponlarıyla birlikte sığmasıdır (Tablo 5.8):

- 16k × 30 ternary dosya (35.103 MiB) 32 MiB'a hiç sığmaz. 16k × 24 (29.895 MiB) ağırlık olarak sığar, ancak seq_len = 128 KV önbelleği (4.5 MiB) eklenince toplam bütçeyi aşar.
- 8k × 24 (25.364 MiB) ve 16k × 20 (26.423 MiB), seq_len = 128 ile PSRAM'e sığan başlıca adaylardır.
- Seçim kümesi dev_v3'te v4 adayları arasında en yüksek EM final modele aittir (`QA4_v8k_L24_e16` 0.8150; `QA4_v16k_L24` 0.7700, Tablo 5.5). 8k × 24 ayrıca Wi-Fi/demo ağ tamponlarıyla birlikte PSRAM'e sığmaktadır; 16k × 24'ün dosyası (29.895 MiB) çalışma tamponlarıyla birlikte 32 MiB'a sığmaz (`ternary_size.csv`, satır 3). Bu nedenle 8k × 24 final kart modeli seçilmiştir. test_v3'te 16k × 24 biraz öndedir (0.8610'a karşı 0.8565), ancak seçimde test_v3 kullanılmamıştır.
- Demo yapılandırmasında marj dardır: yükleme betiğinin hesabına göre KV önbelleği, rezervler ve model düşüldükten sonra 667136 bayt (≈ 0.64 MiB) kalmaktadır (Bölüm 5.6). Daha büyük bir model veya daha uzun bağlam için yer yoktur.

Hat B'de katman sayısının ve sözlüğün azalması bpb'yi kademeli olarak artırır, aynı şekilli Hat A `.bin` dosyalarıyla ölçülen PC hızı ise yükselir: 16k × 30 için 55.07, 8k × 24 için 79.35, 8k × 20 için 87.14 tok/s (Tablo 5.7; tekrarlar arası sapma birkaç tok/s düzeyindedir).

## 6.3 Hat B: Uzun Kademeli QAT, Yalnız CE Ablasyonu ve Kalite Sınırları

**Uzun kademeli QAT'ın kazancı.** 8k × 24 mimarisinde 1B tokenlık kademeli QAT, ctx 1024 protokolünde bpb'yi eski QAT'a göre 1.446729'dan 1.253621'e düşürmüştür. Bu değer FP damıtma modeline (1.168405) oldukça yakındır. İlk QAT kuyruğunda altı mimarinin hepsinde FP'den ternary'ye geçiş belirgin bir kayıp yaratmıştır. Örneğin 16k × 30'da bpb 1.016088'den 1.340099'a, 8k × 20'de 1.250550'den 1.481030'a çıkmıştır. 1B kademeli koşu, bu kaybın büyük kısmının daha uzun ve kademeli eğitimle giderilebildiğini göstermektedir. Ancak bütçe (100M → 1B) ve kademeli geçiş aynı anda değiştiği için kazancın hangi etkenden geldiği ayrıştırılmamıştır.

**KD ile yalnız CE.** Aynı 16k × 24 mimaride ve aynı 100M token bütçesinde, öğretmensiz yalnız CE eğitimi her iki protokolde de KD'li eğitimden biraz daha iyi bpb vermiştir: ctx 2048'de 1.054176'ya karşı 1.070771, ctx 1024'te 1.080603'e karşı 1.096337. Bu sonuç, genel metin tarafında sabit α = 0.5 ve T = 2.0 ağırlıklandırmasının ve küçültülmüş sözlüğe yeniden normalize edilmiş yumuşak hedeflerin, sınırlı bütçede doğrudan CE yakınsamasını yavaşlatabildiğine işaret etmektedir. Genel metin sıkıştırmasında KD hiperparametrelerinin ayrıca ayarlanması gerekir. Bu ablasyon yalnızca Hat B'de yapılmıştır. Hat A için aynı sonuç çıkarılamaz.

**Kalite sınırları.** ctx 1024'teki 1.253621 bpb değerine rağmen, ternary temel modelin örnek çıktıları (`results/lineB_samples.txt`) belirgin sınırlar göstermektedir:

1. **Tekrar döngüleri:** Greedy çözümlemede model aynı cümleyi art arda tekrarlama eğilimindedir. Örnek çıktılar: *"The Roman Empire was a great power that had a great impact on the world."* ve *"The process of photosynthesis is called photosynthesis."*
2. **Olgusal hatalar:** 89681472 parametreli ve 1.58-bit gövdeli modelde ansiklopedik doğruluk zayıflamıştır. Örnek çıktılar: *"The capital of France is the capital of the United Kingdom."*, *"The largest planet in the solar system is the Sun."* ve *"Albert Einstein was born in 1890 in the United States."*
3. **Uzun bağlamda kötüleşme:** Yeni model ctx 2048 protokolünde 1.491683 bpb vermiştir; bu değer eski QAT'ın 1.453300 değerinden kötüdür. 1B kademeli QAT'ın sağladığı iyileşme ctx 1024 için gözlenmiştir. Eski QAT da seq_len = 1024 ile eğitildiğinden bu bozulmanın nedeni yalnızca eğitim bağlamı olamaz; token bütçesi ve kademeli geçişin etkisi ayrıştırılmamıştır.

Bu bulgular, 135M ölçeğinde ternary sıkıştırmanın açık uçlu uzun metin üretimi için uygun olmadığını göstermektedir. Buna karşılık Hat A gibi dar alanlı, kısa bağlamlı ve şemayla kısıtlanmış görevlerde çok daha güvenilir sonuç verir.

## 6.4 Uçtan Uca Süre: Model mi, Ağ mı?

Uçtan uca ölçüm (Tablo 5.12, Şekil 5.4), 14 seçilmiş komutun üçer tekrarından (n = 42) oluşur. Bileşen medyanları ayrı ayrı hesaplandığından toplanamaz, ancak büyüklükleri gecikmenin kaynağını gösterir: medyan toplam süre (Enter → sunucu alış) 10131.25 ms, model üretimi medyanı 10064.75 ms'dir (prefill 4115.75 ms, decode 6260.3 ms). Seri aktarım (29.0 ms) ve Wi-Fi üzerinden HTTP gidiş-dönüşü (255.9 ms) bunlara göre küçüktür. Toplam süre sunucunun isteği aldığı anda biter; kullanıcının yanıtı gördüğü süre `to_reply_ms` medyanıdır (10216.75 ms).

Dolayısıyla ESP32-P4 + ESP32-C6 yerel Wi-Fi mimarisi darboğaz değildir. Tepki süresini kısaltmanın yolu, cihaz üstü prefill ve decode hızını artırmaktır. Prefill medyanının toplam süre medyanının yaklaşık %40'ı büyüklüğünde olması dikkat çekicidir. llama2.c tabanlı motorda prefill de konum konum, her token için ayrı bir ileri geçişle yapılmaktadır. Sabit önek önbelleği yalnızca ortak şablonu atlar, komutun kendisi hâlâ token token işlenir. Prefill'in birden çok konumu birlikte işleyen toplu (batched) matris çarpımıyla hızlandırılması bu nedenle önemli bir iyileştirme fırsatıdır.

## 6.5 Kart–PC Eşleşmesi ve Deterministik Matematik

Gömülü cihazda doğruluğu güvence altına almak için kart çıktılarının PC referansıyla birebir eşleşmesi zorunlu bir doğrulama kapısı olarak kullanılmıştır. Bu kapı olmasaydı, Hat B'deki 6/12 eşleşme bir model hatası mı yoksa platform farkı mı, bunu ayırt etmek mümkün olmazdı.

Ayrışmanın olası nedeni ilginçtir. Ayrışma Hat A testlerinde (düz ve gramerli) görülmemiş, yalnızca Hat B'nin serbest metin testlerinde ortaya çıkmıştır. Olası mekanizma şudur: `libm` fonksiyonlarındaki 1 ULP'lik farklar, iki aday tokenın olasılıkları neredeyse eşit olduğunda argmax'ı değiştirebilir. Ayrışma anındaki logitler kaydedilmediğinden bu mekanizma doğrudan gösterilmemiştir. Ardından sonraki tüm tokenlar farklılaşır. Deterministik `llm_math.h` ile iki platform aynı IEEE işlem dizisini kullanmaya başlamıştır. Sonuçta Hat B'de 12/12, Hat A'da 40/40 eşleşme elde edilmiştir.

İki bağımsız kod denetiminden sonra yapılan düzeltmeler (`double` işlemlerinin IEEE `libgcc`'ye yönlendirilmesi, `STRICT_FP` zorlaması, `-ffp-contract=off` koruması ve UB korumaları) bu determinizmin yanlışlıkla bozulmasını önler. Düzeltmelerden önce ve sonra yapılan PC eşleşme testlerinin hepsi özdeş çıkmıştır (Tablo 5.9). Kart yeniden koşusunda da 40/40 eşleşme alınmıştır.

## 6.6 MQTT Yerine HTTP Seçimi

Başlangıç planında MQTT düşünülmüş, ancak uygulamada HTTP (`POST /api/command`) tercih edilmiştir. Bunun üç nedeni vardır:

1. **İstek–yanıt semantiği:** Kullanıcı bir komut verdiğinde yalnızca durum değişmez, sunucudan bir geri bildirim de gelmesi gerekir. Bu geri bildirim bir eksik slot sorusu veya onay cevabı olabilir (`{"ok":true,"reply":"..."}`). HTTP POST bu cevabı tek gidiş-dönüşte doğal olarak döndürür.
2. **Altyapı sadeliği:** MQTT ayrı bir broker kurulumu gerektirir. Standart Python kütüphanesiyle yazılan `ThreadingHTTPServer` ise hiçbir dış bağımlılık olmadan hem kartın POST isteklerini hem de tarayıcı istemcisini (`GET /` ve SSE) tek süreçten yönetir.
3. **Gömülü istemci maliyeti:** ESP-IDF'teki `esp_http_client`, kısa gövdeli tek seferlik JSON gönderimi için hafif ve kararlıdır. Kalıcı MQTT bağlantısı ve keepalive yükü gerekmez.

## 6.7 Benzer Çalışmayla Karşılaştırma: PFor

Aynı çip ailesinde çalışan açık kaynaklı PFor [18] ile karşılaştırma Tablo 6.2'de verilmiştir. PFor değerleri projenin kendi deposundan (`README.md`, kaynak dosyalar, v1.0.1 sürümü), bu tezin değerleri `results/*.csv` dosyalarından alınmıştır. Ayrıntılı karşılaştırma proje deposunda `docs/pfor_comparison.md` dosyasındadır.

**Tablo 6.2.** PFor ile bu tezin karşılaştırılması.

| Özellik | PFor (v1.0.1) | Bu tez, Hat A (`QA4_v8k_L24_e16`) | Bu tez, Hat B (`QB_v8k_L24_1B_ramp`) |
|---|---|---|---|
| Yaklaşım | Sıfırdan eğitim (PLE-MoE-W1.58A8) | Hazır model sıkıştırma | Hazır model sıkıştırma |
| Toplam parametre | 180920432 | 89681472 | 89681472 |
| Mimari | Seyrek: 29 uzman/katman, Top-1; 12 katman, gizli 192 | Yoğun; 24 katman, gizli 576 | Yoğun; 24 katman, gizli 576 |
| Sözlük / kart bağlamı | 32768 / 1024 | 8192 / 128 | 8192 / 128 |
| Model dosyası | 41972973 bayt | 26595840 bayt (25.364 MiB) | 26595840 bayt |
| Kart, çip, saat | WT9932P4-Tiny, v1.3, 360 MHz, 16 MB flash | Waveshare ESP32-P4-WIFI6, v3.2, 400 MHz, 32 MB flash | aynı |
| Kart hızı | ~9 tok/s (protokol belirtilmemiş) | 2.878 tok/s (gramerli 20 koşu medyanı; gramersiz 2.890); `LLM_BENCH` 2.879 | 2.891 tok/s (12 koşu medyanı, 2026-12-18; ilk koşuda 2.904); `LLM_BENCH` 3.006 |
| Görev doğruluğu | Bildirilmemiş (nitel: çoğu zaman anlamsız) | test_v3 (gramerli) EM 0.8520; test_draft EM 0.9612 | Uygulanamaz |
| WikiText-2 bpb | Bildirilmemiş | ölçülmedi | 1.253621 (ctx 1024 / stride 512) |
| Kart ↔ PC doğrulama | Bildirilmemiş | 40/40; PC host ↔ `runt` 80/80 + 80/80 | 12/12; PC host ↔ `runt` 120/120 + 120/120 |
| Uçtan uca demo | Bildirilmemiş | medyan 10131.25 ms; 42/42 doğru | Uygulanamaz |

*Kaynak:* PFor sütunu [18]; bu tezin sütunları `esp_compare.csv`, `esp_bench.csv`, `ternary_size.csv`, `lineB_bpb_ctx1024.csv`, `e2e_latency.csv`, `v4_colab/lineA_v4_task_eval_v4.csv`, `esp_ternary_pc_check.csv`, `esp_lineB_pc_check.csv`.

Karşılaştırmayı adil okumak için dört uyarı gereklidir:

1. **Ölçüm protokolü:** PFor'un ~9 tok/s değerinin hangi koşullarda ölçüldüğü belgelenmemiştir: istem uzunluğu, KV önbelleği doluluğu, ön-doldurmanın dahil olup olmadığı, greedy veya örnekleme ve tekrar sayısı. Bu tezin değerleri greedy çözümleme ve medyan koşulardır.
2. **Görev ve kalite:** PFor genel sohbet ve sabit araç istemli ajan hedefler ve nicel kalite sonucu vermez. Hat A ise dar alanlı bir komut → JSON görevidir. Genel metin açısından PFor'a daha yakın karşılık Hat B'dir.
3. **Donanım:** PFor v1.3 çip, 360 MHz ve 16 MB flash kullanır. Bu tezde v3.2 çip, 400 MHz ve 32 MB flash kullanılmıştır. Saat farkı bu tezin lehinedir. Bağlam uzunlukları da farklıdır (1024'e karşı 128).
4. **Eğitim maliyeti karşılaştırılamaz:** PFor yaklaşık 12B token ile sıfırdan eğitilmiştir. Bu tez ise 2T token görmüş hazır SmolLM2-135M'den başlar [15]. Hat A için raporlanan 18209082 token / 3336.7 s yalnızca final QAT aşamasının maliyetidir.

**Hız farkının olası nedeni (nitel yorum).** PFor, toplam parametrede bu tezdeki modelin iki katından fazla olmasına rağmen yaklaşık üç kat hız bildirmektedir. Olası başlıca açıklama, token başına okunan ağırlık miktarıdır. PFor'da Top-1 yönlendirme nedeniyle her katmanda token başına tek uzman çalışır ve gizli boyut küçüktür (192'ye karşı 576). Bu tezdeki yoğun modelde ise her token için 21731328 baytlık gövdenin ve 4751360 baytlık int8 sınıflandırıcının tamamı PSRAM'den okunur. Çip saati bu tezin lehine olduğundan farkın mimari ve bellek trafiğinden geldiği düşünülmektedir. Ancak bu bir hipotezdir: profilleme veya ablasyon yapılmamış, PFor kendi kartımızda ölçülmemiştir.

# 7. SONUÇ VE ÖNERİLER

## 7.1 Sonuçlar

Bu tezde, FP16 biçimde 256.634 MiB olan SmolLM2-135M-Instruct modeli şu adımlarla 25.364 MiB'a indirilmiştir: sözlük küçültme (49152 → 8192), Block Influence ile katman budama (30 → 24), sözlüğe göre yeniden normalize edilmiş bilgi damıtma ve ternary QAT (2 bit/trit gövde + int8 gömme). Model, 32 MiB PSRAM'li ESP32-P4 kartında internet bağlantısı olmadan çalıştırılmıştır. Başlıca sonuçlar şunlardır:

1. **Görev doğruluğu (Hat A).** v4 verisi ve 16 epoch'luk QAT ile eğitilen `QA4_v8k_L24_e16` modeli (en fazla 16 epoch, erken durdurma, en iyi adım 7705), held-out test_v3 kümesinde HF değerlendirmesinde 0.8565 EM almıştır (intent doğruluğu 0.9641, slot F1 0.9129). Kartta çalışan int8 gömmeli `.bin`, kartla birebir aynı çıktıyı veren PC C motorunda gramerli kipte 0.8520 EM almıştır (`c_task_eval.csv`). Aynı veriyle standart epoch bütçesinde eğitilen `QA4_v8k_L24` 0.8251 EM'de kalmıştır. v2'den v4'e geçişteki sıçramada verinin önemli bir etken olduğuna işaret eden bulgular vardır; ancak öğretmen, seçim ölçütü ve eğitim süresi de değiştiği için bu bir hipotezdir (Bölüm 7.2).
2. **Şemaya uygunluk.** Bayt DFA tabanlı kısıtlı çözümleme ile final modelde değerlendirilen kümelerin tamamında schema_valid = 1.0000 ölçülmüştür. DFA geçerli önek sağlar; çıktının tamamlanması uzunluk sınırına bağlıdır (Bölüm 5.4).
3. **PTQ yerine QAT.** İncelenen absmean tabanlı eğitimsiz ternary PTQ yapılandırmaları her iki hatta modeli çökertmiştir (Hat A'da EM 0.0000, Hat B'de bpb 5.58–7.07). QAT ise kaliteyi büyük ölçüde geri kazandırmıştır.
4. **Genel dil modelleme (Hat B).** 1B tokenlık kademeli ternary QAT ile 8k × 24 modeli ctx 1024 protokolünde 1.253621 bpb'ye ulaşmıştır. Orijinal model 0.915076, FP damıtma modeli 1.168405 bpb almıştır. Ancak ctx 2048'de 1.491683 bpb vermiş ve eski QAT'tan (1.453300) kötü kalmıştır; iki model de seq_len = 1024 ile eğitildiğinden nedeni ayrıştırılmamıştır.
5. **Kart üzerinde doğru ve ölçülmüş çalışma.** PIE SIMD, iki çekirdek, sabit önek KV önbelleği ve deterministik `llm_math.h` ile kart PC referansıyla Hat A'da 40/40, Hat B'de 12/12 birebir eşleşmiştir. Hız Hat A'da gramerli kipte 2.878, gramersiz kipte 2.890 tok/s (20'şer koşu medyanı), Hat B'de 2.891 tok/s'dir (12 koşu medyanı).
6. **Uçtan uca demo.** Wi-Fi, HTTP ve Three.js 3B akıllı ev demosunda seçilmiş 14 komutun üçer tekrarında (42 deneme) 42 altın JSON eşleşmesi alınmış, sunucu tüm istekleri hatasız ayrıştırıp işlemiştir. Medyan toplam süre 10131.25 ms, model üretimi medyanı 10064.75 ms, HTTP gidiş-dönüşü medyanı 255.9 ms'dir (medyanlar ayrı hesaplanmıştır).

Sonuç olarak, 135M ölçeğindeki bir dil modeli, uygun sıkıştırma ve dikkatli bir çıkarım motoru ile bir mikrodenetleyicide dar alanlı ve şema kısıtlı bir görevi güvenilir biçimde yerine getirebilmektedir. Açık uçlu genel metin üretimi için ise bu ölçek ve sıkıştırma düzeyi yetersiz kalmaktadır.

## 7.2 Sınırlılıklar

- **Hız ve gecikme.** Yaklaşık 2.9 tok/s hız, uçtan uca medyan 10131.25 ms gecikmeye karşılık gelir. Bu süre, gerçek zamanlı sesli bir asistan için uzundur.
- **Bağlam uzunluğu.** PSRAM'in büyük kısmı model ağırlıklarıyla dolduğu için seq_len = 128 sınırı konmuştur. Bu değer tek komut için yeterlidir, ancak çok turlu sohbet için yetersizdir. Demo yapılandırmasında hesaplanan yükleme marjı yalnızca ≈ 0.64 MiB'tır (667136 bayt).
- **v2 → v4 sıçramasının ayrıştırılması.** test_v3 EM, `QA_v8k_L24`'teki 0.3946'dan `QA4_v8k_L24_e16`'daki 0.8565'e yükselmiştir. Aynı aşamada yalnızca veri zinciri değiştiğinde SFT öğrencisi 0.7489'dan 0.9058'e, damıtma öğrencisi 0.6009'dan 0.9148'e çıkmıştır. Bu, verinin önemli bir etken olduğuna işaret eder. Ancak v4 damıtmasında veri ve öğretmen birlikte değişmiştir. v4 öğretmeni 0.9327, v2 öğretmeni 0.8296 EM almıştır. (v4 veri + v2 öğretmen) veya (v2 veri + v4 öğretmen) kontrol koşusu yapılmadığından öğretmenin ayrı katkısı ölçülememiştir. SFT'de en iyi checkpoint seçim ölçütü de değişmiştir (v4'te dev_v3 EM). 16 epoch'luk uzatma ayrı bir etkendir (0.8251 → 0.8565).
- **Görülmemiş serbest metin.** `text` ve `label` gibi serbest metin alanlarında eğitimde hiç görülmemiş kelimelerin kopyalanması hâlâ en zor alt kümedir.
- **test_v3'ün görünürlüğü.** Kontrol noktası seçimi dev_v3 ile yapılmıştır. Ancak v2 modelinin test_v3 hata analizi v4 veri tasarımına geri bildirim vermiş, ara adayların test_v3 sonuçları da raporlanmıştır. test_v3 bu nedenle yöntem geliştirmede görülmüş bir değerlendirme kümesidir; bağımsız genelleme iddiası için yeni ve dondurulmuş bir test kümesi gerekir. Görülmemiş serbest metin alt kümesinin hata analizi yalnızca v2 modelleri için yapılmıştır; final v4 modelinde yeniden ölçülmemiştir.
- **Ölçüm kayıtları.** İki FP32 değerlendirme yolu arasındaki tek örneklik farkın nedeni doğrulanmamıştır. Denetim dönemi kart koşusunun hangi donanım yazılımı derlemesiyle yapıldığı kayıtlı değildir. Colab GPU adları ölçüm CSV'lerinde değil, yalnızca proje notlarında yer almaktadır. Ayrıntılar Ek D'dedir.
- **Hız ölçümlerinin kapsamı.** PC ve kart hızları yalnız `.bin` olarak dışa aktarılmış modeller için ölçülmüştür; diğer satırlarda "ölçülmedi" yazılmıştır. Kart hızı EOS'ta duran üretimde ölçüldüğü için üretim uzunluğuna bağlıdır; PC hızında aynı dosyanın tekrarları arasında birkaç tok/s sapma vardır.
- **Kapsam dışı bırakılanlar.** Aynı veriyle eğitilmiş, dil modeli olmayan bir niyet/slot sınıflandırıcısı karşılaştırma tabanı olarak denenmemiştir. Sözlük, budama, damıtma ve QAT adımlarının ayrı ayrı katkısını ölçen kontrollü ablasyonlar v4 zincirinde yapılmamıştır. Farklı tohumlarla tekrarlı eğitim koşuları ve güven aralıkları raporlanmamıştır.
- **Benzer çalışmalarla karşılaştırma.** PFor ile görev, mimari, çip revizyonu ve ölçüm protokolü farklı olduğundan doğrudan sıralama yapılamaz.

## 7.3 Gelecek Çalışmalar

1. **Uzun bağlamlı kademeli QAT.** ctx 2048'deki bozulmayı gidermek için seq_len = 2048 ile uzun kademeli QAT eğitimi yapılmalı, kademeli QAT diğer Hat B adaylarına da uygulanmalıdır.
2. **Hız optimizasyonu.** PIE SIMD çekirdeği ve bellek erişim düzeni iyileştirilmeli, prefill toplu işlenmelidir. Böylece uçtan uca `gen_ms` süresi kısaltılabilir.
3. **Kontrollü ablasyonlar.** Veri ile öğretmenin etkisini ayırmak için (v4 veri + v2 öğretmen) ve (v2 veri + v4 öğretmen) koşuları yapılmalıdır. Hat A'da KD ile yalnız CE karşılaştırılmalıdır.
4. **Sesli arayüz.** Cihaz üstü uyandırma kelimesi (ESP-SR WakeNet) ile yerel mikrofon ve hoparlör üzerinden ASR ve TTS entegrasyonu yapılmalıdır.

# KAYNAKLAR

[1] Wang, H., Ma, S., Dong, L., Huang, S., Wang, H., Ma, L., Yang, F., Wang, R., Wu, Y., & Wei, F. (2023). BitNet: Scaling 1-bit Transformers for Large Language Models. arXiv:2310.11453. https://arxiv.org/abs/2310.11453

[2] Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. arXiv:2402.17764. https://arxiv.org/abs/2402.17764

[3] Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation. arXiv:1308.3432. https://arxiv.org/abs/1308.3432

[4] Wei, J., Cao, S., Cao, T., Ma, L., Wang, L., Zhang, Y., & Yang, M. (2025). T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge. Proceedings of the Twentieth European Conference on Computer Systems (EuroSys '25). DOI: 10.1145/3689031.3696099 (ilk sürüm: arXiv:2407.00088, 2024).

[5] Karpathy, A. (2023). llama2.c: Inference Llama 2 in one file of pure C [Yazılım deposu]. GitHub. https://github.com/karpathy/llama2.c

[6] Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. NIPS 2014 Deep Learning Workshop. arXiv:1503.02531. https://arxiv.org/abs/1503.02531

[7] Men, X., Xu, M., Zhang, Q., Yuan, Q., Wang, B., Lin, H., Lu, Y., Han, X., & Chen, W. (2025). ShortGPT: Layers in Large Language Models are More Redundant Than You Expect. Findings of the Association for Computational Linguistics: ACL 2025, 20192–20204. https://aclanthology.org/2025.findings-acl.1035/

[8] Abdaoui, A., Pradel, C., & Sigel, G. (2020). Load What You Need: Smaller Versions of Multilingual BERT. Proceedings of SustaiNLP: Workshop on Simple and Efficient Natural Language Processing, 119–123. https://aclanthology.org/2020.sustainlp-1.16/

[9] Yang, Z., Cui, Y., & Chen, Z. (2022). TextPruner: A Model Pruning Toolkit for Pre-Trained Language Models. Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics: System Demonstrations, 35–43. https://aclanthology.org/2022.acl-demo.4/

[10] Ushio, A., Zhou, Y., & Camacho-Collados, J. (2023). Efficient Multilingual Language Model Compression through Vocabulary Trimming. Findings of the Association for Computational Linguistics: EMNLP 2023, 14725–14739. https://aclanthology.org/2023.findings-emnlp.981/

[11] Cognetta, M., Hiraoka, T., Sennrich, R., Pinter, Y., & Okazaki, N. (2024). An Analysis of BPE Vocabulary Trimming in Neural Machine Translation. Proceedings of the Fifth Workshop on Insights from Negative Results in NLP, 48–50. https://aclanthology.org/2024.insights-1.7/

[12] Willard, B. T., & Louf, R. (2023). Efficient Guided Generation for Large Language Models. arXiv:2307.09702. https://arxiv.org/abs/2307.09702

[13] Geng, S., Josifoski, M., Peyrard, M., & West, R. (2023). Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 10932–10952. https://aclanthology.org/2023.emnlp-main.674/

[14] Gerganov, G., & ggml-org katkıcıları (2023). llama.cpp: GBNF (GGML BNF) Grammars [Yazılım belgesi]. GitHub. https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md

[15] Ben Allal, L., Lozhkov, A., Bakouch, E., Martín Blázquez, G., Penedo, G., Tunstall, L., Marafioti, A., Kydlíček, H., Piqueres Lajarín, A., Srivastav, V., Lochner, J., Fahlgren, C., Nguyen, X.-S., Fourrier, C., Burtenshaw, B., Larcher, H., Zhao, H., Zakka, C., Morlon, M., Raffel, C., von Werra, L., & Wolf, T. (2025). SmolLM2: When Smol Goes Big — Data-Centric Training of a Fully Open Small Language Model. Second Conference on Language Modeling (COLM 2025), spotlight. arXiv:2502.02737. https://arxiv.org/abs/2502.02737

[16] Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer Sentinel Mixture Models. International Conference on Learning Representations (ICLR 2017). arXiv:1609.07843. https://arxiv.org/abs/1609.07843

[17] Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). The Pile: An 800GB Dataset of Diverse Text for Language Modeling. arXiv:2101.00027. https://arxiv.org/abs/2101.00027

[18] cyfrit [GitHub kullanıcı adı] (2026). PFor: Offline 180.9M-parameter LLM and Agent inference on ESP32-P4 (Sürüm v1.0.1, 5 Ağustos 2026) [Yazılım deposu, MIT Lisansı]. GitHub. https://github.com/cyfrit/p-for-llm (Erişim tarihi: 3 Aralık 2026)

# EKLER

## Ek A. Sayıların Veri Kaynakları

Bu tezdeki her sayısal değer, proje deposundaki ölçüm betiklerinin `results/` klasörüne yazdığı CSV dosyalarından alınmıştır. Aşağıda değerler bölüm sırasıyla kaynak dosya ve satırlarıyla listelenmiştir. Tablo altlarında verilen kaynaklar burada tekrarlanmamıştır. Satır numaraları başlık satırı 1 olacak şekilde sayılmıştır.

**Bölüm 1 ve Özet**

- 32 MiB PSRAM (33554432 bayt), 32 MiB flash, TMAC tablosu 196608 bayt: `esp_mem_budget.csv`, satır 9.
- SmolLM2-135M: 49152 sözlük, 30 katman, 134515008 parametre: `baseline.csv`, satır 2 ve 5. FP16 boyut 256.634 MiB, gömme 56623104 bayt: `memory_budget.csv`, satır 2.
- 25.364 MiB: `ternary_size.csv`, satır 6.

**Bölüm 3**

- Öğretmen 361821120 parametre: `baseline.csv`, satır 3. Hat B öğretmen yapılandırması: `env_info.csv`, satır 15–16.
- 9 niyet: `data_stats.csv`, satır 15–31. v1 sayıları: `data_stats.csv`, satır 2–6. v2 sayıları: `data_stats_v2.csv`, satır 8–10. v2 sözlük genişlikleri: `v4_colab/data_stats_v4.csv`, satır 109–113. v4: aynı dosya, satır 3, 8, 10–11, 74–89, 117–122.
- test_draft n = 206: `task_eval.csv`, satır 4 ve 7. dev_v3 n = 200: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 2. test_v3 n = 223: `task_eval.csv`, satır 68.
- Sızıntı özeti (exact_dups = 0; g5 > 0.8 = 0; tok > 0.8 = 0): `testset_v3_leakage.csv`, satır 225. v4 sızıntı filtresi (629 / 28 / 9 / 6): `v4_colab/data_stats_v4.csv`, satır 12, 34–36.
- Sözlük küçültme: token eşleşmeleri, tpb artışları, parametre sayıları, zorunlu tokenlar ve logit farkı 0.0: `vocab.csv`, satır 2–11. Gerçek int8 gömme boyutları: `ternary_size.csv`, satır 2–7 (`vocab.csv`'deki 9.031 / 4.516 MiB değerleri FP16 ölçek varsayımıyla hesaplanmış ön tahminlerdir).
- BI kalibrasyonu ve seçilen katmanlar: `bi_scores.csv`, satır 2–31 (Hat A) ve 32–61 (Hat B); `pruning.csv`, satır 3 ve 9; son katman stratejisi satır 6–7.
- Hat B ilk QAT kuyruğu, her biri 100007936 token: `qat_queue.csv`, satır 8–13.
- Önek 14 token: `esp_expected_pc_check.csv`, satır 82.
- Flash/PSRAM yerleşimi (14614528 bayt mmap penceresi, 26595840 bayt model, KV 4718592 bayt, çalışma durumu 258944 bayt): `esp_mem_budget.csv`, satır 9.
- 6/12 ilk eşleşme: `esp_compare.csv`, satır 122–133. `b985e8e` sonrası 12/12 ve 40/40: satır 134–185.
- DFA 1970 durum, 175.4 KiB: `constrained_timing.csv`, satır 6; `v4_colab/constrained_timing_v4.csv`, satır 2.

**Bölüm 4**

- Donanım: `env_info.csv`, satır 2–14; CPU: `ternary_c_speed.csv`, satır 2.
- Token sayıları (303268 / 334717 / 370693): `lineB_bpb_ctx1024.csv`, satır 3–7.
- Çekirdek testi 130 durum: `ternary_kernel_test.csv`.

**Bölüm 5**

- SFT öncesi (0.0049 json_valid): `task_eval.csv`, satır 7. v2 SFT: satır 25 ve 68. v4 SFT ve öğretmen: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 17, 19, 23.
- Sözlük küçültme sonrası EM: `task_eval.csv`, satır 31 ve 33. Budama (0.4612, L20 0.0340): satır 42 ve 44. Damıtma `A2_v8k_L24`: satır 38. `A4_v8k_L24`: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 29 ve 32.
- 16k × 30 PTQ çöküşü (answer_ce 0.0148 → 16.4128–18.7741): `qat.csv`, satır 2–6.
- v2 QAT: `task_eval.csv`, satır 58 ve 92. Görülmemiş değerler 2/90: `error_analysis_v3.csv`, satır 45 ve 67.
- Final model seçimi dev_v3 EM 0.8150: `v4_colab/lineA_v4_qat_queue_v4.csv`, satır 7. Colab değerlendirmesi ve gramer: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 90–93.
- Hat B ctx 2048: `baseline.csv`, satır 5, 14, 15; `pruning_bpb.csv`, satır 9–11; `distill_bpb.csv`, satır 2–8; `distill_queue.csv`, satır 8–14 (100007936 token); `qat_bpb.csv`, satır 5 ve 8. 16k temel ternary PTQ 7.4399: `qat.csv`, satır 8.
- Bellek bütçesi (30.244 MiB, boş ve rezerv baytlar, `load_ok`): `esp_mem_budget.csv`, satır 9 ve 15. Grup-128 FP16 model: satır 34 ve 40. Dosya bileşenleri: `ternary_size.csv`, satır 6.
- Kart hızları: `esp_compare.csv`, satır 2–41 (TMAC), 42–81 (+önek), 82–121 (PIE), 134–145 (Hat B), 146–185 (Hat A v4), 186–225 ve 226–265 (2026-12-03), 266–305 (v2 Hat A, 2026-12-18), 306–317 (Hat B 1B, 2026-12-18), 318–329 (Hat B eski 100M, 2026-12-18), 330–369 (Hat A final, 2026-12-18; ana tablo her `.bin` için en yeni tam eşleşen koşuyu kullanır). Koşu → model eşlemesi: `results/esp_run_models.csv`.
- PC eşleşme testleri: `esp_ternary_pc_check.csv`, satır 2002–2081 ve 2082–2161; `esp_lineB_pc_check.csv`, satır 242–361 ve 362–481; `esp_interactive_pc_check.csv`, satır 32010–40011 ve 40012–48013. Önceki tekil kontroller: `esp_ternary_pc_check_prefix.csv` (2026-11-26T17:45:20), `esp_ternary_pc_check_v4model.csv` (2026-11-27T00:18:44), `esp_expected_pc_check.csv` (2026-11-27T00:27:01).
- PC hızları: `ternary_c_speed.csv`, satır 3, 5, 6, 8.
- Duman testi 60/60: `demo_smoke.csv`, satır 50–109.

**Bölüm 6**

- Sıfıra düşen ağırlık oranı (0.3180 / 0.3181): `qat.csv`, satır 3 ve 8.
- Öğrenme oranı taraması: `qat_lr_probe.csv`, satır 2–5.
- 1B QAT eğitim ayarları (seq_len 1024, 2000 kademeli adım, en iyi adım 30518): `hparams_final.csv`, satır 3.
- Örnek çıktılar: `lineB_samples.txt`.
- PFor karşılaştırmasındaki final QAT maliyeti (18209082 token, 3336.7 s): `v4_colab/lineA_v4_qat_queue_v4.csv`, satır 7; `hparams_final.csv`, satır 2.

**Bölüm 7**

- v2 → v4 karşılaştırması: `task_eval.csv`, satır 68 ve 80; `v4_colab/lineA_v4_task_eval_v4.csv`, satır 17, 29, 60, 90.


## Ek B. Ana Karşılaştırma Tablolarının Tam Hâli

Bu ekteki tablolar `eval/main_table.py` tarafından `results/*.csv` dosyalarından üretilen `results/main_table_{A,B,B_sub}.csv` dosyalarından betikle aktarılmıştır (elle hücre yazılmamıştır). Her hücrenin kaynağı `results/main_table.md` dipnotlarındadır. Bölüm 5'teki Tablo 5.1, 5.2 ve 5.7 bu tabloların özet görünümleridir.

### B.1 Hat A tam tablosu

**Tablo B.1.** Hat A: komut → JSON ana karşılaştırma (tam).

| # | aşama | model/yol | veri | vocab | katman | parametre | format | boyut_MiB | draft_json_valid | draft_EM | draft_intent | draft_slot_f1 | v3_EM | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal (SFT öncesi) | SmolLM2-135M-Instruct | - | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 0.0049 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 2 | 2 SFT 135M | checkpoints/sft/smol135_v2 | v2 | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9223 | 0.9854 | 0.9623 | 0.7489 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | 2 SFT 135M | sft/smol135_v4 | v4 | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9612 | 1.0000 | 0.9760 | 0.9058 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | 2 SFT öğretmen 360M | checkpoints/sft/smol360_v2 (SmolLM2-360M-Instruct) | v2 | 49152 | 32 | 361821120 | bf16 ölçüm | ölçülmedi | 1.0000 | 0.9223 | 0.9854 | 0.9576 | 0.8296 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | 2 SFT öğretmen 360M | sft/smol360_v4 (SmolLM2-360M-Instruct) | v4 | 49152 | 32 | 361821120 | bf16 ölçüm | ölçülmedi | 1.0000 | 0.9417 | 1.0000 | 0.9660 | 0.9327 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | 3 vocab küçültme | checkpoints/vocab16384/smol135_v2 | v2 | 16384 | 30 | 115640640 | bf16 ölçüm / fp16 boyut | 220.6 | 1.0000 | 0.9223 | 0.9854 | 0.9640 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | 3 vocab küçültme | checkpoints/vocab8192/smol135_v2 | v2 | 8192 | 30 | 110922048 | bf16 ölçüm / fp16 boyut | 211.6 | 1.0000 | 0.9126 | 0.9806 | 0.9538 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | 4 budama (distillation yok) | checkpoints/pruned/v8192_smol135v2_L24 | v2 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 0.9709 | 0.4612 | 0.9223 | 0.6104 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | 5 distillation | checkpoints/distill/A2_v8k_L24 | v2 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9126 | 0.9757 | 0.9448 | 0.6009 | ölçülmedi | sığmaz | uygulanamaz |
| 10 | 5 distillation | distill/A4_v8k_L24 | v4 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9709 | 1.0000 | 0.9829 | 0.9148 | ölçülmedi | sığmaz | uygulanamaz |
| 11 | 6 PTQ ternary (eğitimsiz) | distill/A2_v16k_L30 -> ptq_A2_v16k_L30_row_t2.bin | v2 | 16384 | 30 | 115640640 | ternary t2 (satır ölçek) + int8 aktivasyon, ölçüm fp32 | 35.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | 54.40 | sığmaz | uygulanamaz |
| 12 | 6 PTQ int8_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 85.9 | 1.0000 | 0.9223 | 0.9806 | 0.9501 | 0.5964 | ölçülmedi | sığmaz | uygulanamaz |
| 13 | 6 PTQ int4_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.0000 | 0.9029 | 0.9709 | 0.9432 | 0.5022 | ölçülmedi | sığmaz | uygulanamaz |
| 14 | 6 PTQ int4_g64 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.0000 | 0.9029 | 0.9757 | 0.9468 | 0.5605 | ölçülmedi | sığmaz | uygulanamaz |
| 15 | 6 PTQ t_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 38.83 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 16 | 6 PTQ t_row_a8 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 38.83 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 17 | 7 ternary QAT | checkpoints/qat/QA_v8k_L24 | v2 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.8689 | 0.9660 | 0.9107 | 0.3946 | 79.35 | 2.887 | 20/20 |
| 18 | 7 ternary QAT | qat/QA4_v8k_L24 | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.9466 | 0.9903 | 0.9677 | 0.8251 | ölçülmedi | ölçülmedi | ölçülmedi |
| 19 | 7 ternary QAT | qat/QA4_v8k_L24_e16 (FINAL) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.9515 | 0.9951 | 0.9694 | 0.8565 | 77.40 | kart satırında | kart satırında |
| 20 | 8 kısıtlı çözümleme (gramer) | qat/QA4_v8k_L24_e16 + grammar_v2 | v4 | 8192 | 24 | 89681472 | ternary t2 + gramer maskesi, ölçüm fp32 | 25.36 | 1.0000 | 0.9612 | 0.9951 | 0.9744 | 0.8520 | 77.40 | kart satırında | kart satırında |
| 21 | 9 ESP32-P4 kartı (gramerli) | QA4_v8k_L24_e16_t2.bin + grammar_v2 (kartta) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb + gramer, kart; kalite: PC C motoru runt.exe (fp32 hesap) | 25.36 | 1.0000 | 0.9563 | 0.9951 | 0.9710 | 0.8520 | 77.40 | 2.878 | 20/20 |
| 22 | 9 ESP32-P4 kartı (gramersiz) | QA4_v8k_L24_e16_t2.bin (kartta) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, kart; kalite: PC C motoru runt.exe (fp32 hesap) | 25.36 | 1.0000 | 0.9515 | 0.9951 | 0.9694 | 0.8520 | 77.40 | 2.890 | 20/20 |

*Kaynak:* `results/main_table.md`, `results/main_table_A.csv`.

**Ölçüm notları (Tablo B.1).**

- **`dtype` ayrımı ve çift ölçüm:** Satır 1–10 (orijinal/SFT/vocab/budama/distill) `results/task_eval.csv` ve `results/v4_colab/lineA_v4_task_eval_v4.csv`'de **`dtype=bf16`** ile; satır 11–20 (PTQ, QAT ve gramer) ise **`dtype=fp32`** ile ölçülmüştür. Aynı model farklı `dtype` ile küçük farklılık gösterebilmektedir: örneğin `A2_v8k_L24` modeli `task_eval.csv`'de `bf16` ile `test_draft` EM `0.9126` (satır 38) ve `test_v3` EM `0.6009` (satır 80) verirken, `results/ptq_bits.csv`'de `fp32` ile `test_draft` EM `0.9175` (satır 2) ve `test_v3` EM `0.5964` (satır 3) vermektedir.
- **Kalite = HF (`fp32` gömme) vs kart (`int8` gömme):** QAT ve gramer satırlarının kalite metrikleri HF üzerinde `fp32` gömmeyle ölçülmüştür (QAT'te gömme fakequant edilmemektedir). Dışa aktarılan `.bin` ve kart ise `int8` gömme kullanır. Bu nedenle iki kart satırının kalitesi HF'den değil, aynı `.bin`'in PC C motorundaki ölçümünden alınmıştır (`results/c_task_eval.csv`); HF↔C farkı ayrıca `results/ternary_c_check_A_new.csv` dosyasındadır.

**Hücre kaynakları (Tablo B.1).** Her hücrenin kaynağı (CSV dosyası ve satır etiketi) `results/main_table_A.csv` `kaynak` sütununda ve `results/main_table.md` dipnotlarındadır.

### B.2 Hat B tam tablosu

**Tablo B.2.** Hat B: genel metin ana karşılaştırma (tam).

| # | aşama | model/yol | vocab | katman | parametre | format | boyut_MiB | bpb_ctx1024 | bpb_ctx2048 | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal base | HuggingFaceTB/SmolLM2-135M | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 0.9151 | 0.8906 | ölçülmedi | sığmaz | uygulanamaz |
| 2 | 2 vocab küçültme | checkpoints/vocab16384/base135 | 16384 | 30 | 115640640 | fp32 ölçüm / fp16 boyut | 220.6 | ölçülmedi | 1.0619 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | 2 vocab küçültme | checkpoints/vocab8192/base135 | 8192 | 30 | 110922048 | fp32 ölçüm / fp16 boyut | 211.6 | ölçülmedi | 1.2581 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | 3 budama (distillation yok) | checkpoints/pruned/base135 L24 (49k vocab) | 49152 | 24 | 113274432 | fp32 ölçüm / fp16 boyut | 216.1 | ölçülmedi | 1.3183 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | 4 distillation | checkpoints/distill/B_v8k_L24 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 1.1684 | 1.1393 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | 4b PTQ int8_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 85.9 | 1.1682 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | 4b PTQ int4_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.4794 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | 4b PTQ int4_g64 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.2850 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | 4b PTQ t_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 38.83 | 6.9497 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 10 | 4b PTQ t_row_a8 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 38.83 | 7.0681 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 11 | 4b PTQ int8_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 110.7 | 1.0164 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 12 | 4b PTQ int4_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 62.1 | 1.2903 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 13 | 4b PTQ int4_g64 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 62.1 | 1.1255 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 14 | 4b PTQ t_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 62.04 | 5.5828 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 15 | 4b PTQ t_row_a8 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 62.04 | 5.6158 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 16 | 5 ternary QAT (eski, 100M token) | checkpoints/qat/QB_v8k_L24 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.4467 | 1.4533 | 78.85 | 2.895 | 12/12 |
| 17 | 5 ternary QAT (yeni, 1B token ramp) | checkpoints/qat/QB_v8k_L24_1B_ramp | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.2536 | 1.4917 | 79.15 | kart satırında | kart satırında |
| 18 | 6 ESP32-P4 kartı | QB_v8k_L24_1B_ramp_t2.bin (kartta) | 8192 | 24 | 89681472 | ternary t2 + int8 emb, kart | 25.36 | ölçülmedi | ölçülmedi | 79.15 | 2.891 | 12/12 |

*Kaynak:* `results/main_table.md`, `results/main_table_B.csv`.

*Protokol farkı ve kalite notu (Tablo B.2):* `bpb_ctx1024` sütunu **`ctx = 1024, stride = 512`** (`results/lineB_bpb_ctx1024.csv` ve `results/ptq_bits.csv`), `bpb_ctx2048` sütunu ise **`ctx = 2048, stride = 1024`** (`results/baseline.csv`, `results/pruning_bpb.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`) penceresiyle ve `dtype=fp32` ile ölçülmüştür. Aynı WikiText-2 test metni (`n_bytes = 1292013`) kullanılsa da bağlam ve kayma farkı nedeniyle iki sütun birbirinin yerine konulmamalıdır. Satır 17 (`QB_v8k_L24_1B_ramp`) `seq_len = 1024` ile eğitildiği için `[results/hparams_final.csv, satır 3]` `ctx = 1024`'te `1.2536` (`1.253621`) ile eski QAT koşusundan (`1.4467`) belirgin biçimde iyiyken, eğitim dışı uzun bağlamda (`ctx = 2048`) `1.4917` (`1.491683`) ile eski QAT koşusundan (`1.4533`, `1.453300`) kötüdür `[results/qat_bpb.csv, satır 5, 8]`. Satır 16–17 kalite değerleri HF `fp32` gömmeyle ölçülmüştür. Kart satırında (satır 18) bpb kartta ya da C motorunda ölçülmediği için `ölçülmedi` yazılmıştır; kart (`int8` gömme) ile PC C motoru token eşleşmesi `kart=PC` sütunundadır, HF↔C farkı `results/ternary_c_check_B_new.csv` (`qat_fp32emb` ve `qat_emb8`) dosyasındadır. *(Satır 16'daki `checkpoints/qat/QB_v8k_L24` ana tabloda "eski, 100M token" etiketiyle geçer ve `results/qat_queue.csv` satır 11'de `tokens_seen = 100007936` olarak kayıtlıdır. `train/queues/qat_lineB_long.json` kuyruğundaki 300M tokenlık `QB_v8k_L24_300M` koşusu bu tablolarda yer almaz.)*

**Hücre kaynakları (Tablo B.2).** Her hücrenin kaynağı `results/main_table_B.csv` `kaynak` sütununda ve `results/main_table.md` dipnotlarındadır.

### B.3 Hat B vocab × katman alt tablosu

**Tablo B.3.** Hat B adayları: vocab × katman hız–kalite alt tablosu (tam).

| # | vocab | katman | parametre | distill_bpb_ctx1024 | qat_bpb_ctx1024 | qat1B_bpb_ctx1024 | distill_bpb_ctx2048 | qat_bpb_ctx2048 | qat1B_bpb_ctx2048 | boyut_MiB | PC_tok_s_hatA_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 30 | 110922048 | 1.0856 | 1.4131 | ölçülmedi | 1.0518 | 1.4171 | ölçülmedi | 30.57 | 64.68 |
| 2 | 8192 | 24 | 89681472 | 1.1684 | 1.4467 | 1.2536 | 1.1393 | 1.4533 | 1.4917 | 25.36 | 79.35 |
| 3 | 8192 | 20 | 75521088 | 1.2506 | 1.4810 | ölçülmedi | 1.2239 | 1.4914 | ölçülmedi | 21.89 | 87.14 |
| 4 | 16384 | 30 | 115640640 | 1.0161 | 1.3401 | ölçülmedi | 0.9863 | 1.3416 | ölçülmedi | 35.10 | 55.07 |
| 5 | 16384 | 24 | 94400064 | 1.0963 | 1.3885 | ölçülmedi | 1.0708 | 1.4003 | ölçülmedi | 29.89 | 64.95 |
| 6 | 16384 | 20 | 80239680 | 1.1813 | 1.4312 | ölçülmedi | 1.1575 | 1.4434 | ölçülmedi | 26.42 | 72.83 |

*Kaynak:* `results/main_table.md`, `results/main_table_B_sub.csv`.

`bpb_ctx1024` = ana protokol (`ctx = 1024, stride = 512`); `bpb_ctx2048` = ayrı protokol (`ctx = 2048, stride = 1024`). `qat_*` = eski QAT kuyruğu (`results/qat_queue.csv` satır 8-13'te her biri `100007936` ≈ 100M token); `qat1B` = yeni 1B kademeli QAT (yalnız `8k × 24`). Boyut = `results/ternary_size.csv` v3 `.bin`. `PC_tok_s_hatA_ref` = aynı şekilli Hat A `.bin`'inin (`QA_<vocab>_L<katman>_t2.bin`) PC hızıdır (`results/ternary_c_speed.csv`, `runt`, 1 thread); 8k × 24 dışındaki Hat B adaylarının `.bin`'i olmadığından tüm satırlarda verilen şekil referansıdır (Ek B.4).

*Protokol farkı notu (Tablo B.3):* `*_ctx1024` sütunları `ctx = 1024, stride = 512` (`results/lineB_bpb_ctx1024.csv`), `*_ctx2048` sütunları `ctx = 2048, stride = 1024` (`results/distill_bpb.csv`, `results/qat_bpb.csv`) protokolündedir; iki grup sütun doğrudan birbirinin yerine kullanılmamalıdır. `qat1B_bpb_ctx2048` hücresindeki `1.4917` (`1.491683`) değeri uzun bağlamda eski QAT koşusundan (`1.4533`) kötüdür; iki model de `seq_len = 1024` ile eğitildiğinden nedeni ayrıştırılmamıştır `[results/qat_bpb.csv, satır 5, 8]`.

**Hücre kaynakları (Tablo B.3).** Her hücrenin kaynağı `results/main_table_B_sub.csv` `kaynak` sütunundadır.

### B.4 PC hızı (PC_tok_s) notu

`PC_tok_s`, yalnız o satırın kendi `.bin` dosyası `export/c_ref/runt.exe` ile (1 iş parçacığı, `RUNT_MATMUL=1`, 64 token, EOS'ta durmadan, 3 tekrarın medyanı) ölçülmüşse doludur (`results/ternary_c_speed.csv`, en son satır). Şekil eşleşmesi kullanılmaz: aynı `8192 × 20` şeklindeki iki `.bin` (`ptq_A2_v8k_L20_row_t2.bin` 91.97, `QA_v8k_L20_t2.bin` 87.14 tok/s) arasındaki fark, aynı `.bin`'in tekrarları arasındaki sapmayla (ör. 67.02–78.16) karşılaştırılabilir düzeydedir; bu nedenle ölçülmemiş bir `.bin`'e başka bir dosyanın değeri yazılmamıştır. `runt.exe` 2026-12-03'te yeniden derlendiği için tüm Hat A/B `.bin` dosyaları 2026-12-18'de aynı makinede yeniden ölçülmüştür; Bölüm 5.8'de ayrıca verilen 67.96 / 79.25 / 48.31 tok/s değerleri önceki derlemeye aittir. Kendi `.bin` dosyası olmayan satırlar `ölçülmedi`dir. Tablo B.3'teki `PC_tok_s_hatA_ref` sütunu, aynı şekilli Hat A `.bin`'inin hızını verir (8k × 24 dışındaki Hat B adaylarının `.bin`'i yoktur); ölçülen modelin hızı değildir, yalnız şekil referansıdır.

### B.5 Kart hızı (kart_tok_s) notu

Seri loglar yüklenen modelin adını yazmaz. Her kart koşusunun hangi `.bin` ile yapıldığı, log tokenlarının modellerin PC referanslarıyla karşılaştırılmasıyla belirlenmiş ve `results/esp_run_models.csv` dosyasına yazılmıştır. Kart sütunları yalnız o satırın kendi `.bin`'i kartta çalıştırılmışsa doludur; şekil eşleşmesi kullanılmaz, çünkü kart motoru EOS'ta durur ve hız üretim uzunluğuna bağlıdır. Kartta dört `.bin` çalıştırılmıştır: Hat A v2 QAT (`QA_v8k_L24_t2.bin`), Hat A final (`QA4_v8k_L24_e16_t2.bin`), Hat B eski 100M (`QB_v8k_L24_t2.bin`) ve Hat B 1B (`QB_v8k_L24_1B_ramp_t2.bin`). v2 QAT ile Hat B eski model 2026-12-18'de güncel donanım yazılımıyla bu amaçla koşturulmuştur. Her satırda hız ve `kart=PC` aynı koşu alt kümesindendir (gramerli ya da gramersiz). HF aşaması satırları (final QAT, gramer) "kart satırında" yazar; aynı `.bin`'in kart ölçümü kart satırındadır.

`sığmaz`: mevcut yükleme yöntemi modelin tamamını PSRAM'e kopyaladığından, ağırlıklar tek başına 32 MiB PSRAM'den (33554432 bayt) büyükse model kartta çalışamaz; bu hücrelerde `kart=PC` `uygulanamaz`dır. Boyutlar `memory_budget.csv` (fp16/int8/int4, teorik), `ternary_size.csv` (`file_t2`) ya da 360M öğretmen için `parametre × 2` bayttan (fp16 alt sınırı) hesaplanmıştır. Sığması, çalışacağı anlamına gelmez (KV önbelleği, tamponlar ve rezerv ayrıca gerekir, Tablo 5.8). `t_row` PTQ satırları: motorda fp32 aktivasyon yolu (`matmul_ternary_f32`) vardır; ancak bu yapılandırmalarda gömme fp32'dir (`ptq_bits.csv` `embed=fp32`), `.bin` biçimi yalnız int8 gömme kabul eder ve bu yapılandırmalar `.bin` olarak dışa aktarılmamıştır. Boyutları `file_t2 − emb_int8 + vocab × 576 × 4` bayt olarak hesaplanmıştır (teorik); PSRAM'i aştıklarından kart hücreleri `sığmaz`, PC hızı `ölçülmedi`dir.

Kart satırlarının kalite sütunları HF değil, karttaki `.bin`'in (int8 gömme) PC C motorundaki (`runt.exe`) ölçümüdür (`results/c_task_eval.csv`). Bu motor kartla 40/40 (Hat A) token düzeyinde aynı çıktıyı verir. En uzun üretim 37 token olduğundan kartın 48 token sınırı bu kümelerde sonucu etkilemez.


## Ek C. Final Modellerin Hiperparametreleri

**Tablo C.1.** Final modellerin eğitim hiperparametreleri.

| Parametre | QA4_v8k_L24_e16 | QB_v8k_L24_1B_ramp |
|---|---|---|
| `line` | A | B |
| `ckpt_dir` | checkpoints/qat_v4/QA4_v8k_L24_e16/best | checkpoints/qat_v4/QB_v8k_L24_1B_ramp/best |
| `student` | /content/out/lineA_v4/distill/A4_v8k_L24/best | checkpoints/distill/B_v8k_L24/best |
| `teacher` | /content/out/lineA_v4/sft/smol360_v4 | HuggingFaceTB/SmolLM2-360M |
| `lr` | 0.0005 | 0.0005 |
| `epochs` | 16 | n/a |
| `max_tokens` | n/a | 1000000000 |
| `max_steps` | 0 | 0 |
| `best_step` | 7705 | 30518 |
| `batch_size` | 32 | 8 |
| `grad_accum` | 1 | 4 |
| `effective_batch_size` | 32 | 32 |
| `seq_len` | n/a | 1024 |
| `max_len` | 128 | n/a |
| `chunk` | 2048 | 2048 |
| `alpha` | 0.5 | 0.5 |
| `temperature` | 2.0 | 2.0 |
| `qat_ramp_steps` | 0 | 2000 |
| `patience` | 8 | 10 |
| `warmup` | 0.03 | 0.03 |
| `weight_decay` | 0.01 | 0.01 |
| `amp` | bf16 | bf16 |
| `train_data` | /content/proj/data/commands/v4/train.jsonl | n/a |
| `val_data` | /content/proj/data/commands/dev_v3.jsonl | n/a |
| `stream_data` | n/a | hf:cosmopedia-v2=0.5,hf:fineweb-edu-dedup=0.5 |
| `best_metric` | [0.815, 0.08744081822330108] | [1.3120569347515016] |
| `metric_name` | val_em, val_loss | val_bpb (WikiText-2 valid 65536 token, val_ctx 1024) |
| `qat_format` | ternary_b158 | ternary_b158 |
| `qat_scale` | row | row |
| `act_quant` | int8 | int8 |
| `n_linear` | 168 | 168 |

*Kaynak:* `results/hparams_final.csv`, satır 2–3. "n/a" değerleri o koşu için geçerli olmayan parametrelerdir. Ek olarak `QA4_v8k_L24_e16` için toplam 10385 adım ve 18209082 token: `results/v4_colab/lineA_v4_qat_queue_v4.csv`, satır 7.
## Ek D. Ölçüm Notları

**D.1 Ölçüm hassasiyeti (`dtype`).** Tablo B.1'in 1–10. satırları `bf16`, 11–20. satırları `fp32` ile ölçülmüştür. Aynı model farklı `dtype` ile küçük fark gösterebilir. Örneğin `A2_v8k_L24`, `bf16` ile test_draft'ta 0.9126 ve test_v3'te 0.6009 EM alırken (`task_eval.csv`, satır 38 ve 80), `fp32` ile 0.9175 ve 0.5964 EM almıştır (`ptq_bits.csv`, satır 2 ve 3).

**D.2 HF ile C motoru farkı.** HF QAT değerlendirmesinde gömme FP32'dir. Dışa aktarılan `.bin` dosyası ve kart ise int8 gömme kullanır. HF ile C motorunun tam eşleşmesi şöyledir: Hat A'da `qat_fp32emb` referansıyla 15/20, `qat_emb8` referansıyla 13/20 tam 48 tokenlık eşleşme, 20/20 geçerli C metni (`ternary_c_check_A_new.csv`). Hat B'de `qat_fp32emb` ile 5/12, `qat_emb8` ile 8/12 tam 32 tokenlık eşleşme, 12/12 geçerli C metni (`ternary_c_check_B_new.csv`). int8 aktivasyonda HF ile C arasında birebir eşleşme beklenmez. Kart ile PC C motoru ise birebir eşleşir (Hat A 40/40, Hat B 12/12).

**D.3 İki FP32 değerlendirme arasındaki tek örneklik fark.** `QA4_v8k_L24_e16`, Colab'daki değerlendirmede (`lineA_v4_task_eval_v4.csv`, satır 90 ve 92) test_draft'ta 0.9515, test_v3'te 0.8565 EM almıştır. Yerel PC'deki değerlendirmede (`ptq_bits.csv`, satır 16–17) değerler 0.9563 ve 0.8520'dir. Fark her kümede tek örnektir. Nedeni doğrulanmamıştır. Olası nedenler (hiçbiri test edilmemiştir): Colab GPU'su ile yerel RTX 4070 arasındaki FP32 sayısal farklar, batch ve dolgu farkı ya da `ptq_bits.py` ile `eval_testset_all.py` değerlendirme yollarının farklılığı.

**D.4 Donanım yazılımı durumu.** 2026-12-03 tarihli PC eşleşme koşuları sırasında çalışma ağacında commit'lenmemiş değişiklikler vardır (`export/c_ref/runt.c`, `firmware/llm_p4/main/{Kconfig.projbuild, llm.c, llm_math.h}`, `firmware/llm_p4/test/` altındaki kontrol betikleri ve beklenen çıktılar). Commit öncesi koşuların çalışma ağacı durumu kayıtlı değildir. Kart yeniden koşusunun (`serial_20261203_155105.log`) hangi derlemeyle yapıldığı da kayıtlı değildir.

**D.5 Kart hızının değerleri.** Denetim döneminde Hat A için iki kart koşusu vardır: `serial_20261203_155105.log` (`esp_compare.csv`, satır 186–225) ve `serial_20261203_165346.log` (satır 226–265); ikisi de 40/40 eşleşmiştir. Metinde geçen 2.885 tok/s, ilk koşunun 40 denemesinin (20 düz + 20 gramerli) medyanıdır. Ana tablo, tüm denemeleri eşleşen en yeni koşuyu kullanır: bu koşunun gramerli 20 denemesinin medyanı 2.8785 tok/s (tabloda 2.878), gramersiz 20 denemesinin medyanı 2.89 tok/s, 40 denemenin medyanı 2.8855 tok/s'dir. İlk koşunun gramerli medyanı da 2.8785'tir. Koşu saatleri (yerel 15:51 ve 16:53) iki denetim düzeltmesi commit'inin (`95c9d55` 16:06, `f13c2fa` 17:08) zamanlarıyla karşılaştırıldığında, ilk koşu birinci düzeltmeden önce, ikinci koşu iki düzeltme arasında yapılmıştır; hangi derlemenin karta yüklendiği ise log'da yazmaz. 2026-12-18'de kart güncel kaynaktan derlenen donanım yazılımıyla yeniden yüklenmiş ve final model 40/40 eşleşmiştir (`serial_20261218_035658.log`, satır 330–369): gramerli medyan 2.8785, gramersiz 2.89, 40 koşu medyanı 2.886 tok/s. Gramerli ve gramersiz medyanlar 2026-12-03 koşusuyla aynıdır (o koşunun 40 koşu medyanı 2.8855); ana tablo bu en yeni koşuyu kullanır.

**D.6 Gizlilik.** Wi-Fi ağ adı ve parolası tezde ve ölçüm kayıtlarında yer almaz.


---


# ÖZGEÇMİŞ

{{Ad Soyad, doğum yeri ve yılı, eğitim bilgileri, iletişim adresi (üniversite kılavuzuna göre).}}
