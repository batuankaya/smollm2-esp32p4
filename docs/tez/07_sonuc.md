# 7. SONUÇ VE ÖNERİLER

## 7.1 Sonuçlar

Bu tezde, FP16 biçimde 256.634 MiB olan SmolLM2-135M-Instruct modeli şu adımlarla 25.364 MiB'a indirilmiştir: sözlük küçültme (49152 → 8192), Block Influence ile katman budama (30 → 24), sözlüğe göre yeniden normalize edilmiş bilgi damıtma ve ternary QAT (2 bit/trit gövde + int8 gömme). Model, 32 MiB PSRAM'li ESP32-P4 kartında internet bağlantısı olmadan çalıştırılmıştır. Başlıca sonuçlar şunlardır:

1. **Görev doğruluğu (Hat A).** v4 verisi ve 16 epoch'luk QAT ile eğitilen `QA4_v8k_L24_e16` modeli, held-out test_v3 kümesinde 0.8565 EM almıştır (intent doğruluğu 0.9641, slot F1 0.9129). Aynı veriyle standart epoch bütçesinde eğitilen `QA4_v8k_L24` 0.8251 EM'de kalmıştır. v2'den v4'e geçişteki büyük sıçramanın ana nedeni veridir. Yeni öğretmenin ayrı katkısı ayrıştırılamamıştır (Bölüm 7.2).
2. **Şema garantisi.** Bayt DFA tabanlı kısıtlı çözümleme ile tüm değerlendirme kümelerinde schema_valid = 1.0000 sağlanmıştır.
3. **QAT zorunluluğu.** Eğitimsiz ternary PTQ her iki hatta modeli tamamen çökertmiştir (Hat A'da EM 0.0000, Hat B'de bpb 5.58–7.07). QAT ise kaliteyi büyük ölçüde geri kazandırmıştır.
4. **Genel dil modelleme (Hat B).** 1B tokenlık kademeli ternary QAT ile 8k × 24 modeli ctx 1024 protokolünde 1.253621 bpb'ye ulaşmıştır. Orijinal model 0.915076, FP damıtma modeli 1.168405 bpb almıştır. Ancak model seq_len = 1024 ile eğitildiğinden ctx 2048'de 1.491683 bpb vermiş ve uzun bağlamda bozulmuştur.
5. **Kart üzerinde doğru ve ölçülmüş çalışma.** PIE SIMD, iki çekirdek, sabit önek KV önbelleği ve deterministik `llm_math.h` ile kart PC referansıyla Hat A'da 40/40, Hat B'de 12/12 birebir eşleşmiştir. Hız Hat A'da 2.885 tok/s (40 koşu medyanı), Hat B'de 2.904 tok/s'dir.
6. **Uçtan uca demo.** Wi-Fi, HTTP ve Three.js 3B akıllı ev demosunda 42 denemenin 42'sinde doğru JSON üretilmiş ve sunucuda uygulanmıştır. Medyan toplam süre 10131.25 ms'dir. Bu sürenin 10064.75 ms'si model üretimi, 255.9 ms'si HTTP gidiş-dönüşüdür.

Sonuç olarak, 135M ölçeğindeki bir dil modeli, uygun sıkıştırma ve dikkatli bir çıkarım motoru ile bir mikrodenetleyicide dar alanlı ve şema kısıtlı bir görevi güvenilir biçimde yerine getirebilmektedir. Açık uçlu genel metin üretimi için ise bu ölçek ve sıkıştırma düzeyi yetersiz kalmaktadır.

## 7.2 Sınırlılıklar

- **Hız ve gecikme.** Yaklaşık 2.9 tok/s hız, uçtan uca medyan 10131.25 ms gecikmeye karşılık gelir. Bu süre, gerçek zamanlı sesli bir asistan için uzundur.
- **Bağlam uzunluğu.** PSRAM'in büyük kısmı model ağırlıklarıyla dolduğu için seq_len = 128 sınırı konmuştur. Bu değer tek komut için yeterlidir, ancak çok turlu sohbet için yetersizdir. Demo yapılandırmasında kalan marj yalnızca ≈ 0.26 MiB'tır.
- **v2 → v4 sıçramasının ayrıştırılması.** test_v3 EM, `QA_v8k_L24`'teki 0.3946'dan `QA4_v8k_L24_e16`'daki 0.8565'e yükselmiştir. Aynı aşamada yalnızca veri zinciri değiştiğinde SFT öğrencisi 0.7489'dan 0.9058'e, damıtma öğrencisi 0.6009'dan 0.9148'e çıkmıştır. Bu nedenle sıçramanın ana nedeni veridir. Ancak v4 damıtmasında veri ve öğretmen birlikte değişmiştir. v4 öğretmeni 0.9327, v2 öğretmeni 0.8296 EM almıştır. (v4 veri + v2 öğretmen) veya (v2 veri + v4 öğretmen) kontrol koşusu yapılmadığından öğretmenin ayrı katkısı ölçülememiştir. SFT'de en iyi checkpoint seçim ölçütü de değişmiştir (v4'te dev_v3 EM). 16 epoch'luk uzatma ayrı bir etkendir (0.8251 → 0.8565).
- **Görülmemiş serbest metin.** `text` ve `label` gibi serbest metin alanlarında eğitimde hiç görülmemiş kelimelerin kopyalanması hâlâ en zor alt kümedir.
- **test_v3'ün görünürlüğü.** Seçim dev_v3 ile yapılmıştır. Ancak ara adayların test_v3 sonuçları raporlandığı için 16 epoch'luk uzatma ve final model seçimi bu sonuçlar görüldükten sonra yapılmış olabilir. test_v3 bu nedenle hiç dokunulmamış bir test değil, yalnızca raporlama için kullanılmış bir held-out kümedir.
- **Ölçüm kayıtları.** İki FP32 değerlendirme yolu arasındaki tek örneklik farkın nedeni doğrulanmamıştır. Denetim dönemi kart koşusunun hangi donanım yazılımı derlemesiyle yapıldığı kayıtlı değildir. Colab GPU adları ölçüm CSV'lerinde değil, yalnızca proje notlarında yer almaktadır. Ayrıntılar Ek D'dedir.
- **PC hızlarının bir kısmı şekil eşleşmesiyle verilmiştir.** Bazı modellerin PC hızı, aynı şekildeki başka bir modelin `.bin` dosyasıyla ölçülmüştür. Hızın ağırlık değerlerine bağlı olmadığı varsayımı kod okumasına dayanır, ayrıca ölçülmemiştir (Ek B.4).
- **Benzer çalışmalarla karşılaştırma.** PFor ile görev, mimari, çip revizyonu ve ölçüm protokolü farklı olduğundan doğrudan sıralama yapılamaz.

## 7.3 Gelecek Çalışmalar

1. **Uzun bağlamlı kademeli QAT.** ctx 2048'deki bozulmayı gidermek için seq_len = 2048 ile uzun kademeli QAT eğitimi yapılmalı, kademeli QAT diğer Hat B adaylarına da uygulanmalıdır.
2. **Hız optimizasyonu.** PIE SIMD çekirdeği ve bellek erişim düzeni iyileştirilmeli, prefill toplu işlenmelidir. Böylece uçtan uca `gen_ms` süresi kısaltılabilir.
3. **Kontrollü ablasyonlar.** Veri ile öğretmenin etkisini ayırmak için (v4 veri + v2 öğretmen) ve (v2 veri + v4 öğretmen) koşuları yapılmalıdır. Hat A'da KD ile yalnız CE karşılaştırılmalıdır.
4. **Sesli arayüz.** Cihaz üstü uyandırma kelimesi (ESP-SR WakeNet) ile yerel mikrofon ve hoparlör üzerinden ASR ve TTS entegrasyonu yapılmalıdır.
