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
