ECHOPHOBIA: OYUN TELEMETRİSİ VE BAĞLAMINDAN DİNAMİK BAŞLIK VE MİKRO ÖZET ÜRETİMİ
Doğal Dil İşleme Dersi Proje Önerisi Raporu

1. PROJENİN ÖZETİ VE AMACI

1.1. Problem Tanımı:
Çok oyunculu asimetrik korku oyunlarında (1 Avcı ve 3 Kaçan oyuncunun mücadele ettiği Echophobia oyununda), karşılaşma başlangıcında ve bitişinde oyunculara sunulan metinler çoğunlukla sabit ve tekrarlayıcı şablonlardan oluşmaktadır. Karşılaşma 2 dakikalık ezici bir üstünlükle de bitse, 10 dakikalık dişe diş bir mücadeleyle de sonuçlansa ekranda yalnızca "HUNTER DOMINATED" veya "RUNNERS ESCAPED" gibi tekdüze başlıklar ve kuru istatistik tabloları gösterilmektedir. Ayrıca karşılaşma sonrasında oyuncuların lobiye dönüşü için tanınan 10 saniyelik kısıtlı sürede uzun paragrafların okunması mümkün olmamakta; oyuncular durumun gidişatını özetleyen kısa, vurucu ve dinamik anlatımlara ihtiyaç duymaktadır.

1.2. Projenin Amacı:
Bu çalışmada, oyun sonu telemetri tablosunda yer alan yapılandırılmış verilerden (karşılaşma süresi, kaçan oyuncu sayısı, sunağa teslim edilen batarya miktarı, düşürme ve kurtarma sayıları) ve oyun başı bağlamından beslenen bir Doğal Dil İşleme (Data-to-Text / Koşullu Metin Üretimi) sistemi kurulması amaçlanmaktadır. Sistemin iki temel hedefi bulunmaktadır:
- Karşılaşmanın dinamiklerine göre değişen, duruma uygun 2-3 sözcüklük çarpıcı başlıklar (Örn: "SWIFT MASSACRE!", "RITUAL SHATTERED!", "HEARTBREAK AT THE GATE!") üretmek.
- 10 saniyelik ekranda rahatça okunabilecek, tablodaki sayısal gerçeklerle çelişmeyen, 1-2 tümcelik etkili mikro maç özetleri ve değişken rol başlangıç metinleri oluşturmaktır.

---

2. GİRDİ, ÇIKTI VE GÖREV TANIMI

Hocanın belirttiği sınanabilir görev ilkeleri doğrultusunda sistemin sınırları açıkça belirlenmiştir:

2.1. Girdi (Yapılandırılmış Maç Sonu Bağlamı):
- Karşılaşma Sonucu: Avcı Galibiyeti / Kaçan Galibiyeti
- Karşılaşma Süresi: Sayısal zaman verisi (Örn: 02:14)
- Kurtulan / Kaçan Sayısı: Kaçan oyuncu oranı (Örn: 0 / 3)
- Tamamlanan Görev Miktarı: Sunağa taşınan batarya sayısı (Örn: 1 / 5)
- Kurtarma Sayısı: Yerdeki takım arkadaşlarını kurtarma adedi (Örn: 1)
- Toplam Düşürme Sayısı: Avcının oyuncuları etkisiz hale getirme adedi (Örn: 3)

2.2. Beklenen Çıktılar:
- Çıktı 1 (Dinamik Başlık): Maçın niteliğini yansıtan 2-3 sözcüklük başlık.
- Çıktı 2 (Kompakt Mikro Özet): Maksimum 15-20 sözcükten oluşan, süreyi ve kritik olayları özetleyen tek tümcelik anlatı.

Örnek Çıktı Eşleşmesi (Hızlı Avcı Zaferi Senaryosu):
- Başlık: "SWIFT MASSACRE!"
- Özet: "Avcı kaçışa fırsat tanımadı: 3 kurban da ilk bataryanın ardından iki dakikada avlandı."

---

3. KULLANILACAK VERİ KAYNAĞI

- Veri Kümesinin Yapısı: Echophobia oyununun telemetri kayıtlarından ve oyun motoru kurallarından türetilen 200 adet farklı maç sonu senaryosu tablosu hazırlanacaktır.
- Etiketleme ve Referans Metinler: Her bir senaryo tablosu için 2 farklı insan yazımı referans başlık ve mikro özet çifti oluşturularak paralel bir Tablo-Metin (Data-to-Text) derlemi kurulacaktır.
- Çeşitlilik Kapsamı: Çok kısa süren katliam maçları, son saniyede tek kişinin kaçtığı kritik finaller, hiç batarya takılamayan başarısızlıklar ve kusursuz kaçış senaryoları eşit dağılımla temsil edilecektir.

---

4. METODOLOJİ VE KARŞILAŞTIRMA PLANI

Projeye derste işlenen yöntem karşılaştırma ilkesi uygulanacak olup iki farklı yaklaşım aynı test kümesi üzerinde değerlendirilecektir:

4.1. Başlangıç Yöntemi (Baseline - Kural ve Şablon Tabanlı Üretim):
- Belirli sayısal eşiklere göre (Örn: Süre 3 dakikanın altındaysa ve kaçan 0 ise) önceden hazırlanmış sabit sözcük şablonlarını dolduran kural tabanlı bir Python algoritması kurulacaktır.
- Yöntemin Sınırı: Sayısal hata üretmez ancak dilsel çeşitliliği düşüktür; belirli sayıda kombinasyon tükendiğinde tekrara düşmektedir.

4.2. Öğrenilmiş NLP Yöntemi (Dizi-Dizi Koşullu Üretim Modeli):
- Tablo hücrelerini doğrusal bir metin dizisine çevirerek (Linearization) girdi alan ve hedef başlık/özet dizisini üreten açık kaynaklı bir T5 / mT5 veya Seq2Seq Transformer mimarisi eğitilecektir.
- Yöntemin Gücü ve Riski: Yüksek dilsel esneklik ve akıcılık sunar; ancak tablodaki sayıları karıştırma (halüsinasyon) riski taşır.

---

5. DEĞERLENDİRME ÖLÇÜTLERİ VE HATA ANALİZİ

Model başarısı yalnızca tek bir puanla değil, hocanın ders kitabında vurguladığı çok boyutlu ölçütlerle incelenecektir:

5.1. Dilsel Benzerlik ve Çeşitlilik Ölçütleri:
- ROUGE-1, ROUGE-L ve BLEU: Üretilen metinlerin insan referans özetleriyle örtüşme derecesi ölçülecektir.
- Distinct-1 ve Distinct-2: Üretilen başlıklarda ve özetlerde kullanılan benzersiz n-gram oranına bakılarak kural tabanlı yönteme kıyasla sözcük çeşitliliği kazancı hesaplanacaktır.

5.2. Sayısal Sadakat ve Kaynak Desteği (Faithfulness / Omission):
- Atlanan Bilgi Sayısı: Tablodaki kritik verilerin (kazanan taraf, süre) kaçırılma oranı belirlenecektir.
- Sayısal Halüsinasyon Oranı: Tabloda 1 batarya yazarken modelin metinde farklı bir sayı üretip üretmediği kontrol edilecektir.

5.3. Hata Analizi:
- 10 saniyelik ekran sınırını aşan uzunluk hataları, olumsuzluk eklerinin ters çevrilmesi ve az görülen maç senaryolarında modelin girdiği çıkmazlar somut hata örnekleriyle raporda çözümlenecektir.

---

6. BEKLENEN ÇIKTILAR VE PROJENİN KATKISI

- Oyun İçi Anlatı Zenginliği: Statik ve sıkıcı oyun sonu ekranları, karşılaşmanın gerçek hikayesini oyuncuya birkaç saniyede hissettiren dinamik bir anlatıma kavuşturulacaktır.
- Doğal Dil İşleme Disiplinine Katkı: Kısıtlı ekran süresi altında çalışan bir sistemde, dilsel akıcılık ile sayısal olgusal doğruluk arasındaki ödünleşimin deneysel kanıtları ortaya konulacaktır.
- Açık ve Denetlenebilir Kod: Çalışmanın veri hazırlama, model eğitimi ve kural karşılaştırma adımları açık bir GitHub deposu üzerinden paylaşılacaktır.
