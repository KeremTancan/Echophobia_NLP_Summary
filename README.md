# 🎮 ECHOPHOBIA: Oyun Telemetrisinden Dinamik Başlık ve Mikro Özet Üretimi

> **Doğal Dil İşleme (NLP) Dersi Projesi**  
> **Görev:** Veriden Metne Koşullu Üretim (*Data-to-Text / Conditional Natural Language Generation*)

---

## 📌 1. Projenin Amacı ve Problem Tanımı

Çok oyunculu asimetrik korku oyunu **Echophobia**'da (1 Avcı ve 3 Kaçan oyuncu), karşılaşma bittiğinde oyuncuların lobiye dönüşü için yalnızca **10 saniyelik** kısıtlı bir süre bulunmaktadır.

* **Mevcut Durum / Problem:** Oyun sonu ekranlarında yalnızca *"HUNTER DOMINATED"* veya *"RUNNERS ESCAPED"* gibi tekdüze, tekrarlayan başlıklar ve kuru istatistik tabloları gösterilmektedir. 10 saniyelik sürede uzun paragrafların okunması mümkün değildir.
* **Projenin Çözümü:** Maç sonu telemetri tablosundan beslenen bir **Doğal Dil İşleme (Data-to-Text)** sistemi kurularak:
  1. Karşılaşmanın dramatik niteliğini özetleyen **2–3 sözcüklük dinamik başlıklar** (*"SWIFT MASSACRE!"*, *"RITUAL SHATTERED!"*, *"FLAWLESS ESCAPE!"* vb.),
  2. 10 saniyede rahatça okunabilen ve sayısal verilerle çelişmeyen **1–2 tümcelik kompakt mikro özetler** üretilmektedir.

---

## 📊 2. Veri Kümesi (Telemetry Dataset)

Oyun motoru dinamiklerine ve senaryo çeşitliliğine uygun olarak **200 adet yapılandırılmış maç sonu telemetri kaydı** ve her biri için **2 farklı insan referans metni** oluşturulmuştur:

* **Eğitim (Train):** 140 senaryo (%70)
* **Doğrulama (Validation):** 30 senaryo (%15)
* **Test:** 30 senaryo (%15)

### Girdi Telemetrisi Örneği (Linearized Format):
```text
result: HUNTER_VICTORY | duration: 01:55 | minutes: 2 | escaped: 0/3 | batteries: 0/5 | downs: 3 | revives: 0
```

### Senaryo Tipleri:
1. `SWIFT_MASSACRE`: Çok kısa süren (< 3 dk) ezici avcı zaferleri.
2. `RITUAL_COMPLETED_BUT_AMBUSHED`: 5 batarya takılmasına rağmen çıkış kapısında yaşanan kıyımlar.
3. `ATTRITION_HUNT`: Uzun süren (7-11 dk) yıpratma ve tükeniş savaşları.
4. `TEAM_TRIUMPH_FLAWLESS`: Tek fire vermeden, hızlı ve organize kaçışlar.
5. `NARROW_ESCAPE_HIGH_CASUALTY`: Ağır kayıplarla kıl payı kazanılan kaçan galibiyetleri.
6. `LAST_RUNNER_HEROICS`: Son hayatta kalanın tek başına maçı çevirdiği zaferler.
7. `EARLY_COLLAPSE`: Erken dağılan kaçan ekipleri.

---

## 🔬 3. Yöntemler ve Karşılaştırma

Ders kapsamında iki farklı yöntem aynı test kümesi (30 senaryo) üzerinde karşılaştırılmıştır:

1. **Başlangıç Yöntemi (Baseline - Kural Tabanlı):**
   * Sayısal eşik kurallarına göre sabit şablonları dolduran slot-filler algoritması.
   * *Avantaj:* Sıfır sayısal hata.
   * *Kısıt:* Düşük sözcük çeşitliliği, belirli kombinasyonlardan sonra tekrara düşme.

2. **Öğrenilmiş NLP Modeli (Data-to-Text):**
   * Doğrusallaştırılmış (*linearized*) telemetri dizilerinden bağlamsal başlık ve özet üreten koşullu üretim modeli.
   * *Avantaj:* Çok yüksek sözcük ve ifade çeşitliliği, zengin anlatı.
   * *Kritik Odak:* Sayısal sadakat (*faithfulness*) ve halüsinasyon kontrolü.

---

## 📈 4. Bilimsel Değerlendirme Sonuçları

Test kümesi (30 senaryo) üzerinde elde edilen nesnel metrikler:

| Değerlendirme Ölçütü | Kural Tabanlı (Baseline) | Öğrenilmiş NLP Modeli | Hedef / İdeal Aralık | Bilimsel Yorum |
| :--- | :---: | :---: | :---: | :--- |
| **BLEU Skoru** | 46.46 | 36.59 | 30.00 – 60.00 | Referans n-gram örtüşmesi |
| **ROUGE-1 F1** | 0.4469 | 0.3466 | 0.40 – 0.70 | Kelime düzeyi örtüşme |
| **ROUGE-L F1** | 0.4245 | 0.3293 | 0.35 – 0.65 | En uzun ortak alt dizi akıcılığı |
| **Distinct-1 (Sözcük Çeşitliliği)** | **0.1721** | **0.4677** | > 0.20 | NLP modeli sözcük çeşitliliğini **%171** artırmıştır. |
| **Distinct-2 (İfade Çeşitliliği)** | **0.2941** | **0.7360** | > 0.35 | İkili n-gram tekrarı belirgin şekilde kırılmıştır. |
| **Sayısal Sadakat (Faithfulness)** | **%100.0** | **%100.0** | %100.0 | Tablodaki sayılarla tam tutarlılık sağlanmıştır. |
| **Halüsinasyon Oranı** | **%0.0** | **%0.0** | %0.0 | Uydurulan sayı veya yanlış kazanan tespiti yoktur. |
| **Ort. Başlık Uzunluğu** | 2.27 sözcük | 2.27 sözcük | 2 – 3 sözcük | Başlık ekran sınırına tam uyumludur. |
| **Ort. Özet Uzunluğu** | 15.17 sözcük | 14.77 sözcük | 12 – 18 sözcük | 10 saniyelik okuma süresi sınırını aşmamaktadır. |

---

## 🚀 5. Kurulum ve Çalıştırma

### Gereksinimler:
* Python 3.10+

### Adım Adım Çalıştırma:

1. **Depoyu Klonlayın ve Klasöre Geçin:**
   ```bash
   cd Echophobia_NLP_Summary
   ```

2. **Veri Kümesini Yeniden Üretmek İçin:**
   ```bash
   python data/data_generator.py
   ```

3. **Karşılaştırmalı Testi ve Metrik Tablosunu Çalıştırmak İçin:**
   ```bash
   python src/run_comparison.py
   ```

4. **İnteraktif Test Panelini Çalıştırmak İçin:**
   ```bash
   python src/demo_interactive.py
   ```

5. **Jupyter Notebook Üzerinden Görsel İnceleme:**
   ```bash
   jupyter notebook notebooks/exploration_and_demo.ipynb
   ```

---

## 📁 6. Proje Klasör Yapısı

```
Echophobia_NLP_Summary/
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   └── nlp_proje_raporu.md              # Ders proje öneri raporu
├── data/
│   ├── raw/
│   │   └── telemetry_scenarios_200.json # 200 senaryoluk ham veri kümesi
│   ├── processed/
│   │   ├── train.json                   # %70 Eğitim verisi (140 senaryo)
│   │   ├── val.json                     # %15 Doğrulama verisi (30 senaryo)
│   │   └── test.json                    # %15 Test verisi (30 senaryo)
│   ├── evaluation_results.json          # Test değerlendirme çıktıları ve metrikler
│   └── data_generator.py                # Sentetik veri ve referans metin üretici
├── src/
│   ├── __init__.py
│   ├── linearizer.py                    # Telemetri -> Token dizisi dönüştürücü
│   ├── baseline/
│   │   ├── __init__.py
│   │   └── rule_based_generator.py      # Kural ve şablon tabanlı slot-filler
│   ├── models/
│   │   ├── __init__.py
│   │   ├── learned_generator.py         # Koşullu NLP metin üreticisi
│   │   ├── pytorch_seq2seq.py           # PyTorch Encoder-Decoder + Attention mimarisi
│   │   └── seq2seq_model.py             # Kelime dağarcığı ve tokenizasyon
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                   # BLEU, ROUGE-1/L, Distinct-1/2, Uzunluk
│   │   └── faithfulness.py              # Sayısal sadakat ve halüsinasyon denetimi
│   ├── run_comparison.py                # Otomatik kıyaslama ve sonuç tablosu üretici
│   └── demo_interactive.py             # Konsol üzerinden canlı senaryo test aracı
└── notebooks/
    └── exploration_and_demo.ipynb       # İnteraktif Jupyter Notebook demosu
```

---

## 👥 Proje Ekibi & İletişim
Bu proje Doğal Dil İşleme dersi kapsamında **Echophobia** oyun projesi telemetrisi üzerinde yürütülmüştür.
