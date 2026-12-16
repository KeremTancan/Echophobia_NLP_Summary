# Echophobia — Oyun Telemetrisinden Dinamik Başlık ve Mikro Özet Üretimi

**Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü — Doğal Dil İşleme Dönem Projesi**  
**Öğrenci:** Kerem Tancan (222923103)  
**Danışman:** Dr. Öğr. Üyesi Oğuzhan Aslan  
**Sonuç Raporu (TÜBİTAK 2209-A Formatı):** [reports/Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf](reports/Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf)

---

## Proje Hakkında

Çok oyunculu asimetrik korku oyunu **Echophobia**'da (1 Avcı, 3 Kaçan) maç bittiğinde oyuncuların lobiye dönmesi için ekranda yalnızca **10 saniye** kalır. Oyunun mevcut sürümünde maç ister 2 dakikada ister 10 dakikalık uzun bir kovalamacayla bitsin, ekranda hep aynı sabit başlıklar (`"HUNTER DOMINATED!"` / `"RUNNERS ESCAPED!"`) ve ham istatistik satırları yer alır.

Bu projede, maç sonu telemetri tablosundaki 6 temel alandan (*kazanan taraf, süre, kaçan sayısı, teslim edilen batarya sayısı, düşürme ve kurtarma sayıları*) yola çıkarak:
- Maçın gidişatına uygun **2–4 sözcüklük dinamik başlık** (`SWIFT MASSACRE!`, `SLAUGHTER AT THE ALTAR!`, `LONE SURVIVOR!` vb.),
- 10 saniyede okunabilen (**en fazla 20 sözcük**) ve tablodaki sayılarla çelişmeyen **Türkçe mikro maç özeti**

üreten üç farklı yaklaşım aynı veri ayrımı ve değerlendirme protokolü üzerinde karşılaştırılmıştır. Ayrıca deneyler tamamlandıktan sonra eğitilen `BiGRU Seq2Seq+Attention` modelinin ağırlıkları 4,08 MB `fp16` ikili dosyaya aktarılarak (`src/export_unity_weights.py`) Unity tarafında harici sunucu olmadan çalıştırılabilecek şekilde doğrulanmıştır.

---

## Veri Kümesi

- **`data/raw/telemetry_scenarios_200.json`:** 8 dengeli maç arketipinden 25'er örnek olmak üzere **200 benzersiz maç senaryosu** ve her senaryo için 2 farklı insan referansı (**400 paralel çift**).
- **`data/processed/`:** `match_id` çakışması olmadan katmanlı biçimde ayrılmış **136 Eğitim (`train.json`)**, **32 Doğrulama (`val.json`)** ve **32 Test (`test.json`)** kümesi (her arketipten 17 / 4 / 4).
- **Ek sınama dosyaları:**
  - `ood_stress_test.json`: Eğitim aralığının dışındaki uç durumları (45 sn av, 15 dk uzun maç, 14 düşürme vb.) içeren 12 OOD stres senaryosu.
  - `minimal_pairs_test.json`: Tek bir telemetri alanının değiştirildiği 6 hedefli sınama çifti.
  - `role_intros.json`: Oyun başı Avcı / Kaçan rol başlangıç metinleri (6 örnek).
- **Türkçe Ön İşleme (`src/text_utils.py`):** Unicode NFC normalleştirmesi ve Türkçe duyarlı küçük harf dönüşümü (`İ -> i`, `I -> ı`) uygulanarak birleşik nokta (`U+0307`) kaynaklı OOV hataları giderilmiştir.

Örnek doğrusal girdi ve hedef biçimi:

```text
Girdi : özetle: sonuç: AVCI_ZAFERİ | süre: 02:14 | dakika: 2 | kaçan: 0/3 | batarya: 1/5 | düşürme: 3 | kurtarma: 1
Hedef : BAŞLIK: SWIFT MASSACRE! | ÖZET: Yıldırım gibi biten avda Avcı 2 dakikada 3 düşürme yaparak 1 bataryada kalan kurbanları sildi.
```

---

## Karşılaştırılan Yöntemler

1. **Kural Tabanlı Başlangıç Yöntemi (`src/baseline/rule_based_generator.py`):** 8 maç arketipini sayısal eşiklerle seçen deterministik şablon doldurucu ve oyun başı rol metni üreticisi.
2. **PyTorch BiGRU Seq2Seq + Bahdanau Attention (`src/models/train_seq2seq.py`):** Sıfırdan eğitilen 2,14M parametreli kodlayıcı-kod çözücü ağı (yalnızca eğitim kümesinden çıkarılmış 159 kaynak / 494 hedef token sözlüğü).
3. **İnce Ayarlı `google/mt5-small` (`src/models/train_mt5.py`):** 300M parametreli çok dilli T5 modeli (SentencePiece Unigram alt-sözcük tokenleştiricisi). RTX 3060 (6 GB VRAM) üzerinde `bfloat16`, aktivasyon kontrol noktalaması ve `Adafactor` ile 25 epoch ince ayar yapılmıştır.

---

## Deney Sonuçları

### 1. Ana Test Kümesi (`N = 32`)

| Ölçüt | Kural Tabanlı (Baseline) | BiGRU Seq2Seq+Attn | mT5-small (Beam=4) |
| :--- | :---: | :---: | :---: |
| BLEU (`sacrebleu`) | 21.33 | **27.04** | 19.28 |
| ROUGE-1 F1 | 0.4119 | **0.4349** | 0.3337 |
| ROUGE-L F1 | 0.3530 | **0.4023** | 0.3103 |
| Distinct-1 | 0.1650 | **0.4000** | 0.2646 |
| Distinct-2 | 0.2842 | **0.6390** | 0.4018 |
| Benzersiz Başlık (32 maç) | 8 | **23** | 11 |
| Sayısal Sadakat | **%100.0** | %78.1 | %68.8 |
| Halüsinasyon Oranı | **%0.0** | %21.9 | %31.2 |
| Ort. Atlanan Bilgi (0–4) | **0.25 (%6.2)** | 0.94 (%23.4) | 1.12 (%28.1) |
| 3-gram Tekrar Hatası | **0** | 1 | **0** |
| Uzunluk İhlali (>20 sözcük) | 0 / 32 | 0 / 32 | 0 / 32 |
| Ort. Çıkarım Süresi (GPU) | 0.00 ms | 22.9 ms | 555.5 ms |

### 2. Dağılım Dışı Stres Testi (`OOD, N = 12`) ve Hedefli Sınama Çiftleri (`N = 6`)

| Model | OOD Sadakat | OOD Halüsinasyon | OOV Token | Hedefli Çift Başarısı |
| :--- | :---: | :---: | :---: | :---: |
| Kural Tabanlı (Baseline) | **%100.0** | %0.0 | 0 | **6 / 6 (%100.0)** |
| BiGRU Seq2Seq+Attn | %33.3 | %66.7 | 14 (10/12 maç) | 3 / 6 (%50.0) |
| mT5-small (Beam=4) | **%66.7** | %33.3 | **0 (Alt-sözcük)** | 2 / 6 (%33.3) |

### 3. Decoding Stratejisi Karşılaştırması (`mT5-small`, Test `N = 32`)

| Strateji | BLEU | ROUGE-L | Distinct-2 | Sayısal Sadakat |
| :--- | :---: | :---: | :---: | :---: |
| Greedy (`num_beams=1`) | 13.60 | 0.2745 | **0.4623** | %65.6 |
| Beam Search (`k=4`) | **19.28** | **0.3103** | 0.4018 | **%68.8** |
| Top-p Sampling (`p=0.9, T=0.85`) | 17.47 | 0.3085 | 0.4099 | %59.4 |

![Test Kümesi Karşılaştırması](reports/figures/fig2_model_comparison.png)
![Çeşitlilik ve Sadakat Dengesi](reports/figures/fig3_tradeoff_pareto.png)

---

## Kurulum ve Çalıştırma

Python 3.10 veya üzeri bir ortamda projeyi aşağıdaki adımlarla yeniden çalıştırabilirsiniz:

```bash
# 1. Depoyu klonlayın ve bağımlılıkları kurun
git clone https://github.com/KeremTancan/Echophobia_NLP_Summary.git
cd Echophobia_NLP_Summary
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Birim ve regresyon testlerini çalıştırın (6 test)
python tests/test_pipeline.py

# 3. Modelleri eğitin (SEED=42; ağırlıklar models_saved/ altına kaydedilir)
python src/models/train_seq2seq.py
python src/models/train_mt5.py

# 4. Tam değerlendirme, OOD testi, minimal pairs ve decoding karşılaştırmasını çalıştırın
python src/run_comparison.py

# 5. Grafikleri, CLI demosunu ve TÜBİTAK 2209-A raporunu üretin
python src/visualization.py
python src/demo_interactive.py
python src/build_report.py

# 6. (Opsiyonel) BiGRU Seq2Seq ağırlıklarını Unity offline C# motoru için fp16 ikili dosyaya aktarın
python src/export_unity_weights.py
```

> **Not:** Eğitilmiş model ağırlıkları (`models_saved/`) dosya boyutu nedeniyle Git deposunda tutulmamaktadır. Yukarıdaki 3. adım komutları ile aynı rastgelelik tohumu (`SEED=42`) üzerinden yeniden üretilebilir.

---

## Klasör Yapısı

```text
Echophobia_NLP_Summary/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── data_generator.py                 # 8 arketipli paralel veri kümesi üretici
│   ├── evaluation_results.json           # Tüm deney sonuçları ve hata örnekleri
│   ├── raw/telemetry_scenarios_200.json  # 200 senaryo, 400 referans ham derlem
│   └── processed/
│       ├── train.json                    # 136 eğitim senaryosu
│       ├── val.json                      # 32 doğrulama senaryosu
│       ├── test.json                     # 32 test senaryosu
│       ├── ood_stress_test.json          # 12 dağılım dışı stres senaryosu
│       ├── minimal_pairs_test.json       # 6 hedefli sınama çifti
│       └── role_intros.json              # 6 oyun başı rol metni
├── src/
│   ├── text_utils.py                     # Unicode NFC, Türkçe harf dönüşümü, ayrıştırıcı
│   ├── linearizer.py                     # Telemetri -> doğrusal metin dönüştürücü
│   ├── baseline/rule_based_generator.py  # Kural tabanlı başlangıç modeli
│   ├── models/
│   │   ├── seq2seq_model.py              # Eğitim-only NFC kelime sözlüğü
│   │   ├── pytorch_seq2seq.py            # BiGRU Encoder-Decoder + Bahdanau Attention
│   │   ├── train_seq2seq.py              # Seq2Seq eğitim ve çıkarım betiği
│   │   └── train_mt5.py                  # google/mt5-small Adafactor bf16 ince ayar
│   ├── evaluation/
│   │   ├── metrics.py                    # sacrebleu, rouge-score, Distinct-1/2, uzunluk
│   │   └── faithfulness.py               # Sayısal halüsinasyon, omission ve tekrar denetçisi
│   ├── run_comparison.py                 # Tüm deneyleri ve hata analizini çalıştıran betik
│   ├── visualization.py                  # 5 adet 300-DPI grafik üretici
│   ├── demo_interactive.py               # 3 modeli canlı kıyaslayan terminal demosu
│   ├── export_unity_weights.py           # Unity offline C# motoru için fp16 ağırlık ihracı
│   └── build_report.py                   # TÜBİTAK 2209-A PDF ve DOCX rapor üretici
├── tests/
│   └── test_pipeline.py                  # 6 birim ve regresyon testi
├── notebooks/
│   └── exploration_and_demo.ipynb        # Etkileşimli Jupyter inceleme defteri
├── docs/
│   └── nlp_proje_raporu.md               # Dönem başı proje önerisi
└── reports/
    ├── Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf
    ├── Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.docx
    └── figures/                          # Oyun ekran görüntüleri ve 5 deney grafiği
```
