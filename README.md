# ECHOPHOBIA: Oyun Telemetrisi ve Bağlamından Dinamik Başlık ve Mikro Özet Üretimi

> **Doğal Dil İşleme (NLP) Dersi Dönem Projesi**  
> **Öğrenci:** Kerem Tancan (222923103) · Afyon Kocatepe Üniversitesi Bilgisayar Mühendisliği  
> **Görev:** Veriden Metne Koşullu Üretim (*Data-to-Text / Conditional NLG*)  
> **Sonuç Raporu (TÜBİTAK 2209-A Formatı):** [reports/Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf](reports/Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf)

---

## 1. Problem Tanımı ve Amaç

Çok oyunculu asimetrik korku oyunu **Echophobia**'da (1 Avcı vs. 3 Kaçan), karşılaşma bittiğinde oyuncuların lobiye dönüşü için yalnızca **10 saniyelik** (*"Returning to Lobby in 10s..."*) kısıtlı bir süre vardır. Mevcut sürümde her karşılaşma sonunda yalnızca `"HUNTER DOMINATED!"` gibi sabit şablon başlıkları gösterilmektedir.

Bu projede yapılandırılmış maç sonu telemetri verilerinden (sonuç, süre, kaçan oranı, batarya sayısı, düşürme ve kurtarma sayıları) beslenerek:
1. Maçın dramatik niteliğini yansıtan **2–4 sözcüklük dinamik başlıklar** (*"SWIFT MASSACRE!"*, *"SLAUGHTER AT THE ALTAR!"*, *"LONE SURVIVOR!"*),
2. 10 saniyelik ekranda rahatça okunabilen (**&le;20 sözcük**), sayısal gerçeklerle çelişmeyen **Türkçe mikro maç özetleri** ve oyun başı **değişken rol başlangıç metinleri**

üreten üç farklı yaklaşım aynı değerlendirme protokolü üzerinde karşılaştırılmıştır.

---

## 2. Veri Kümesi ve Ön İşleme

* **Paralel Telemetri Derlemi (`data/raw/telemetry_scenarios_200.json`):** 8 dengeli maç arketipinden 25'er adet olmak üzere **200 senaryo** ve her senaryo için 2 farklı insan referansı (**400 paralel çift**).
* **Katmanlı Ayrım (`data/processed/`):** Veri sızıntısını önlemek için `match_id` çakışmasız **136 Eğitim (`train.json`) / 32 Doğrulama (`val.json`) / 32 Test (`test.json`)** (her sınıftan 17 / 4 / 4).
* **Ek Sınama Kümeleri:**
  * `ood_stress_test.json`: 12 dağılım dışı (*Out-of-Distribution*) uç senaryo (45 sn av, 15 dk maraton, 14 düşürme, eşik sınırları).
  * `minimal_pairs_test.json`: Tek bir telemetri alanının değiştirildiği 6 hedefli sınama çifti (*Targeted Minimal Pairs*).
  * `role_intros.json`: 6 oyun başı Avcı / Kaçan başlangıç brifingi.
* **Unicode NFC & Türkçe Normalleştirme (`src/text_utils.py`):** Standart Python `.lower()` çağrısının Türkçe `İ` harfinde oluşturduğu `i + U+0307` ayrışmasını ve OOV hatalarını engelleyen NFC + Türkçe harf dönüşümü.

### Doğrusallaştırılmış Girdi / Hedef Biçimi:
```text
Girdi : özetle: sonuç: AVCI_ZAFERİ | süre: 02:14 | dakika: 2 | kaçan: 0/3 | batarya: 1/5 | düşürme: 3 | kurtarma: 1
Hedef : BAŞLIK: SWIFT MASSACRE! | ÖZET: Yıldırım gibi biten avda Avcı 2 dakikada 3 düşürme yaparak 1 bataryada kalan kurbanları sildi.
```

---

## 3. Karşılaştırılan Modeller

1. **Kural Tabanlı Başlangıç Yöntemi (`src/baseline/rule_based_generator.py`):** 8 dallı deterministik eşik kurallı slot-filler + rol başlangıç üreticisi.
2. **Sıfırdan Eğitilmiş Sinir Ağı (`src/models/train_seq2seq.py`):** PyTorch Çift Yönlü GRU Kodlayıcı + Bahdanau Dikkat Mekanizması + GRU Kod Çözücü (**2.14M parametre**, yalnızca eğitim verisinden öğrenilmiş 159/494 kelime sözlüğü).
3. **İnce Ayarlı Çok Dilli Transformer (`src/models/train_mt5.py`):** `google/mt5-small` (**300M parametre**, SentencePiece Unigram 250k alt-sözcük sözlüğü), RTX 3060 GPU üzerinde `bfloat16` + `Adafactor` + aktivasyon kontrol noktalaması ile 25 dönem ince ayar.

---

## 4. Deneysel Sonuçlar

### 4.1. Ana Test Kümesi (N = 32)
| Değerlendirme Ölçütü | Kural Tabanlı (Baseline) | BiGRU Seq2Seq+Attn | mT5-small (Beam=4) |
| :--- | :---: | :---: | :---: |
| **BLEU (`sacrebleu`)** | 21.33 | **27.04** | 19.28 |
| **ROUGE-1 F1** | 0.4119 | **0.4349** | 0.3337 |
| **ROUGE-L F1** | 0.3530 | **0.4023** | 0.3103 |
| **Distinct-1 (Sözcük Çeşitliliği)** | 0.1650 | **0.4000** | 0.2646 |
| **Distinct-2 (2-gram Çeşitliliği)** | 0.2842 | **0.6390** | 0.4018 |
| **Benzersiz Başlık Sayısı (32 maç)** | 8 | **23** | 11 |
| **Sayısal Sadakat (Faithfulness)** | **%100.0** | %78.1 | %68.8 |
| **Sayısal Halüsinasyon Oranı** | **%0.0** | %21.9 | %31.2 |
| **Ort. Atlanan Bilgi (0–4 arası)** | **0.25 (%6.2)** | 0.94 (%23.4) | 1.12 (%28.1) |
| **3-gram Tekrar Hatası** | **0** | 1 | **0** |
| **Uzunluk İhlali (>20 sözcük)** | 0 / 32 | 0 / 32 | 0 / 32 |
| **Ort. Çıkarım Süresi (ms/maç)** | 0.0 ms | 22.9 ms | 555.5 ms |

### 4.2. Dağılım Dışı (OOD, N = 12) ve Hedefli Sınama Çiftleri (N = 6)
| Model | OOD Sadakat (N=12) | OOD Halüsinasyon | OOV Token | Hedefli Çift Başarısı (N=6) |
| :--- | :---: | :---: | :---: | :---: |
| **Kural Tabanlı (Baseline)** | **%100.0** | %0.0 | 0 | **6 / 6 (%100.0)** |
| **BiGRU Seq2Seq+Attn** | %33.3 | %66.7 | 14 (10/12 maç) | 3 / 6 (%50.0) |
| **mT5-small (Beam=4)** | **%66.7** | %33.3 | **0 (Alt-sözcük)** | 2 / 6 (%33.3) |

### 4.3. Üretim (Decoding) Stratejisi Ablasyonu (`mT5-small`, Test N = 32)
| Strateji | BLEU | ROUGE-L | Distinct-2 | Sayısal Sadakat |
| :--- | :---: | :---: | :---: | :---: |
| **Greedy (`num_beams=1`)** | 13.60 | 0.2745 | **0.4623** | %65.6 |
| **Beam Search (`k=4`)** | **19.28** | **0.3103** | 0.4018 | **%68.8** |
| **Top-p Sampling (`p=0.9, T=0.85`)** | 17.47 | 0.3085 | 0.4099 | %59.4 |

![Test Kümesi Karşılaştırması](reports/figures/fig2_model_comparison.png)
![Çeşitlilik ve Sadakat Ödünleşimi](reports/figures/fig3_tradeoff_pareto.png)

---

## 5. Kurulum ve Yeniden Üretim Adımları

```bash
# 1. Depoyu klonlayın ve sanal ortamı kurun (Python 3.10+ önerilir)
git clone https://github.com/KeremTancan/Echophobia_NLP_Summary.git
cd Echophobia_NLP_Summary
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Birim ve regresyon testlerini çalıştırın (6 test, 400 referans + 212 baseline denetimi)
python tests/test_pipeline.py

# 3. Modelleri sıfırdan eğitin (GPU önerilir; models_saved/ içine kaydeder)
python src/models/train_seq2seq.py
python src/models/train_mt5.py

# 4. Tam kıyaslama, OOD stres testi, minimal pairs ve decoding ablasyonunu çalıştırın
python src/run_comparison.py

# 5. Grafikleri, canlı CLI demosunu ve TÜBİTAK 2209-A raporunu üretin
python src/visualization.py
python src/demo_interactive.py
python src/build_report.py
```

*(Not: Eğitilmiş model ağırlıkları `models_saved/` büyük ikili dosyalar olduğundan `.gitignore` ile hariç tutulmuştur; yukarıdaki 3. adım komutları ile deterministik `SEED=42` kullanılarak birebir yeniden üretilebilir.)*

---

## 6. Proje Klasör Yapısı

```text
Echophobia_NLP_Summary/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── data_generator.py                 # 8 arketipli katmanlı veri kümesi üretici
│   ├── evaluation_results.json           # Doğrulanmış tüm deneysel ölçüm çıktıları
│   ├── raw/telemetry_scenarios_200.json  # 200 senaryo, 400 referans ham derlem
│   └── processed/
│       ├── train.json                    # 136 eğitim senaryosu (17/arketip)
│       ├── val.json                      # 32 doğrulama senaryosu (4/arketip)
│       ├── test.json                     # 32 bağımsız test senaryosu (4/arketip)
│       ├── ood_stress_test.json          # 12 dağılım dışı uç senaryo
│       ├── minimal_pairs_test.json       # 6 hedefli sınama çifti
│       └── role_intros.json              # 6 oyun başı rol başlangıç metni
├── src/
│   ├── text_utils.py                     # Unicode NFC + Türkçe küçük harf + ayrıştırıcı
│   ├── linearizer.py                     # Telemetri -> doğrusal dizi dönüştürücü
│   ├── baseline/rule_based_generator.py  # 8 dallı kural tabanlı başlangıç sistemi
│   ├── models/
│   │   ├── seq2seq_model.py              # Eğitim-only NFC kelime sözlüğü
│   │   ├── pytorch_seq2seq.py            # BiGRU Encoder-Decoder + Bahdanau Attention
│   │   ├── train_seq2seq.py              # Seq2Seq eğitim & çıkarım betiği
│   │   └── train_mt5.py                  # google/mt5-small Adafactor bf16 ince ayar
│   ├── evaluation/
│   │   ├── metrics.py                    # sacrebleu, rouge-score, Distinct-1/2, uzunluk
│   │   └── faithfulness.py               # Sayısal halüsinasyon, omission ve tekrar denetçisi
│   ├── run_comparison.py                 # Uçtan uca deney ve hata analizi motoru
│   ├── visualization.py                  # 5 adet 300-DPI akademik grafik üreticisi
│   ├── demo_interactive.py               # 3 modeli canlı kıyaslayan CLI demosu
│   └── build_report.py                   # TÜBİTAK 2209-A PDF ve DOCX rapor üretici
├── tests/
│   └── test_pipeline.py                  # 6 kapsamlı birim ve regresyon testi
├── notebooks/
│   └── exploration_and_demo.ipynb        # İnteraktif Jupyter Notebook inceleme demosu
├── docs/
│   └── nlp_proje_raporu.md               # Dönem başı proje öneri raporu
└── reports/
    ├── Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf
    ├── Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.docx
    └── figures/                          # Oyun içi ekran görüntüleri + 5 deney grafiği
```
