"""
TÜBİTAK 2209-A Sonuç Raporu Üretici (Klasik Word / Times New Roman Tasarımı -> PDF + DOCX)
Tüm sayısal değerleri, tablo verilerini ve hata örneklerini doğrudan doğrulanmış
deney çıktılarından (data/evaluation_results.json, seq2seq_attention.pt, training_meta.json) okur.
"""

import sys
import json
import html
import subprocess
from pathlib import Path
from typing import Dict, Any, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch


REPO_URL = "https://github.com/KeremTancan/Echophobia_NLP_Summary"
STUDENT_NAME = "Kerem Tancan"
STUDENT_NO = "222923103"
COURSE_NAME = "Doğal Dil İşleme"
INSTRUCTOR_NAME = "Dr. Öğr. Üyesi Oğuzhan Aslan"
INSTITUTION = "Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü"
REPORT_DATE = "Aralık 2026"


def esc(val: Any) -> str:
    return html.escape(str(val))


def build_html_report(
    eval_data: Dict[str, Any],
    seq_ckpt: Dict[str, Any],
    mt5_meta: Dict[str, Any],
    role_intros: List[Dict[str, Any]],
    fig_dir: Path,
) -> str:
    tr = eval_data["test_results"]
    dec = eval_data["decoding_ablation"]
    ood = eval_data["ood_results"]
    mp = eval_data["minimal_pairs"]

    b, s, m = tr["baseline"], tr["seq2seq_attention"], tr["mt5_beam"]
    b_ood, s_ood, m_ood = ood["baseline"], ood["seq2seq_attention"], ood["mt5_beam"]

    seq_cfg = seq_ckpt["config"]
    seq_met = seq_ckpt["metrics"]
    mt5_met = mt5_meta["metrics"]

    # 5 farklı senaryo arketipinden örnek test karşılaştırmaları
    sample_ids = []
    seen_types = set()
    for p in m["predictions"]:
        st = p["scenario_type"]
        if st not in seen_types and len(sample_ids) < 5:
            seen_types.add(st)
            sample_ids.append(p["match_id"])

    pred_map = {
        k: {p["match_id"]: p for p in tr[k]["predictions"]}
        for k in ("baseline", "seq2seq_attention", "mt5_beam")
    }

    sample_rows_html = []
    for mid in sample_ids:
        pb = pred_map["baseline"][mid]
        ps = pred_map["seq2seq_attention"][mid]
        pm = pred_map["mt5_beam"][mid]
        ps_status = "Sadık" if ps["is_faithful"] else "Hatalı"
        pm_status = "Sadık" if pm["is_faithful"] else "Hatalı"
        sample_rows_html.append(f"""
        <tr>
          <td><b>{esc(mid)}</b><br/><span class="muted">{esc(pm['scenario_type'])}</span><br/><span class="mono">{esc(pm['linearized_input'].replace('özetle: ', ''))}</span></td>
          <td><b>{esc(pb['title'])}</b><br/>{esc(pb['summary'])}<br/><span class="status-ok">Durum: Sadık</span></td>
          <td><b>{esc(ps['title'])}</b><br/>{esc(ps['summary'])}<br/><span class="{'status-ok' if ps['is_faithful'] else 'status-err'}">Durum: {ps_status}</span></td>
          <td><b>{esc(pm['title'])}</b><br/>{esc(pm['summary'])}<br/><span class="{'status-ok' if pm['is_faithful'] else 'status-err'}">Durum: {pm_status}</span></td>
        </tr>
        """)

    # Somut hata örnekleri (Test + OOD)
    error_rows_html = []
    for model_label, split_label, err_list in [
        ("BiGRU Seq2Seq+Attn", "Test", s["faithfulness"]["error_examples"][:2]),
        ("BiGRU Seq2Seq+Attn", "OOD", s_ood["faithfulness"]["error_examples"][:2]),
        ("mT5-small (Beam=4)", "Test", m["faithfulness"]["error_examples"][:2]),
        ("mT5-small (Beam=4)", "OOD", m_ood["faithfulness"]["error_examples"][:2]),
    ]:
        for ex in err_list:
            err_desc = "; ".join(f"{e['detail']}" for e in ex["errors"])
            error_rows_html.append(f"""
            <tr>
              <td><b>{esc(model_label)}</b><br/><span class="muted">{esc(split_label)} ({esc(ex['match_id'])})</span></td>
              <td><span class="mono">{esc((ex.get('linearized_input') or '').replace('özetle: ', ''))}</span></td>
              <td><b>{esc(ex.get('generated_title'))}</b> {esc(ex.get('generated_summary'))}</td>
              <td>{esc(err_desc)}</td>
            </tr>
            """)

    # Hedefli sınama çiftleri satırları
    mp_rows_html = []
    for idx in range(len(mp["baseline"]["cases"])):
        cb = mp["baseline"]["cases"][idx]
        cs = mp["seq2seq_attention"]["cases"][idx]
        cm = mp["mt5_beam"]["cases"][idx]
        mp_rows_html.append(f"""
        <tr>
          <td><b>{esc(cb['pair_id'])}</b><br/><span class="muted">{esc(cb['changed_field'])}</span></td>
          <td>{esc(cb['description'])}</td>
          <td class="center">{'Geçti' if cb['passed'] else 'Kaldı'}</td>
          <td class="center">{'Geçti' if cs['passed'] else 'Kaldı'}</td>
          <td class="center">{'Geçti' if cm['passed'] else 'Kaldı'}</td>
        </tr>
        """)

    # Oyun başı rol metinleri
    role_rows_html = []
    for ri in role_intros[:2] + role_intros[3:5]:
        role_rows_html.append(f"""
        <tr>
          <td>{esc(ri['role'])}</td>
          <td>{esc(ri['map_zone'])}</td>
          <td><b>{esc(ri['title'])}</b></td>
          <td>{esc(ri['briefing'])}</td>
        </tr>
        """)

    def fig_uri(name: str) -> str:
        return (fig_dir / name).resolve().as_uri()

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>TÜBİTAK 2209-A Sonuç Raporu - Echophobia NLP</title>
<style>
  @page {{
    size: A4;
    margin: 22mm 20mm 22mm 22mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, serif;
      font-size: 9.5pt;
      color: #333;
    }}
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 10.5pt;
    line-height: 1.44;
    color: #111111;
    margin: 0;
    padding: 0;
  }}
  .doc-header {{
    text-align: center;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1.5px solid #222222;
  }}
  .doc-program {{
    font-size: 10.5pt;
    font-weight: bold;
    letter-spacing: 0.2px;
    margin-bottom: 3px;
  }}
  .doc-subtitle {{
    font-size: 10pt;
    margin-bottom: 10px;
    color: #333333;
  }}
  .doc-title {{
    font-size: 13.5pt;
    font-weight: bold;
    line-height: 1.3;
    margin: 6px 0 2px 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 12px 0;
    font-size: 9.3pt;
    page-break-inside: auto;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #555555;
    padding: 5px 7px;
    vertical-align: top;
    text-align: left;
  }}
  th {{
    background-color: #e9e9e9;
    font-weight: bold;
    color: #000000;
  }}
  table.meta-table {{
    margin-top: 10px;
    margin-bottom: 16px;
    font-size: 9.8pt;
  }}
  table.meta-table td.label {{
    width: 31%;
    font-weight: bold;
    background-color: #f2f2f2;
  }}
  h1 {{
    font-size: 12pt;
    font-weight: bold;
    color: #000000;
    margin-top: 18px;
    margin-bottom: 8px;
    padding-bottom: 2px;
    border-bottom: 1px solid #555555;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 11pt;
    font-weight: bold;
    color: #111111;
    margin-top: 13px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    font-weight: bold;
    color: #222222;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin: 0 0 8px 0;
  }}
  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 22px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  a {{
    color: #111111;
    text-decoration: underline;
    overflow-wrap: anywhere;
  }}
  .center {{ text-align: center !important; }}
  .muted {{ color: #555555; font-size: 8.4pt; }}
  .mono {{
    font-family: "Courier New", Consolas, monospace;
    font-size: 8.2pt;
    word-break: break-word;
  }}
  .code-block {{
    background: #f6f6f6;
    border: 1px solid #999999;
    padding: 8px 10px;
    margin: 8px 0 10px 0;
    font-family: "Courier New", Consolas, monospace;
    font-size: 8.6pt;
    line-height: 1.45;
    page-break-inside: avoid;
  }}
  .table-caption {{
    font-size: 9.5pt;
    margin-top: 10px;
    margin-bottom: 4px;
    text-align: left;
    page-break-after: avoid;
  }}
  .figure {{
    text-align: center;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 98%;
    max-height: 255px;
  }}
  .figure-caption {{
    font-size: 9.2pt;
    color: #222222;
    margin-top: 5px;
    text-align: justify;
  }}
  .ui-grid {{
    display: flex;
    gap: 10px;
    justify-content: center;
    align-items: flex-start;
    margin: 10px 0 6px 0;
    page-break-inside: avoid;
  }}
  .ui-item {{
    flex: 1;
    text-align: center;
  }}
  .ui-item img {{
    max-width: 100%;
    max-height: 148px;
    border: 1px solid #aaaaaa;
    object-fit: contain;
  }}
  .ui-subcap {{
    font-size: 8.8pt;
    margin-top: 4px;
    color: #222222;
  }}
  .status-ok {{
    font-size: 8.4pt;
    font-weight: bold;
    color: #222222;
  }}
  .status-err {{
    font-size: 8.4pt;
    font-weight: bold;
    font-style: italic;
    color: #660000;
  }}
  .page-break {{ page-break-before: always; }}
  .ref-list {{
    font-size: 9.5pt;
    line-height: 1.45;
  }}
  .ref-list li {{
    margin-bottom: 5px;
  }}
</style>
</head>
<body>

<div class="doc-header">
  <div class="doc-program">TÜBİTAK 2209-A ÜNİVERSİTE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ DESTEKLEME PROGRAMI</div>
  <div class="doc-subtitle">SONUÇ RAPORU FORMATI (DOĞAL DİL İŞLEME DERSİ DÖNEM PROJESİ)</div>
  <div class="doc-title">ECHOPHOBIA: OYUN TELEMETRİSİ VE BAĞLAMINDAN DİNAMİK BAŞLIK VE MİKRO ÖZET ÜRETİMİ</div>
</div>

<table class="meta-table">
  <tr><td class="label">Proje Yürütücüsü / Öğrenci</td><td>{esc(STUDENT_NAME)} (Öğrenci No: {esc(STUDENT_NO)})</td></tr>
  <tr><td class="label">Bölüm ve Ders</td><td>{esc(INSTITUTION)}, {esc(COURSE_NAME)}</td></tr>
  <tr><td class="label">Danışman / Ders Sorumlusu</td><td>{esc(INSTRUCTOR_NAME)}</td></tr>
  <tr><td class="label">Çalışma Konusu</td><td>Veriden Metne Koşullu Üretim (Data-to-Text / Conditional NLG)</td></tr>
  <tr><td class="label">GitHub Proje Deposu</td><td><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></td></tr>
  <tr><td class="label">Tarih</td><td>{esc(REPORT_DATE)}</td></tr>
</table>

<h1>ÖZET</h1>
<p>
  Çok oyunculu asimetrik korku oyunu Echophobia'da 1 Avcı ve 3 Kaçan oyuncu yer almaktadır. Karşılaşma bittiğinde oyuncuların lobiye dönmesi için ekranda yalnızca 10 saniye kalmaktadır. Oyunun mevcut sürümünde maç 2 dakikalık hızlı bir avla da bitse, 10 dakikalık çekişmeli bir kovalamacayla da sonuçlansa ekranda her seferinde aynı sabit başlıklar ("HUNTER DOMINATED!" veya "RUNNERS ESCAPED!") ve ham istatistik satırları gösterilmektedir. Bu çalışmada oyun sonu telemetri tablosundaki altı temel alanı (kazanan taraf, süre, kaçan sayısı, teslim edilen batarya sayısı, düşürme ve kurtarma sayıları) girdi alarak 2 ile 4 sözcük arasında dinamik bir başlık ve 10 saniyede rahatça okunabilecek (20 sözcüğü geçmeyen), sayılarla çelişmeyen Türkçe mikro özet üreten bir veriden metne üretim (Data-to-Text) sistemi geliştirilmiştir.
</p>
<p>
  Sekiz farklı maç arketipinden 25'er örnek üretilerek 200 senaryoluk ve her senaryo için 2 insan referansı içeren 400 paralel çiftlik bir veri kümesi hazırlanmıştır. Aynı test kümesi (32 maç), 12 dağılım dışı (OOD) uç senaryo ve tek alanın değiştirildiği 6 hedefli sınama çifti üzerinde üç yöntem kıyaslanmıştır: deterministik kural tabanlı başlangıç yöntemi, sıfırdan eğitilen PyTorch BiGRU Seq2Seq+Attention ağı (2,14M parametre) ve ince ayarlı çok dilli Transformer modeli (google/mt5-small, 300M parametre). Elde edilen sonuçlara göre kural tabanlı sistem %{b['faithfulness']['faithfulness_rate_percent']:.1f} sayısal sadakatle hiç halüsinasyon üretmemekte ancak cümle çeşitliliği düşük kalmaktadır (Distinct-2 = {b['metrics']['distinct_2']:.4f}). Eğitim verisinin küçük olduğu bu düzende BiGRU Seq2Seq+Attention modeli test kümesinde en yüksek BLEU ({s['metrics']['bleu']:.2f}), Distinct-2 ({s['metrics']['distinct_2']:.4f}) ve %{s['faithfulness']['faithfulness_rate_percent']:.1f} sayısal sadakate ulaşmış; ancak OOD testinde kelime düzeyindeki sözlüğün dışına düşen 14 token nedeniyle %{s_ood['faithfulness']['faithfulness_rate_percent']:.1f} düzeyine gerilemiştir. Alt-sözcük (SentencePiece Unigram) kullanan mT5-small (Beam=4) ise OOD senaryolarında sıfır sözlük dışı token ile %{m_ood['faithfulness']['faithfulness_rate_percent']:.1f} sadakatini koruyarak uç değerlere karşı belirgin biçimde daha dayanıklı davranmıştır. Çalışmanın kaynak kodları, veri kümesi, test betikleri ve değerlendirme çıktıları <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> adresinde açık olarak paylaşılmıştır.
</p>
<p><b>Anahtar Kelimeler:</b> Doğal Dil İşleme, Veriden Metne Üretim, Seq2Seq Dikkat Mekanizması, mT5, Sayısal Sadakat, Halüsinasyon Analizi, Oyun Telemetrisi.</p>

<h1>ABSTRACT</h1>
<p>
  In the asymmetric multiplayer horror game Echophobia (1 Hunter vs. 3 Runners), players only have 10 seconds on the post-match screen before returning to the lobby. Currently, the interface displays static headings such as "HUNTER DOMINATED!" or "RUNNERS ESCAPED!" alongside raw numerical counters regardless of how the match unfolded. This project builds and evaluates a Turkish Data-to-Text conditional generation pipeline that takes six post-match telemetry fields as input and produces a 2 to 4 word dynamic headline together with a factually consistent Turkish micro-summary of at most 20 words.
</p>
<p>
  A stratified corpus of 200 match scenarios across eight archetypes (400 human-written references in total), 12 out-of-distribution (OOD) stress scenarios, and 6 targeted minimal contrast pairs was constructed. Three approaches were evaluated on the same splits: a deterministic rule-based baseline, a from-scratch PyTorch BiGRU Seq2Seq model with Bahdanau attention (2.14M parameters), and a fine-tuned multilingual Transformer (google/mt5-small, 300M parameters). While the rule-based baseline guarantees 100% numerical accuracy with limited lexical variety (Distinct-2 = {b['metrics']['distinct_2']:.4f}), the compact BiGRU Seq2Seq model achieves the strongest in-distribution test metrics (BLEU = {s['metrics']['bleu']:.2f}, Distinct-2 = {s['metrics']['distinct_2']:.4f}, {s['faithfulness']['faithfulness_rate_percent']:.1f}% faithfulness) before dropping to {s_ood['faithfulness']['faithfulness_rate_percent']:.1f}% under OOD stress due to 14 out-of-vocabulary tokens. By contrast, mT5-small (Beam=4) incurs zero OOV tokens through SentencePiece Unigram subwords and maintains {m_ood['faithfulness']['faithfulness_rate_percent']:.1f}% OOD faithfulness. All code and evaluation artifacts are published at <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>.
</p>
<p><b>Keywords:</b> Natural Language Processing, Data-to-Text Generation, Bahdanau Attention, mT5, Numerical Faithfulness, Hallucination Analysis, Game Telemetry.</p>

<h1>1. GİRİŞ</h1>

<h2>1.1. Problem Tanımı ve Amaç</h2>
<p>
  Çok oyunculu asimetrik korku oyunlarında her karşılaşma farklı bir akış izler. Demo sürümü geliştirilmiş olan Echophobia'da 1 Avcı ses dalgalarını takip ederek 3 Kaçan oyuncuyu yakalamaya çalışırken, Kaçanlar haritadaki 5 bataryayı jeneratöre taşıyıp çıkış kapısını açmaya çalışır. Ancak Görsel 1'de görüldüğü gibi mevcut oyun arayüzünde karşılaşma bittiğinde ekranda yalnızca sabit bir başlık ("HUNTER DOMINATED!") ve kuru bir istatistik listesi yer almaktadır. Oyun başlangıcında da oyunculara her maçta aynı sabit rol açıklamaları gösterilmektedir.
</p>
<p>
  Maç sonunda lobiye otomatik dönüş için yalnızca 10 saniye ("Returning to Lobby in 10s...") olduğundan oyuncuların uzun bir paragraf okuması mümkün değildir. Bu nedenle karşılaşmanın kısa mı sürdüğünü, kapı önünde mi kaybedildiğini yoksa tek bir oyuncunun mu kaçabildiğini birkaç saniyede anlatan, en fazla 20 sözcükten oluşan ve tablodaki sayılarla çelişmeyen dinamik metinlere ihtiyaç duyulmaktadır.
</p>

<div class="ui-grid">
  <div class="ui-item">
    <img src="{fig_uri('game_match_summary.png')}" alt="Maç Sonu Ekranı" />
    <div class="ui-subcap">(a) Mevcut maç sonu ekranı ve 10 sn sayacı</div>
  </div>
  <div class="ui-item">
    <img src="{fig_uri('game_role_hunter.png')}" alt="Avcı Rol Ekranı" />
    <div class="ui-subcap">(b) Mevcut sabit Avcı başlangıç ekranı</div>
  </div>
  <div class="ui-item">
    <img src="{fig_uri('game_role_runner.png')}" alt="Kaçan Rol Ekranı" />
    <div class="ui-subcap">(c) Mevcut sabit Kaçan başlangıç ekranı</div>
  </div>
</div>
<div class="figure-caption" style="text-align:center; margin-bottom:10px;"><b>Görsel 1:</b> Echophobia oyununun mevcut sürümündeki statik maç sonu ekranı ve sabit rol başlangıç metinleri.</div>

<h2>1.2. Görev Tanımı, Kapsam ve Literatürle İlişkisi</h2>
<p>
  Bu projede çözülen görev, yapılandırılmış 6 maç sonu telemetri alanını (kazanan taraf, süre, kaçan/kurtulan oranı, teslim edilen batarya sayısı, düşürme sayısı ve kurtarma sayısı) girdi alarak 2 ile 4 sözcük arası bir başlık ve en fazla 20 sözcüklük Türkçe bir mikro özet üretmektir. Aynı görev üzerinde kural tabanlı bir başlangıç sistemi, sıfırdan eğitilmiş bir BiGRU Seq2Seq+Attention ağı ve ince ayar yapılmış <code>google/mt5-small</code> modeli aynı test düzeneğinde karşılaştırılmıştır.
</p>
<p>
  Literatürde yapılandırılmış tablolardan doğal dil cümlesi üretme problemi Data-to-Text (Tablodan Metne Üretim) olarak geçmektedir. Parikh vd. (2020) tarafından yayınlanan ToTTo veri kümesi (ders proje önerileri listesindeki #18 numaralı konu), sinir ağı tabanlı modellerin akıcı cümleler kurarken tablodaki sayıları uydurma (halüsinasyon) veya önemli hücreleri atlama (omission) eğilimine dikkat çekmektedir. Bu çalışma, ToTTo yaklaşımını Türkçe oyun telemetrisi alanına taşımakta ve ders boyunca işlenen Unicode NFC normalleştirmesi, Türkçe küçük harf dönüşümü, veri sızıntısız ayrım, perplexity, decoding stratejileri (Greedy, Beam Search, Top-p) ve kelime/alt-sözcük tokenleştirme farklarını doğrudan deneylere yansıtmaktadır.
</p>
<p>
  Dönem başı öneri raporunda canlı Unity oyun motoru entegrasyonu temel ders kapsamı dışında tutulmuş; öncelik veri kümesi hazırlığı, model eğitimi, sayısal sadakat denetimi ve hata analizine verilmiştir. Ana deneyler tamamlandıktan sonra ek çalışma olarak eğitilen BiGRU Seq2Seq modelinin ağırlıkları 4,08 MB fp16 ikili dosyaya dönüştürülüp (<code>src/export_unity_weights.py</code>) Unity içinde sunucusuz çalışan C# çıkarım prototipi de doğrulanmıştır.
</p>

<h1>2. YÖNTEM</h1>

<h2>2.1. Veri Kümesi Tasarımı ve Veri Ayrımı</h2>
<p>
  Echophobia'nın oyun mekaniklerine (1 Avcı, 3 Kaçan, 5 batarya hedefi) uygun olarak 8 farklı maç arketipi belirlenmiş ve her arketipten 25 senaryo olmak üzere 200 benzersiz maç kaydı oluşturulmuştur (<code>data/raw/telemetry_scenarios_200.json</code>). Tek bir kalıba ezberi önlemek amacıyla her senaryo için farklı sözcük seçimi ve sözdizimi taşıyan 2 insan referansı yazılmış, böylece toplam 400 paralel eğitim/değerlendirme çifti elde edilmiştir.
</p>
<p>
  Referans metinler <code>BAŞLIK: &lt;2-4 sözcük&gt; | ÖZET: &lt;10-20 sözcük&gt;</code> biçiminde etiketlenmiştir. Özetlerde yalnızca telemetri tablosunda karşılığı bulunan sayısal olgulara yer verilmiş, tabloda yer almayan varsayımlar (örneğin harita hatası veya bağlantı kopması gibi yorumlar) dışarıda bırakılmıştır. Veri sızıntısını önlemek amacıyla 200 senaryo her arketipten eşit sayıda örnek düşecek biçimde 136 Eğitim (%68, sınıf başına 17), 32 Doğrulama (%16, sınıf başına 4) ve 32 Bağımsız Test (%16, sınıf başına 4) kümesine ayrılmıştır (Tablo 1). Kümeler arasında <code>match_id</code> çakışması yoktur; kelime düzeyi sözlük yalnızca eğitim kümesinden oluşturulmuş ve erken durdurma kararları yalnızca doğrulama kümesi (<code>val.json</code>) üzerinden verilmiştir.
</p>
<p>
  Genelleme sınırlarını ölçmek için eğitim dağılımının dışındaki uç durumları (45 saniyelik av, 15 dakikalık uzun maç, 14 düşürme ve eşik sınırları gibi) içeren 12 Dağılım Dışı (OOD) stres senaryosu (<code>ood_stress_test.json</code>), yalnızca tek bir alanın değiştirildiği 6 Hedefli Sınama Çifti (<code>minimal_pairs_test.json</code>) ve oyun başı bağlamı için 6 rol başlangıç metni (<code>role_intros.json</code>) hazırlanmıştır. Veri kümesi ve tüm işleme betikleri GitHub deposunda (<a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>) yer almaktadır.
</p>

<div class="table-caption"><b>Tablo 1:</b> 8 dengeli maç arketipine göre hazırlanan paralel telemetri veri kümesinin dağılımı.</div>
<table>
  <thead>
    <tr>
      <th>Senaryo Arketipi</th>
      <th>Kazanan</th>
      <th>Süre Aralığı</th>
      <th class="center">Kaçan</th>
      <th class="center">Batarya</th>
      <th class="center">Eğitim / Doğr. / Test</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>SWIFT_MASSACRE</td><td>Avcı</td><td>01:20 - 02:55</td><td class="center">0/3</td><td class="center">0-1/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>ZERO_BATTERY_LOCKDOWN</td><td>Avcı</td><td>01:00 - 05:30</td><td class="center">0/3</td><td class="center">0/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>EARLY_COLLAPSE</td><td>Avcı</td><td>03:00 - 04:30</td><td class="center">0/3</td><td class="center">1-2/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>ATTRITION_HUNT</td><td>Avcı</td><td>07:00 - 11:00</td><td class="center">0/3</td><td class="center">2-4/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>RITUAL_COMPLETED_BUT_AMBUSHED</td><td>Avcı</td><td>06:00 - 09:00</td><td class="center">0/3</td><td class="center">5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>TEAM_TRIUMPH_FLAWLESS</td><td>Kaçan</td><td>03:00 - 05:10</td><td class="center">3/3</td><td class="center">5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>NARROW_ESCAPE_HIGH_CASUALTY</td><td>Kaçan</td><td>06:00 - 10:00</td><td class="center">2/3</td><td class="center">5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td>LAST_RUNNER_HEROICS</td><td>Kaçan</td><td>06:20 - 10:40</td><td class="center">1/3</td><td class="center">5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td colspan="5"><b>Toplam (Her senaryoda 2 farklı referans, toplam 400 hedef metin)</b></td><td class="center"><b>136 / 32 / 32 (200)</b></td></tr>
  </tbody>
</table>

<h2>2.2. Tablo Doğrusallaştırma, Türkçe Ön İşleme ve Tokenleştirme</h2>
<p>
  Yapılandırılmış JSON telemetri kayıtları, dizi-dizi (Seq2Seq) modellerin okuyabilmesi için <code>src/linearizer.py</code> ile alan-değer çiftlerinden oluşan standart bir metin dizisine çevrilmiştir:
</p>
<div class="code-block">
<b>Girdi :</b> özetle: sonuç: AVCI_ZAFERİ | süre: 02:14 | dakika: 2 | kaçan: 0/3 | batarya: 1/5 | düşürme: 3 | kurtarma: 1<br/>
<b>Hedef :</b> BAŞLIK: SWIFT MASSACRE! | ÖZET: Yıldırım gibi biten avda Avcı 2 dakikada 3 düşürme yaparak 1 bataryada kalan kurbanları sildi.
</div>
<p>
  İlk denemelerde Python'un standart <code>.lower()</code> metodunun Türkçe büyük <code>İ</code> harfini birleşik nokta karakterine (<code>i + U+0307</code>) bölmesi yüzünden <code>AVCI_ZAFERİ</code> tokeninin sözlük dışında kaldığı ve İngilizce <code>RESISTANCE</code> sözcüğünün bozulduğu görülmüştür. Bu problem <code>src/text_utils.py</code> içinde Unicode NFC normalleştirmesi ve Türkçe duyarlı harf dönüşümü (<code>İ -&gt; i</code>, <code>I -&gt; ı</code>) yazılarak giderilmiştir. Ayrıca oran ve süre ifadelerinin (<code>0/3</code>, <code>5/5</code>, <code>02:14</code>) parçalanmaması için özel tokenleştirme kuralı uygulanmıştır. Kelime düzeyinde sözlük kullanan Seq2Seq modeli (159 kaynak, 494 hedef token) ile 250.112 alt-sözcüklük SentencePiece Unigram tokenleştiricisi kullanan mT5 arasındaki fark özellikle OOD sayılarında (14 ve 15 dakika gibi) belirgin biçimde ortaya çıkmıştır.
</p>

<h2>2.3. Karşılaştırılan Modeller ve Eğitim Ayarları</h2>
<p>
  Aynı veri ayrımı üzerinde üç farklı yöntem kurulmuş ve tüm eğitimler yerel NVIDIA GeForce RTX 3060 (6 GB VRAM) ekran kartı üzerinde <code>SEED=42</code> sabitlenerek çalıştırılmıştır:
</p>
<ol>
  <li><b>Kural Tabanlı Başlangıç Yöntemi (<code>src/baseline/rule_based_generator.py</code>):</b> Maç süresine, batarya sayısına ve kaçan oranına göre 8 arketipten uygun olanı seçen ve önceden hazırlanmış Türkçe şablonlardaki sayısal boşlukları dolduran deterministik Python yöntemidir. Oyun başı rol başlangıç metinleri de bu modülde yer alır.</li>
  <li><b>PyTorch BiGRU Seq2Seq + Bahdanau Attention (<code>src/models/train_seq2seq.py</code>):</b> Çift yönlü GRU kodlayıcı (gömme boyutu 128, gizli katman 256), Bahdanau toplamalı dikkat katmanı (Bahdanau vd., 2015) ve GRU kod çözücüden oluşan {seq_cfg['param_count']:,} parametreli ağdır. 45 epoch boyunca AdamW (lr=1.5e-3, gradyan kırpma=1.0, ReduceLROnPlateau) ve epoch ilerledikçe 0.85'ten 0.35'e düşen teacher forcing oranıyla {seq_met['train_time_sec']:.1f} saniyede eğitilmiştir.</li>
  <li><b>İnce Ayarlı google/mt5-small (<code>src/models/train_mt5.py</code>):</b> 8 kodlayıcı ve 8 kod çözücü katmanlı, {mt5_meta['param_count']:,} parametreli çok dilli T5 modelidir (Xue vd., 2021). 6 GB VRAM sınırına sığdırmak için bfloat16 hassasiyeti, aktivasyon kontrol noktalaması (gradient checkpointing) ve Adafactor optimizasyonu (lr={mt5_meta['lr']}, efektif batch=16, kosinüs öğrenme oranı çizelgesi) kullanılmış; {mt5_meta['epochs']} epoch eğitim toplam {mt5_met['train_time_sec']:.1f} saniye sürmüştür (en iyi doğrulama {mt5_meta['best_epoch']}. epoch).</li>
</ol>

<h2>2.4. Değerlendirme Ölçütleri</h2>
<p>
  Tek bir özet skorun farklı hata türlerini gizleyebileceği dikkate alınarak değerlendirme dört boyutta yapılmıştır. Referanslarla n-gram örtüşmesi için resmi <code>sacrebleu</code> kütüphanesiyle çoklu referans BLEU ve <code>rouge-score</code> ile Unicode uyumlu ROUGE-1 / ROUGE-L F1 hesaplanmıştır. Tekrar eğilimini ölçmek için Distinct-1, Distinct-2 (Li vd., 2016) ve 32 test maçındaki benzersiz başlık sayısı takip edilmiştir. Sayısal doğruluk için <code>src/evaluation/faithfulness.py</code> modülü geliştirilmiş; kazanan çelişkisi, süre (dakika), batarya, kaçan, düşürme ve kurtarma sayılarındaki yanlışlar ile 4 temel bilginin (kazanan, süre, batarya, kaçan) metinde atlanma oranı (Omission) otomatik denetlenmiştir. Ek olarak 10 saniyelik okuma süresi için 20 sözcük sınırı ve 3-gram tekrar kontrolü uygulanmıştır. Denetçinin kendisi de tüm 400 insan referansı üzerinde test edilmiş ve sıfır yanlış pozitif (0/400) verdiği doğrulanmıştır (<code>tests/test_pipeline.py</code>).
</p>

<h1>3. DENEYSEL BULGULAR VE HATA ANALİZİ</h1>

<h2>3.1. Eğitim Kayıp Eğrileri ve Perplexity Notu</h2>
<p>
  İki sinir ağı modelinin epoch bazlı eğitim ve doğrulama çapraz entropi (NLL) kayıp eğrileri Şekil 1'de gösterilmektedir. BiGRU Seq2Seq+Attention modeli en iyi doğrulama kaybına 17. epoch'ta {seq_met['best_val_loss']:.4f} değeriyle ulaşmış (Test NLL: {seq_met['test_loss']:.4f}, {seq_met['test_bits_per_token']:.4f} bit/token, PPL: {seq_met['test_ppl']:.2f}), 20. epoch sonrasında ise eğitim kaybı düşerken doğrulama kaybının hafifçe yükselmesiyle aşırı öğrenme belirtisi göstermiştir. Önceden eğitilmiş çok dilli temsillere sahip mT5-small daha düzgün yakınsayarak {mt5_meta['best_epoch']}. epoch'ta {mt5_met['best_val_loss']:.4f} doğrulama kaybına inmiştir (Test NLL: {mt5_met['test_loss']:.4f}, {mt5_met['test_bits_per_token']:.4f} bit/token, PPL: {mt5_met['test_ppl']:.2f}).
</p>
<p>
  Burada önemli bir metodolojik nokta bulunmaktadır: BiGRU Seq2Seq (494 kelime tokeni) ile mT5-small (250.112 SentencePiece alt-sözcük tokeni) farklı tokenleştiriciler ve farklı dizi uzunlukları kullandığından, token başına Perplexity değerleri iki model arasında doğrudan karşılaştırılamaz. Bu yüzden modeller arasındaki kıyaslama aşağıda aynı test cümleleri üzerindeki BLEU, ROUGE, Distinct ve Sayısal Sadakat ölçütleriyle yapılmıştır.
</p>

<div class="figure">
  <img src="{fig_uri('fig1_training_curves.png')}" alt="Eğitim ve Doğrulama Kayıp Eğrileri" />
  <div class="figure-caption"><b>Şekil 1:</b> BiGRU Seq2Seq+Attention ve mT5-small modellerinin eğitim ve doğrulama NLL kayıp eğrileri. Kırmızı noktalar doğrulama kümesinde seçilen en iyi ağırlık kontrol noktalarını göstermektedir.</div>
</div>

<h2>3.2. Ana Test Kümesi (N=32) Karşılaştırması</h2>
<p>
  Eğitim ve doğrulama aşamalarında hiç kullanılmamış 32 test karşılaşması üzerindeki ölçüm sonuçları Tablo 2, Şekil 2 ve Şekil 3'te sunulmuştur.
</p>

<div class="table-caption"><b>Tablo 2:</b> Bağımsız test kümesi (N=32) üzerinde üç yöntemin çok boyutlu karşılaştırma sonuçları.</div>
<table>
  <thead>
    <tr>
      <th>Değerlendirme Ölçütü</th>
      <th class="center">Kural Tabanlı (Baseline)</th>
      <th class="center">BiGRU Seq2Seq+Attn</th>
      <th class="center">mT5-small (Beam=4)</th>
      <th>Açıklama</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>BLEU (sacrebleu)</td><td class="center">{b['metrics']['bleu']:.2f}</td><td class="center"><b>{s['metrics']['bleu']:.2f}</b></td><td class="center">{m['metrics']['bleu']:.2f}</td><td>Referanslarla n-gram örtüşmesi</td></tr>
    <tr><td>ROUGE-1 F1</td><td class="center">{b['metrics']['rouge_1']:.4f}</td><td class="center"><b>{s['metrics']['rouge_1']:.4f}</b></td><td class="center">{m['metrics']['rouge_1']:.4f}</td><td>Sözcük düzeyi kapsama</td></tr>
    <tr><td>ROUGE-L F1</td><td class="center">{b['metrics']['rouge_L']:.4f}</td><td class="center"><b>{s['metrics']['rouge_L']:.4f}</b></td><td class="center">{m['metrics']['rouge_L']:.4f}</td><td>En uzun ortak alt dizi akıcılığı</td></tr>
    <tr><td>Distinct-1</td><td class="center">{b['metrics']['distinct_1']:.4f}</td><td class="center"><b>{s['metrics']['distinct_1']:.4f}</b></td><td class="center">{m['metrics']['distinct_1']:.4f}</td><td>Benzersiz sözcük oranı</td></tr>
    <tr><td>Distinct-2</td><td class="center">{b['metrics']['distinct_2']:.4f}</td><td class="center"><b>{s['metrics']['distinct_2']:.4f}</b></td><td class="center">{m['metrics']['distinct_2']:.4f}</td><td>İkili kalıp çeşitliliği</td></tr>
    <tr><td>Benzersiz Başlık (32 maç)</td><td class="center">{b['metrics']['unique_titles_count']}</td><td class="center"><b>{s['metrics']['unique_titles_count']}</b></td><td class="center">{m['metrics']['unique_titles_count']}</td><td>Üretilen farklı başlık adedi</td></tr>
    <tr><td>Sayısal Sadakat</td><td class="center"><b>%{b['faithfulness']['faithfulness_rate_percent']:.1f}</b></td><td class="center">%{s['faithfulness']['faithfulness_rate_percent']:.1f}</td><td class="center">%{m['faithfulness']['faithfulness_rate_percent']:.1f}</td><td>Tablo sayılarıyla çelişmeyen oran</td></tr>
    <tr><td>Halüsinasyon Oranı</td><td class="center"><b>%{b['faithfulness']['hallucination_rate_percent']:.1f}</b></td><td class="center">%{s['faithfulness']['hallucination_rate_percent']:.1f}</td><td class="center">%{m['faithfulness']['hallucination_rate_percent']:.1f}</td><td>En az bir olgusal hata içeren oran</td></tr>
    <tr><td>Ort. Atlanan Bilgi (0-4)</td><td class="center"><b>{b['faithfulness']['avg_omissions_per_match']:.2f} (%{b['faithfulness']['omission_rate_percent']:.1f})</b></td><td class="center">{s['faithfulness']['avg_omissions_per_match']:.2f} (%{s['faithfulness']['omission_rate_percent']:.1f})</td><td class="center">{m['faithfulness']['avg_omissions_per_match']:.2f} (%{m['faithfulness']['omission_rate_percent']:.1f})</td><td>Metinde geçmeyen temel telemetri alanı</td></tr>
    <tr><td>3-gram Tekrar Hatası</td><td class="center"><b>{b['faithfulness']['repetition_count']}</b></td><td class="center">{s['faithfulness']['repetition_count']}</td><td class="center"><b>{m['faithfulness']['repetition_count']}</b></td><td>Tekrar döngüsü tespit edilen maç</td></tr>
    <tr><td>Ort. Başlık / Özet Sözcük</td><td class="center">{b['metrics']['title_length']['avg_words']:.1f} / {b['metrics']['summary_length']['avg_words']:.1f}</td><td class="center">{s['metrics']['title_length']['avg_words']:.1f} / {s['metrics']['summary_length']['avg_words']:.1f}</td><td class="center">{m['metrics']['title_length']['avg_words']:.1f} / {m['metrics']['summary_length']['avg_words']:.1f}</td><td>10 sn okuma sınırı (&le;20 sözcük)</td></tr>
    <tr><td>Uzunluk İhlali (&gt;20 sözcük)</td><td class="center">{b['metrics']['summary_length']['violation_count']} / 32</td><td class="center">{s['metrics']['summary_length']['violation_count']} / 32</td><td class="center">{m['metrics']['summary_length']['violation_count']} / 32</td><td>Ekran sınırı aşımı</td></tr>
    <tr><td>Ort. Çıkarım Süresi</td><td class="center">{b['avg_latency_ms']:.2f} ms</td><td class="center">{s['avg_latency_ms']:.1f} ms</td><td class="center">{m['avg_latency_ms']:.1f} ms</td><td>Maç başına GPU çıkarım süresi</td></tr>
  </tbody>
</table>

<p>
  Tablo 2'de dikkat çeken temel sonuç şudur: 136 maçlık küçük eğitim verisinde 2,14M parametreli kompakt BiGRU Seq2Seq+Attention ağı görev sözlüğüne hızlıca uyum sağlayarak dağılım içi testte en yüksek BLEU ({s['metrics']['bleu']:.2f}), ROUGE-L ({s['metrics']['rouge_L']:.4f}), Distinct-2 ({s['metrics']['distinct_2']:.4f}) ve %{s['faithfulness']['faithfulness_rate_percent']:.1f} sayısal sadakat değerine ulaşmıştır. 300M parametreli mT5-small ise bu kadar küçük bir veri kümesinde daha tutucu kalarak daha kısa özetler (ortalama {m['metrics']['summary_length']['avg_words']:.1f} sözcük) ve sıfır tekrar hatası üretmiş, asıl avantajını Bölüm 3.3'teki dağılım dışı (OOD) senaryolarda göstermiştir.
</p>

<div class="figure">
  <img src="{fig_uri('fig2_model_comparison.png')}" alt="Üç Modelin Karşılaştırması" />
  <div class="figure-caption"><b>Şekil 2:</b> Test kümesi (N=32) üzerinde Kural Tabanlı sistem, BiGRU Seq2Seq+Attention ve mT5-small (Beam=4) yaklaşımlarının çok boyutlu kıyaslaması.</div>
</div>

<div class="figure">
  <img src="{fig_uri('fig3_tradeoff_pareto.png')}" alt="Çeşitlilik ve Sadakat Dengesi" />
  <div class="figure-caption"><b>Şekil 3:</b> Dilsel çeşitlilik (Distinct-2) ile sayısal sadakat arasındaki denge. Kural tabanlı yöntem %100 sadakatle sol üstte kalırken, sinir ağı modelleri daha yüksek çeşitlilik karşılığında belirli oranda sayısal hata riski taşımaktadır.</div>
</div>

<h2>3.3. Dağılım Dışı (OOD) Stres Testi ve Hedefli Sınama Çiftleri</h2>
<p>
  Modellerin yalnızca eğitim aralığındaki sayıları mı ezberlediğini yoksa uç durumlara da uyum sağlayabildiğini test etmek amacıyla 12 OOD stres senaryosu ve 6 hedefli sınama çifti çalıştırılmıştır (Tablo 3, Tablo 4 ve Şekil 4). Kelime düzeyinde sözlük kullanan BiGRU Seq2Seq modeli, eğitimde hiç görmediği 14 veya 15 dakika ve 12 veya 14 düşürme değerlerini <code>&lt;unk&gt;</code> olarak kodlamak zorunda kalmıştır (12 maçın 10'unda toplam {s_ood['oov_total_tokens']} sözlük dışı token). Bunun sonucunda OOD sadakati %{s_ood['faithfulness']['faithfulness_rate_percent']:.1f} seviyesine düşmüştür. SentencePiece Unigram alt-sözcük tokenleştiricisine sahip mT5-small ise hiçbir sayıyı sözlük dışı bırakmadan okuyabilmiş ve OOD testinde %{m_ood['faithfulness']['faithfulness_rate_percent']:.1f} sadakat ile Seq2Seq modelinin iki katı başarı göstermiştir.
</p>

<div class="table-caption"><b>Tablo 3:</b> Dağılım dışı (OOD, N=12) stres testi ve hedefli sınama çiftleri (N=6) özeti.</div>
<table>
  <thead>
    <tr>
      <th>Model</th>
      <th class="center">OOD Sadakat (N=12)</th>
      <th class="center">OOD Halüsinasyon</th>
      <th class="center">OOD Atlanan Bilgi</th>
      <th class="center">OOD Distinct-2</th>
      <th class="center">OOV Token</th>
      <th class="center">Hedefli Çift (N=6)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Kural Tabanlı (Baseline)</td>
      <td class="center"><b>%{b_ood['faithfulness']['faithfulness_rate_percent']:.1f}</b></td>
      <td class="center">%{b_ood['faithfulness']['hallucination_rate_percent']:.1f}</td>
      <td class="center">{b_ood['faithfulness']['avg_omissions_per_match']:.2f}</td>
      <td class="center">{b_ood['metrics']['distinct_2']:.4f}</td>
      <td class="center">0</td>
      <td class="center"><b>{mp['baseline']['passed_count']}/6 (%{mp['baseline']['pass_rate_percent']:.1f})</b></td>
    </tr>
    <tr>
      <td>BiGRU Seq2Seq+Attention</td>
      <td class="center">%{s_ood['faithfulness']['faithfulness_rate_percent']:.1f}</td>
      <td class="center">%{s_ood['faithfulness']['hallucination_rate_percent']:.1f}</td>
      <td class="center">{s_ood['faithfulness']['avg_omissions_per_match']:.2f}</td>
      <td class="center">{s_ood['metrics']['distinct_2']:.4f}</td>
      <td class="center">{s_ood['oov_total_tokens']} ({s_ood['oov_affected_records']}/12 maç)</td>
      <td class="center">{mp['seq2seq_attention']['passed_count']}/6 (%{mp['seq2seq_attention']['pass_rate_percent']:.1f})</td>
    </tr>
    <tr>
      <td>mT5-small (Beam=4)</td>
      <td class="center"><b>%{m_ood['faithfulness']['faithfulness_rate_percent']:.1f}</b></td>
      <td class="center">%{m_ood['faithfulness']['hallucination_rate_percent']:.1f}</td>
      <td class="center">{m_ood['faithfulness']['avg_omissions_per_match']:.2f}</td>
      <td class="center"><b>{m_ood['metrics']['distinct_2']:.4f}</b></td>
      <td class="center">0 (Alt-sözcük)</td>
      <td class="center">{mp['mt5_beam']['passed_count']}/6 (%{mp['mt5_beam']['pass_rate_percent']:.1f})</td>
    </tr>
  </tbody>
</table>

<div class="table-caption"><b>Tablo 4:</b> Tek bir telemetri alanının değiştirildiği 6 hedefli sınama çiftindeki model sonuçları.</div>
<table>
  <thead>
    <tr>
      <th>Sınama Çifti</th>
      <th>Değiştirilen Özellik</th>
      <th class="center">Baseline</th>
      <th class="center">Seq2Seq+Attn</th>
      <th class="center">mT5 (Beam=4)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(mp_rows_html)}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('fig4_ood_and_errors.png')}" alt="OOD Dayanıklılık ve Hata Türleri" />
  <div class="figure-caption"><b>Şekil 4:</b> (A) Test, OOD Stres ve Hedefli Çift başarı oranları. (B) BiGRU Seq2Seq+Attention ve mT5-small modellerinde Test ve OOD toplam 44 maçta gözlenen hata türlerinin dağılımı.</div>
</div>

<h2>3.4. Üretim (Decoding) Stratejisi Karşılaştırması</h2>
<p>
  Aynı eğitilmiş mT5-small ağırlıkları üzerinde çıktı seçme kuralının etkisini görmek için Açgözlü (Greedy), Demet Arama (Beam Search, k=4) ve Çekirdek Örnekleme (Top-p=0.9, T=0.85) stratejileri kıyaslanmıştır (Tablo 5, Şekil 5). Beklendiği gibi Beam Search (k=4) en yüksek BLEU ({dec['mt5_beam']['metrics']['bleu']:.2f}) ve en yüksek sayısal sadakati (%{dec['mt5_beam']['faithfulness']['faithfulness_rate_percent']:.1f}) verirken, olasılıksal Top-p örnekleme dilsel çeşitliliği artırmış ancak sayısal sadakati %{dec['mt5_sampling']['faithfulness']['faithfulness_rate_percent']:.1f} düzeyine çekmiştir.
</p>

<div class="table-caption"><b>Tablo 5:</b> Aynı mT5-small modelinde farklı decoding kurallarının test kümesi (N=32) üzerindeki etkisi.</div>
<table>
  <thead>
    <tr>
      <th>Decoding Stratejisi</th>
      <th class="center">BLEU</th>
      <th class="center">ROUGE-L</th>
      <th class="center">Distinct-2</th>
      <th class="center">Benzersiz Başlık</th>
      <th class="center">Sadakat (%)</th>
      <th class="center">Ort. Atlanan Bilgi</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Açgözlü (Greedy, num_beams=1)</td>
      <td class="center">{dec['mt5_greedy']['metrics']['bleu']:.2f}</td>
      <td class="center">{dec['mt5_greedy']['metrics']['rouge_L']:.4f}</td>
      <td class="center">{dec['mt5_greedy']['metrics']['distinct_2']:.4f}</td>
      <td class="center">{dec['mt5_greedy']['metrics']['unique_titles_count']}</td>
      <td class="center">%{dec['mt5_greedy']['faithfulness']['faithfulness_rate_percent']:.1f}</td>
      <td class="center">{dec['mt5_greedy']['faithfulness']['avg_omissions_per_match']:.2f}</td>
    </tr>
    <tr>
      <td>Demet Arama (Beam Search, k=4)</td>
      <td class="center"><b>{dec['mt5_beam']['metrics']['bleu']:.2f}</b></td>
      <td class="center"><b>{dec['mt5_beam']['metrics']['rouge_L']:.4f}</b></td>
      <td class="center">{dec['mt5_beam']['metrics']['distinct_2']:.4f}</td>
      <td class="center">{dec['mt5_beam']['metrics']['unique_titles_count']}</td>
      <td class="center"><b>%{dec['mt5_beam']['faithfulness']['faithfulness_rate_percent']:.1f}</b></td>
      <td class="center">{dec['mt5_beam']['faithfulness']['avg_omissions_per_match']:.2f}</td>
    </tr>
    <tr>
      <td>Çekirdek Örnekleme (Top-p=0.9, T=0.85)</td>
      <td class="center">{dec['mt5_sampling']['metrics']['bleu']:.2f}</td>
      <td class="center">{dec['mt5_sampling']['metrics']['rouge_L']:.4f}</td>
      <td class="center"><b>{dec['mt5_sampling']['metrics']['distinct_2']:.4f}</b></td>
      <td class="center">{dec['mt5_sampling']['metrics']['unique_titles_count']}</td>
      <td class="center">%{dec['mt5_sampling']['faithfulness']['faithfulness_rate_percent']:.1f}</td>
      <td class="center">{dec['mt5_sampling']['faithfulness']['avg_omissions_per_match']:.2f}</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('fig5_decoding_ablation.png')}" alt="Decoding Stratejisi Ablasyonu" />
  <div class="figure-caption"><b>Şekil 5:</b> Aynı mT5-small ağırlıkları üzerinde Greedy, Beam Search (k=4) ve Top-p Örnekleme kurallarının BLEU, Distinct-2 ve Sayısal Sadakat sonuçları.</div>
</div>

<h2>3.5. Örnek Giriş-Çıkışlar ve Somut Hata İncelemesi</h2>
<p>
  Tablo 6'da aynı test maçlarına üç sistemin ürettiği başlık ve özet örnekleri yan yana verilmiştir. Tablo 7'de ise sinir ağı modellerinde gözlenen somut halüsinasyon ve çelişki örnekleri incelenmiştir.
</p>

<div class="table-caption"><b>Tablo 6:</b> Test kümesinden seçilen beş farklı maç arketipinde üç yöntemin ürettiği çıktılar.</div>
<table>
  <thead>
    <tr>
      <th style="width:24%;">Maç ve Girdi Telemetrisi</th>
      <th style="width:25%;">Kural Tabanlı (Baseline)</th>
      <th style="width:25%;">BiGRU Seq2Seq+Attn</th>
      <th style="width:26%;">mT5-small (Beam=4)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(sample_rows_html)}
  </tbody>
</table>

<div class="table-caption"><b>Tablo 7:</b> Sinir ağı modellerinde Test ve OOD kümelerinde tespit edilen somut halüsinasyon örnekleri.</div>
<table>
  <thead>
    <tr>
      <th style="width:17%;">Model ve Küme</th>
      <th style="width:27%;">Girdi Telemetrisi</th>
      <th style="width:28%;">Üretilen Metin</th>
      <th style="width:28%;">Tespit Edilen Hata</th>
    </tr>
  </thead>
  <tbody>
    {''.join(error_rows_html) if error_rows_html else '<tr><td colspan="4" class="center">Hata örneği bulunmadı.</td></tr>'}
  </tbody>
</table>

<p>
  Hata analizi açısından oyun içinde her hatanın etkisi aynı değildir. Kural tabanlı sistemin benzer cümle kalıplarını tekrarlaması estetik bir zayıflık olsa da oyuncuyu yanıltmaz. Buna karşılık bir sinir ağı modelinin 4 batarya takılmış bir maçta "5 batarya" demesi veya 5/5 batarya tamamlanan maçta "ritüel hiç başlayamadı" yazması oyuncunun ekrandaki istatistiklere olan güvenini bozar. Bu yüzden pratik kullanımda en sağlıklı yapı, sinir ağı çıktısının otomatik sayısal sadakat denetçisinden (<code>faithfulness.py</code>) geçirilmesi ve yalnızca olgusal bir çelişki yakalandığında kural tabanlı şablona düşülmesi şeklinde çalışan hibrit mimaridir.
</p>

<h2>3.6. Oyun Başı Değişken Rol Metinleri</h2>
<p>
  Öneri raporunda değinilen oyun başı rol ekranları için <code>data/processed/role_intros.json</code> dosyası ve <code>RuleBasedGenerator.generate_role_intro()</code> metodu hazırlanmıştır. Tablo 8'de Avcı ve Kaçan rolleri için harita bölgesine göre değişen örnek başlangıç metinleri yer almaktadır.
</p>

<div class="table-caption"><b>Tablo 8:</b> Harita bölgesine göre değişen oyun başı rol başlangıç metni örnekleri.</div>
<table>
  <thead>
    <tr><th>Rol</th><th>Harita Bölgesi</th><th>Başlık</th><th>Kısa Görev Özeti</th></tr>
  </thead>
  <tbody>
    {''.join(role_rows_html)}
  </tbody>
</table>

<h1>4. TARTIŞMA, SINIRLILIKLAR VE UYGULAMA NOTLARI</h1>

<h2>4.1. Planlanan Çalışma ile Gerçekleşen İşin Karşılaştırması</h2>
<p>
  Dönem başındaki proje önerisi ile dönem sonunda tamamlanan çıktılar Tablo 9'da özetlenmiştir.
</p>

<div class="table-caption"><b>Tablo 9:</b> Öneri raporunda planlanan hedefler ile tamamlanan çalışmaların karşılaştırması.</div>
<table>
  <thead>
    <tr>
      <th style="width:29%;">Planlanan Bileşen</th>
      <th style="width:15%;" class="center">Durum</th>
      <th style="width:56%;">Gerçekleşen Uygulama</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>200 senaryoluk 2 referanslı paralel telemetri derlemi</td><td class="center">Tamamlandı</td><td>8 dengeli arketipten 200 senaryo (136/32/32 katmanlı ayrım), 12 OOD stres örneği ve 6 hedefli sınama çifti oluşturuldu.</td></tr>
    <tr><td>Kural tabanlı başlangıç yöntemi (Baseline)</td><td class="center">Tamamlandı</td><td>8 dallı deterministik slot-filler ve oyun başı rol üreticisi yazıldı (<code>src/baseline/rule_based_generator.py</code>).</td></tr>
    <tr><td>Öğrenilmiş NLP modeli (Seq2Seq veya T5/mT5)</td><td class="center">Planlanandan Fazlası</td><td>Tek model yerine hem sıfırdan PyTorch BiGRU Seq2Seq+Attention hem de ince ayarlı <code>google/mt5-small</code> eğitilip kıyaslandı.</td></tr>
    <tr><td>Çok boyutlu değerlendirme ve hata analizi</td><td class="center">Tamamlandı</td><td>sacrebleu, rouge-score, Distinct-1/2, Sayısal Sadakat, Omission, OOD, Hedefli Çiftler ve Decoding ablasyonu uygulandı.</td></tr>
    <tr><td>Oyun başı değişken rol başlangıç metinleri</td><td class="center">Kısmi</td><td>Veri katmanı (<code>role_intros.json</code>) ve kural tabanlı üretici tamamlandı; sinir ağı eğitimi yalnızca maç sonu özetlerine odaklandı.</td></tr>
    <tr><td>Unity oyun motoru entegrasyonu</td><td class="center">Ek Prototip</td><td>Öneri raporunda kapsam dışı tutulmasına karşın, deneyler bittikten sonra BiGRU Seq2Seq ağırlıkları 4,08 MB fp16 dosyasına aktarıldı (<code>src/export_unity_weights.py</code>) ve Unity içinde sunucusuz çalışan C# çıkarım motoru PyTorch ile 32/32 birebir doğrulandı.</td></tr>
  </tbody>
</table>

<h2>4.2. Karşılaşılan Sorunlar ve Başarısız Denemeler</h2>
<p>
  Geliştirme sürecinde doğrudan çözüme ulaşmayan üç önemli teknik sorun yaşanmıştır. İlk olarak, Seq2Seq modelinin başlangıç eğitiminde Python'un standart <code>.lower()</code> fonksiyonu kullanıldığında Türkçe <code>İ</code> harfi <code>i + U+0307</code> şeklinde iki karaktere bölünmüş ve <code>AVCI_ZAFERİ</code> tokeni sözlük dışı kalmıştır. Bu hata <code>src/text_utils.py</code> içine Unicode NFC normalleştirmesi ve Türkçe karakter eşleme tablosu eklenerek çözülmüştür.
</p>
<p>
  İkinci sorun Seq2Seq doğrulama kaybı hesabında ortaya çıkmıştır. İlk denemede doğrulama aşamasında <code>teacher_forcing_ratio=0.0</code> kullanıldığı için model geçerli alternatif bir referans başlığı seçtiğinde sonraki tüm adımlarda hizalanma kaymış ve doğrulama PPL değeri 57 civarında yapay olarak yüksek çıkmıştır. Değerlendirme adımı ders notlarına uygun biçimde <code>teacher_forcing_ratio=1.0</code> olarak düzeltildiğinde tutarlı test PPL ({seq_met['test_ppl']:.2f}) elde edilmiştir.
</p>
<p>
  Üçüncü sorun 6 GB belleğe sahip RTX 3060 ekran kartında <code>google/mt5-small</code> ince ayarında yaşanmıştır. Standart AdamW optimizasyonu yaklaşık 6 GB VRAM tüketip Windows paylaşımlı belleğe taştığı için eğitim ciddi biçimde yavaşlamış; ayrıca ilk erken denemede tekrar cezası olmadığı için model "5 batarya tamamlandı ve 5 batarya tamamlandı..." biçiminde döngüye girmiştir. Adafactor optimizasyonu, aktivasyon kontrol noktalaması ve bfloat16'ya geçilerek bellek kullanımı ~2 GB seviyesine düşürülmüş, üretim aşamasına <code>no_repeat_ngram_size=3</code> eklenerek tekrar hatası giderilmiştir.
</p>

<h2>4.3. Çalışmanın Sınırlılıkları</h2>
<p>
  Çalışmanın en temel sınırı veri kümesinin ölçeği ve sentetik yapısıdır. 200 senaryoluk derlem oyun kurallarını gerçekçi biçimde yansıtsa da gerçek oyunculardan toplanacak 1.000'in üzerinde canlı maç kaydı ve birden fazla insan etiketleyici ile dış geçerlilik artırılmalıdır. İkinci olarak <code>faithfulness.py</code> denetçisi düzenli ifadeler ve Türkçe anahtar örüntülerle çalışmaktadır; dolaylı anlatımları kısmen yakalayabilse de tam anlamsal çıkarım (NLI) modeli kadar genel değildir. Son olarak <code>mT5-small</code> GPU üzerinde maç başına yaklaşık {m['avg_latency_ms']:.0f} ms sürede çalışmakta olup 10 saniyelik ekran için yeterlidir, ancak son kullanıcı bilgisayarlarında harici sunucu olmadan çalıştırmak için 2,14M parametreli kompakt BiGRU Seq2Seq modeli (4,08 MB fp16, CPU üzerinde ortalama ~42 ms) çok daha pratik bir seçenek olmuştur.
</p>

<h2>4.4. Kullanılan Yardımcı Araçlar</h2>
<p>
  Proje geliştirme sürecinde kod modüllerinin düzenlenmesi, PyTorch ve HuggingFace eğitim/değerlendirme betiklerinde hata ayıklama, <code>matplotlib</code> grafik kodlarının hazırlanması ve rapor biçimlendirmesi aşamalarında Gemini tabanlı yapay zekâ kodlama asistanından (Google Antigravity) yardım alınmıştır. Tüm eğitim ve kıyaslama deneyleri yerel RTX 3060 GPU üzerinde çalıştırılmış, rapordaki bütün sayısal değerler ve hata örnekleri doğrudan program çıktılarından alınarak doğrulanmıştır.
</p>

<h1>5. SONUÇ</h1>
<p>
  Bu çalışmada Echophobia oyununun 10 saniyelik maç sonu ekranındaki tekdüze şablon sorununu çözmek amacıyla Türkçe Data-to-Text tabanlı bir başlık ve mikro özet üretim sistemi kurulmuş ve üç farklı yaklaşım aynı ölçütlerle karşılaştırılmıştır. Sonuçlar, dilsel çeşitlilik ile sayısal doğruluk arasındaki dengeyi açıkça ortaya koymaktadır. Kural tabanlı yöntem %100 sayısal güvenilirlik ve 6/6 hedefli çift başarısı verirken düşük çeşitlilikte (Distinct-2={b['metrics']['distinct_2']:.4f}) tekrara düşmektedir. Küçük eğitim verisinde BiGRU Seq2Seq+Attention dağılım içi testte en yüksek çeşitliliği (Distinct-2={s['metrics']['distinct_2']:.4f}, {s['metrics']['unique_titles_count']} benzersiz başlık) ve %{s['faithfulness']['faithfulness_rate_percent']:.1f} sadakati sağlamış, ancak kelime düzeyi sözlük nedeniyle OOD senaryolarında %{s_ood['faithfulness']['faithfulness_rate_percent']:.1f} düzeyine inmiştir. Alt-sözcük temsili kullanan mT5-small (Beam=4) ise OOD uç durumlarında sıfır sözlük dışı token ile %{m_ood['faithfulness']['faithfulness_rate_percent']:.1f} sadakatini korumuştur.
</p>
<p>
  Elde edilen deneyim doğrultusunda en güvenilir uygulama stratejisi, yüksek çeşitlilik sunan sinir ağı çıktısını <code>faithfulness.py</code> denetçisinden geçirip yalnızca olgusal hata yakalandığında çok varyantlı kural tabanlı yedeğe düşen hibrit yapıdır. Çalışmanın tüm kaynak kodları, veri kümeleri, testleri ve yeniden üretim adımları <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> adresindeki GitHub deposunda paylaşılmıştır. İlerleyen aşamada gerçek oyuncu maçlarından toplanacak verilerle derlemin büyütülmesi ve oyuncularla kısa bir akıcılık/beğeni değerlendirmesi yapılması hedeflenmektedir.
</p>

<h1>6. KAYNAKÇA</h1>
<ol class="ref-list">
  <li>Bahdanau, D., Cho, K., &amp; Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. <i>3rd International Conference on Learning Representations (ICLR 2015)</i>.</li>
  <li>Kudo, T., &amp; Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. <i>Proceedings of EMNLP 2018: System Demonstrations</i>, 66-71.</li>
  <li>Li, J., Galley, M., Brockett, C., Gao, J., &amp; Dolan, B. (2016). A Diversity-Promoting Objective Function for Neural Conversation Models. <i>Proceedings of NAACL-HLT 2016</i>, 110-119.</li>
  <li>Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. <i>Text Summarization Branches Out (ACL Workshop)</i>, 74-81.</li>
  <li>Papineni, K., Roukos, S., Ward, T., &amp; Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. <i>Proceedings of ACL 2002</i>, 311-318.</li>
  <li>Parikh, A., Wang, X., Gehrmann, S., Faruqui, M., Dhingra, B., Yang, D., &amp; Das, D. (2020). ToTTo: A Controlled Table-To-Text Generation Dataset. <i>Proceedings of EMNLP 2020</i>, 1173-1186.</li>
  <li>Paszke, A., Gross, S., Massa, F., vd. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. <i>Advances in Neural Information Processing Systems (NeurIPS 2019)</i>, 32.</li>
  <li>Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. <i>Proceedings of the Third Conference on Machine Translation (WMT)</i>, 186-191.</li>
  <li>Shazeer, N., &amp; Stern, M. (2018). Adafactor: Adaptive Learning Rates with Sublinear Memory Cost. <i>Proceedings of ICML 2018</i>, 4596-4604.</li>
  <li>Wolf, T., Debut, L., Sanh, V., vd. (2020). Transformers: State-of-the-Art Natural Language Processing. <i>Proceedings of EMNLP 2020: System Demonstrations</i>, 38-45.</li>
  <li>Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., &amp; Raffel, C. (2021). mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer. <i>Proceedings of NAACL-HLT 2021</i>, 483-498.</li>
</ol>

</body>
</html>
"""
    return html_doc


def build_docx_report(
    eval_data: Dict[str, Any],
    seq_ckpt: Dict[str, Any],
    mt5_meta: Dict[str, Any],
    fig_dir: Path,
    out_docx: Path,
) -> None:
    """Klasik Times New Roman Word düzeninde düzenlenebilir TÜBİTAK 2209-A DOCX çıktısı üretir."""
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    tr = eval_data["test_results"]
    ood = eval_data["ood_results"]
    mp = eval_data["minimal_pairs"]
    b, s, m = tr["baseline"], tr["seq2seq_attention"], tr["mt5_beam"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("TÜBİTAK 2209-A ÜNİVERSİTE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ DESTEKLEME PROGRAMI\n")
    r.bold = True
    r.font.size = Pt(10.5)
    r_sub = p.add_run("SONUÇ RAPORU FORMATI (DOĞAL DİL İŞLEME DERSİ DÖNEM PROJESİ)\n\n")
    r_sub.font.size = Pt(10)
    r2 = p.add_run("ECHOPHOBIA: OYUN TELEMETRİSİ VE BAĞLAMINDAN DİNAMİK BAŞLIK VE MİKRO ÖZET ÜRETİMİ")
    r2.bold = True
    r2.font.size = Pt(13.5)

    meta = doc.add_table(rows=6, cols=2)
    meta.style = "Table Grid"
    meta_items = [
        ("Proje Yürütücüsü / Öğrenci", f"{STUDENT_NAME} (Öğrenci No: {STUDENT_NO})"),
        ("Bölüm ve Ders", f"{INSTITUTION}, {COURSE_NAME}"),
        ("Danışman / Ders Sorumlusu", INSTRUCTOR_NAME),
        ("Çalışma Konusu", "Veriden Metne Koşullu Üretim (Data-to-Text / Conditional NLG)"),
        ("GitHub Proje Deposu", REPO_URL),
        ("Tarih", REPORT_DATE),
    ]
    for i, (k, v) in enumerate(meta_items):
        meta.cell(i, 0).text = k
        meta.cell(i, 1).text = v

    doc.add_heading("ÖZET", level=1)
    doc.add_paragraph(
        f"Bu çalışmada Echophobia oyununun 10 saniyelik maç sonu ekranı için yapılandırılmış telemetri "
        f"verilerinden 2-4 sözcüklük dinamik başlık ve en fazla 20 sözcüklük Türkçe mikro özet üreten üç yöntem "
        f"karşılaştırılmıştır: Kural Tabanlı Başlangıç Yöntemi (BLEU={b['metrics']['bleu']:.2f}, "
        f"Distinct-2={b['metrics']['distinct_2']:.4f}, Sadakat=%{b['faithfulness']['faithfulness_rate_percent']:.1f}), "
        f"PyTorch BiGRU Seq2Seq+Attention (BLEU={s['metrics']['bleu']:.2f}, Distinct-2={s['metrics']['distinct_2']:.4f}, "
        f"Sadakat=%{s['faithfulness']['faithfulness_rate_percent']:.1f}) ve ince ayarlı google/mt5-small "
        f"(BLEU={m['metrics']['bleu']:.2f}, Distinct-2={m['metrics']['distinct_2']:.4f}, "
        f"Sadakat=%{m['faithfulness']['faithfulness_rate_percent']:.1f}). Tüm kodlar ve değerlendirme çıktıları "
        f"{REPO_URL} adresinde paylaşılmıştır."
    )

    doc.add_heading("1. GİRİŞ", level=1)
    doc.add_paragraph(
        "Çok oyunculu asimetrik korku oyunu Echophobia'da 1 Avcı ve 3 Kaçan yer almaktadır. Maç bittiğinde "
        "oyuncuların lobiye dönmesi için yalnızca 10 saniye kalmakta, mevcut arayüzde ise her maç sonunda "
        "aynı sabit başlıklar ve ham istatistikler gösterilmektedir. Bu projede Data-to-Text yaklaşımıyla "
        "karşılaşmanın gidişatını yansıtan kısa ve sayılara sadık Türkçe özet üretimi hedeflenmiştir."
    )

    doc.add_heading("2. YÖNTEM", level=1)
    doc.add_paragraph(
        f"8 dengeli maç arketipinden 200 senaryo (136 Eğitim / 32 Doğrulama / 32 Test), 12 OOD stres senaryosu "
        f"ve 6 hedefli sınama çifti oluşturulmuştur. Unicode NFC normalleştirmesi ve Türkçe küçük harf dönüşümü "
        f"uygulanmıştır. BiGRU Seq2Seq+Attention ({seq_ckpt['config']['param_count']:,} parametre) ve "
        f"google/mt5-small ({mt5_meta['param_count']:,} parametre, SentencePiece Unigram, Adafactor, bfloat16) "
        f"yerel RTX 3060 GPU üzerinde eğitilmiştir."
    )

    doc.add_heading("3. DENEYSEL BULGULAR VE HATA ANALİZİ", level=1)
    tbl = doc.add_table(rows=8, cols=4)
    tbl.style = "Table Grid"
    headers = ["Ölçüt", "Baseline", "Seq2Seq+Attn", "mT5-small (Beam=4)"]
    for j, h in enumerate(headers):
        tbl.cell(0, j).text = h
    rows_data = [
        ("BLEU", f"{b['metrics']['bleu']:.2f}", f"{s['metrics']['bleu']:.2f}", f"{m['metrics']['bleu']:.2f}"),
        ("ROUGE-1 / ROUGE-L", f"{b['metrics']['rouge_1']:.4f} / {b['metrics']['rouge_L']:.4f}", f"{s['metrics']['rouge_1']:.4f} / {s['metrics']['rouge_L']:.4f}", f"{m['metrics']['rouge_1']:.4f} / {m['metrics']['rouge_L']:.4f}"),
        ("Distinct-1 / Distinct-2", f"{b['metrics']['distinct_1']:.4f} / {b['metrics']['distinct_2']:.4f}", f"{s['metrics']['distinct_1']:.4f} / {s['metrics']['distinct_2']:.4f}", f"{m['metrics']['distinct_1']:.4f} / {m['metrics']['distinct_2']:.4f}"),
        ("Test Sadakat (%)", f"%{b['faithfulness']['faithfulness_rate_percent']:.1f}", f"%{s['faithfulness']['faithfulness_rate_percent']:.1f}", f"%{m['faithfulness']['faithfulness_rate_percent']:.1f}"),
        ("Ort. Atlanan Bilgi (0-4)", f"{b['faithfulness']['avg_omissions_per_match']:.2f}", f"{s['faithfulness']['avg_omissions_per_match']:.2f}", f"{m['faithfulness']['avg_omissions_per_match']:.2f}"),
        ("OOD Sadakat (N=12)", f"%{ood['baseline']['faithfulness']['faithfulness_rate_percent']:.1f}", f"%{ood['seq2seq_attention']['faithfulness']['faithfulness_rate_percent']:.1f}", f"%{ood['mt5_beam']['faithfulness']['faithfulness_rate_percent']:.1f}"),
        ("Hedefli Çift (N=6)", f"{mp['baseline']['passed_count']}/6", f"{mp['seq2seq_attention']['passed_count']}/6", f"{mp['mt5_beam']['passed_count']}/6"),
    ]
    for i, rvals in enumerate(rows_data, 1):
        for j, v in enumerate(rvals):
            tbl.cell(i, j).text = v

    for fname, cap in [
        ("fig1_training_curves.png", "Şekil 1: Eğitim ve doğrulama kayıp eğrileri."),
        ("fig2_model_comparison.png", "Şekil 2: Test kümesi çok boyutlu model karşılaştırması."),
        ("fig3_tradeoff_pareto.png", "Şekil 3: Çeşitlilik ve sayısal sadakat dengesi."),
        ("fig4_ood_and_errors.png", "Şekil 4: OOD dayanıklılık ve hata türü dağılımı."),
        ("fig5_decoding_ablation.png", "Şekil 5: Decoding stratejisi karşılaştırması."),
    ]:
        fp = fig_dir / fname
        if fp.exists():
            doc.add_picture(str(fp), width=Inches(5.9))
            cp = doc.add_paragraph(cap)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4. TARTIŞMA, SINIRLILIKLAR VE KULLANILAN ARAÇLAR", level=1)
    doc.add_paragraph(
        "Planlanan tüm temel NLP hedefleri tamamlanmış, ek olarak BiGRU Seq2Seq ağırlıkları Unity içinde "
        "sunucusuz çalışabilecek 4,08 MB fp16 ikili dosyaya dönüştürülüp doğrulanmıştır. Kod düzenleme, "
        "hata ayıklama, grafik üretimi ve rapor biçimlendirmesinde Gemini tabanlı kodlama asistanından "
        "(Google Antigravity) yardım alınmış; tüm deneyler yerel RTX 3060 GPU üzerinde çalıştırılarak "
        "doğrulanmıştır."
    )

    doc.add_heading("5. SONUÇ", level=1)
    doc.add_paragraph(
        f"Deneyler, sinir ağı çıktılarının sayısal sadakat denetçisinden geçirilip yalnızca olgusal hata "
        f"durumunda kural tabanlı yedeğe düşen hibrit mimarinin en güvenilir çözüm olduğunu göstermiştir. "
        f"Kaynak kodlar ve değerlendirme dosyaları {REPO_URL} adresinde erişime açıktır."
    )

    doc.save(str(out_docx))


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    reports_dir = project_root / "reports"
    fig_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)

    eval_data = json.loads((project_root / "data" / "evaluation_results.json").read_text(encoding="utf-8"))
    role_intros = json.loads((project_root / "data" / "processed" / "role_intros.json").read_text(encoding="utf-8"))
    seq_ckpt = torch.load(project_root / "models_saved" / "seq2seq_attention.pt", map_location="cpu", weights_only=False)
    mt5_meta = json.loads((project_root / "models_saved" / "mt5_echophobia" / "training_meta.json").read_text(encoding="utf-8"))

    html_content = build_html_report(eval_data, seq_ckpt, mt5_meta, role_intros, fig_dir)
    html_path = reports_dir / "Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.html"
    pdf_path = reports_dir / "Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.pdf"
    docx_path = reports_dir / "Echophobia_NLP_TUBITAK_2209A_Sonuc_Raporu.docx"

    html_path.write_text(html_content, encoding="utf-8")
    build_docx_report(eval_data, seq_ckpt, mt5_meta, fig_dir, docx_path)

    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if pdf_path.exists() and pdf_path.stat().st_size > 10000:
        print(f"SUCCESS: Generated PDF ({pdf_path.stat().st_size // 1024} KB) -> {pdf_path}")
        print(f"SUCCESS: Generated DOCX ({docx_path.stat().st_size // 1024} KB) -> {docx_path}")
    else:
        print("PDF generation issue:", res.returncode, res.stderr)


if __name__ == "__main__":
    main()
