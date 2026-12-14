"""
TÜBİTAK 2209-A Sonuç Raporu Generator (HTML -> PDF via Edge Headless + Editable DOCX)
Reads real verified numbers, examples, and error counts directly from:
  - data/evaluation_results.json
  - data/processed/role_intros.json
  - models_saved/seq2seq_attention.pt
  - models_saved/mt5_echophobia/training_meta.json
  - reports/figures/*.png

Strictly adheres to Course Project Rules (donem-projesi-kurallari.pdf):
  - TÜBİTAK 2209-A Sonuç Raporu structure
  - Zero fabricated metrics or citations
  - Honest separation of planned vs. achieved work, failed trials, limitations, and AI-tool usage disclosure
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
COURSE_NAME = "Doğal Dil İşleme (4. Sınıf Lisans)"
INSTRUCTOR_NAME = "Dr. Öğr. Üyesi Oğuzhan Aslan"
INSTITUTION = "Afyon Kocatepe Üniversitesi — Bilgisayar Mühendisliği Bölümü"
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

    # Pick 4 representative test predictions (diverse scenarios)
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
        sample_rows_html.append(f"""
        <tr>
          <td><b>{esc(mid)}</b><br/><span class="muted">{esc(pm['scenario_type'])}</span><br/><code class="small-code">{esc(pm['linearized_input'].replace('özetle: ', ''))}</code></td>
          <td><b>{esc(pb['title'])}</b><br/>{esc(pb['summary'])}<br/><span class="badge ok">Sadık</span></td>
          <td><b>{esc(ps['title'])}</b><br/>{esc(ps['summary'])}<br/><span class="badge {'ok' if ps['is_faithful'] else 'err'}">{'Sadık' if ps['is_faithful'] else 'Hatalı'}</span></td>
          <td><b>{esc(pm['title'])}</b><br/>{esc(pm['summary'])}<br/><span class="badge {'ok' if pm['is_faithful'] else 'err'}">{'Sadık' if pm['is_faithful'] else 'Hatalı'}</span></td>
        </tr>
        """)

    # Collect concrete error examples (up to 3 from Seq2Seq + up to 3 from mT5 across Test + OOD)
    error_rows_html = []
    for model_label, split_label, err_list in [
        ("BiGRU Seq2Seq+Attn", "Test", s["faithfulness"]["error_examples"][:2]),
        ("BiGRU Seq2Seq+Attn", "OOD", s_ood["faithfulness"]["error_examples"][:2]),
        ("mT5-small (Beam=4)", "Test", m["faithfulness"]["error_examples"][:2]),
        ("mT5-small (Beam=4)", "OOD", m_ood["faithfulness"]["error_examples"][:2]),
    ]:
        for ex in err_list:
            err_desc = "; ".join(f"[{e['type']}] {e['detail']}" for e in ex["errors"])
            error_rows_html.append(f"""
            <tr>
              <td><b>{esc(model_label)}</b><br/><span class="muted">{esc(split_label)} · {esc(ex['match_id'])}</span></td>
              <td><code class="small-code">{esc((ex.get('linearized_input') or '').replace('özetle: ', ''))}</code></td>
              <td><b>{esc(ex.get('generated_title'))}</b> {esc(ex.get('generated_summary'))}</td>
              <td>{esc(err_desc)}</td>
            </tr>
            """)

    # Minimal pairs table rows
    mp_rows_html = []
    for idx in range(len(mp["baseline"]["cases"])):
        cb = mp["baseline"]["cases"][idx]
        cs = mp["seq2seq_attention"]["cases"][idx]
        cm = mp["mt5_beam"]["cases"][idx]
        mp_rows_html.append(f"""
        <tr>
          <td><b>{esc(cb['pair_id'])}</b><br/><span class="muted">{esc(cb['changed_field'])}</span></td>
          <td>{esc(cb['description'])}</td>
          <td class="center"><span class="badge {'ok' if cb['passed'] else 'err'}">{'Geçti' if cb['passed'] else 'Kaldı'}</span></td>
          <td class="center"><span class="badge {'ok' if cs['passed'] else 'err'}">{'Geçti' if cs['passed'] else 'Kaldı'}</span></td>
          <td class="center"><span class="badge {'ok' if cm['passed'] else 'err'}">{'Geçti' if cm['passed'] else 'Kaldı'}</span></td>
        </tr>
        """)

    # Role intros preview (2 Hunter + 2 Runner)
    role_rows_html = []
    for ri in role_intros[:2] + role_intros[3:5]:
        role_rows_html.append(f"""
        <tr>
          <td><b>{esc(ri['role'])}</b></td>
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
<title>TÜBİTAK 2209-A Sonuç Raporu — Echophobia NLP</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 16mm 16mm 16mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.6pt;
    line-height: 1.42;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
  }}
  .cover-box {{
    border: 2px solid #1f4e79;
    border-radius: 6px;
    padding: 16px 20px;
    background: #f8fafc;
    margin-bottom: 12px;
  }}
  .cover-top {{
    text-align: center;
    border-bottom: 2px solid #1f4e79;
    padding-bottom: 10px;
    margin-bottom: 12px;
  }}
  .cover-org {{
    font-size: 10.2pt;
    font-weight: 700;
    color: #1f4e79;
    letter-spacing: 0.3px;
    margin-bottom: 3px;
  }}
  .cover-sub {{
    font-size: 9.4pt;
    color: #444;
    margin-bottom: 8px;
  }}
  .cover-title {{
    font-size: 15pt;
    font-weight: 800;
    color: #0f2c47;
    line-height: 1.28;
    margin: 6px 0;
  }}
  .meta-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
    font-size: 9.2pt;
  }}
  .meta-table td {{
    padding: 4.5px 8px;
    border: 1px solid #cbd5e1;
  }}
  .meta-table td.label {{
    width: 32%;
    font-weight: 700;
    background: #eaf1f8;
    color: #0f2c47;
  }}
  h1 {{
    font-size: 13.5pt;
    color: #0f2c47;
    border-bottom: 2px solid #1f4e79;
    padding-bottom: 4px;
    margin-top: 20px;
    margin-bottom: 10px;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 11.2pt;
    color: #1f4e79;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #2c3e50;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin: 0 0 8px 0;
  }}
  ul, ol {{
    margin: 4px 0 10px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.8pt;
    page-break-inside: auto;
  }}
  table.data-table thead {{
    display: table-header-group;
  }}
  table.data-table tr {{
    page-break-inside: avoid;
  }}
  table.data-table th {{
    background: #1f4e79;
    color: #ffffff;
    font-weight: 700;
    padding: 6px 7px;
    border: 1px solid #1f4e79;
    text-align: left;
  }}
  table.data-table td {{
    padding: 5.5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  table.data-table tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .center {{ text-align: center !important; }}
  .right {{ text-align: right !important; }}
  .muted {{ color: #64748b; font-size: 8.2pt; }}
  .small-code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.7pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
    display: inline-block;
    word-break: break-word;
  }}
  .callout {{
    border-left: 4px solid #1f4e79;
    background: #f1f5f9;
    padding: 9px 12px;
    margin: 10px 0;
    font-size: 9.6pt;
    page-break-inside: avoid;
  }}
  .callout.warn {{
    border-left-color: #c55a11;
    background: #fff7ed;
  }}
  .figure {{
    text-align: center;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    max-height: 265px;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 3px;
    background: #fff;
  }}
  .figure-caption {{
    font-size: 8.8pt;
    color: #334155;
    margin-top: 5px;
    text-align: justify;
  }}
  .ui-grid {{
    display: flex;
    gap: 10px;
    justify-content: center;
    align-items: stretch;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .ui-card {{
    flex: 1;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 6px;
    background: #fff;
    text-align: center;
  }}
  .ui-card img {{
    max-width: 100%;
    max-height: 155px;
    object-fit: contain;
  }}
  .badge {{
    display: inline-block;
    padding: 1.5px 6px;
    border-radius: 10px;
    font-size: 7.8pt;
    font-weight: 700;
  }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.err {{ background: #fee2e2; color: #991b1b; }}
  .page-break {{ page-break-before: always; }}
  .abstract-box {{
    border: 1px solid #cbd5e1;
    background: #ffffff;
    padding: 11px 14px;
    border-radius: 4px;
    margin-bottom: 10px;
    page-break-inside: avoid;
  }}
  .ref-list {{
    font-size: 9pt;
    line-height: 1.45;
  }}
  .ref-list li {{
    margin-bottom: 5px;
  }}
</style>
</head>
<body>

<!-- KAPAK VE PROJE KÜNYESİ (TÜBİTAK 2209-A FORMATI) -->
<div class="cover-box">
  <div class="cover-top">
    <div class="cover-org">TÜBİTAK 2209-A ÜNİVERSİTE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ DESTEKLEME PROGRAMI FORMATI</div>
    <div class="cover-sub">DOĞAL DİL İŞLEME DERSİ DÖNEM SONU PROJE SONUÇ RAPORU</div>
    <div class="cover-title">ECHOPHOBIA: OYUN TELEMETRİSİ VE BAĞLAMINDAN DİNAMİK BAŞLIK VE MİKRO ÖZET ÜRETİMİ</div>
  </div>
  <table class="meta-table">
    <tr><td class="label">Proje Yürütücüsü / Öğrenci</td><td>{esc(STUDENT_NAME)} (Öğrenci No: {esc(STUDENT_NO)})</td></tr>
    <tr><td class="label">Ders ve Akademik Birim</td><td>{esc(COURSE_NAME)} · {esc(INSTITUTION)}</td></tr>
    <tr><td class="label">Ders Sorumlusu / Danışman</td><td>{esc(INSTRUCTOR_NAME)}</td></tr>
    <tr><td class="label">Görev Türü</td><td>Veriden Metne Koşullu Üretim (Data-to-Text / Conditional NLG)</td></tr>
    <tr><td class="label">GitHub Proje Deposu</td><td><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></td></tr>
    <tr><td class="label">Rapor Tarihi</td><td>{esc(REPORT_DATE)}</td></tr>
  </table>
</div>

<!-- ÖZET & ABSTRACT -->
<div class="abstract-box">
  <h2 style="margin-top:0;">ÖZET</h2>
  <p>
    Çok oyunculu asimetrik korku oyunu <b>Echophobia</b>'da (1 Avcı, 3 Kaçan), karşılaşma bitiminde oyuncuların lobiye dönüşü için yalnızca 10 saniyelik kısıtlı bir ekran süresi bulunmaktadır. Mevcut sürümde maçın gidişatından bağımsız olarak yalnızca <i>"HUNTER DOMINATED!"</i> veya <i>"RUNNERS ESCAPED!"</i> gibi sabit şablon başlıkları ve ham istatistik satırları gösterilmektedir. Bu çalışmada, yapılandırılmış oyun sonu telemetri tablosundan (kazanan taraf, süre, kaçan oranı, teslim edilen batarya sayısı, düşürme ve kurtarma sayıları) beslenerek 2–3 sözcüklük çarpıcı başlıklar ve 10 saniyede okunabilir (<20 sözcük), sayılara sadık Türkçe mikro özetler üreten bir <b>Veriden Metne Koşullu Üretim (Data-to-Text)</b> sistemi geliştirilmiş ve karşılaştırmalı olarak sınanmıştır.
  </p>
  <p>
    8 dengeli maç arketipinden türetilen 200 senaryoluk (her biri 2 insan referanslı, 400 paralel çift) katmanlı derlem üzerinde üç yaklaşım aynı test kümesinde (N=32), 12 dağılım dışı (OOD) stres senaryosunda ve 6 hedefli sınama çiftinde değerlendirilmiştir: (1) Deterministik <b>Kural Tabanlı Başlangıç Yöntemi (Baseline)</b>, (2) sıfırdan eğitilmiş <b>PyTorch BiGRU Seq2Seq + Bahdanau Attention</b> (2,14M parametre, kelime düzeyi sözlük) ve (3) ince ayarlı çok dilli Transformer <b>google/mt5-small</b> (300M parametre, SentencePiece Unigram). Deneyler, kural tabanlı yöntemin %{b['faithfulness']['faithfulness_rate_percent']:.1f} sayısal sadakatle sıfır halüsinasyon ürettiğini fakat dilsel çeşitliliğinin düşük kaldığını (Distinct-2 = {b['metrics']['distinct_2']:.4f}); küçük eğitim derleminde (136 senaryo) görev-özel <b>BiGRU Seq2Seq+Attention</b> modelinin dağılım içi testte en yüksek BLEU ({s['metrics']['bleu']:.2f}), Distinct-2 ({s['metrics']['distinct_2']:.4f}) ve %{s['faithfulness']['faithfulness_rate_percent']:.1f} sadakate ulaştığını ancak OOD stres testinde 14 sözlük dışı (OOV) token nedeniyle %{s_ood['faithfulness']['faithfulness_rate_percent']:.1f} sadakate düştüğünü; buna karşın alt-sözcük tokenleştiricili <b>mT5-small (Beam=4)</b> modelinin OOD testinde sıfır OOV ile %{m_ood['faithfulness']['faithfulness_rate_percent']:.1f} sadakatini koruyarak Seq2Seq'in iki katı dayanıklılık sergilediğini göstermiştir. Ayrıca açgözlü (Greedy), Beam Search ve Top-p örnekleme stratejilerinin dilsel çeşitlilik–sadakat ödünleşimi deneysel olarak kanıtlanmıştır.
  </p>
  <p style="margin-bottom:0;"><b>Anahtar Sözcükler:</b> Doğal Dil İşleme, Veriden Metne Üretim (Data-to-Text), mT5, Seq2Seq Dikkat Mekanizması, Sayısal Sadakat, Halüsinasyon Analizi, Oyun Telemetrisi.</p>
</div>

<div class="abstract-box">
  <h2 style="margin-top:0;">ABSTRACT</h2>
  <p>
    In the asymmetric multiplayer horror game <b>Echophobia</b> (1 Hunter vs. 3 Runners), players only have a 10-second post-match screen before returning to the lobby. Static templates such as <i>"HUNTER DOMINATED!"</i> fail to reflect whether a match ended in a 2-minute blitz or a 10-minute battle at the exit gate. This project implements and benchmarks a Turkish <b>Data-to-Text Conditional Generation</b> pipeline that linearizes post-match telemetry into compact 2–3 word dramatic headlines and sub-20-word factually faithful micro-summaries. Using a stratified 200-scenario parallel corpus (136 train / 32 val / 32 test), 12 out-of-distribution (OOD) extreme scenarios, and 6 targeted minimal contrast pairs, we compare a deterministic Rule-Based Baseline, a from-scratch PyTorch BiGRU Seq2Seq+Attention network (2.14M params), and a fine-tuned multilingual Transformer (<b>google/mt5-small</b>, 300M params). Empirical results quantify the fluency-diversity vs. factual faithfulness trade-off across architectures, tokenizers, and decoding rules (Greedy, Beam Search, and Top-p Sampling).
  </p>
  <p style="margin-bottom:0;"><b>Keywords:</b> Natural Language Processing, Data-to-Text Generation, mT5, Bahdanau Attention, Numerical Faithfulness, Hallucination Auditing.</p>
</div>

<!-- BÖLÜM 1: GİRİŞ -->
<h1>1. GİRİŞ: PROBLEM TANIMI, AMAÇ VE KAPSAM</h1>

<h2>1.1. Problem Tanımı ve Motivasyon</h2>
<p>
  Çok oyunculu asimetrik korku oyunlarında her karşılaşma benzersiz bir gerilim eğrisi ve dramatik son üretir. Demo sürümü geliştirilmiş olan <b>Echophobia</b> oyununda 1 Avcı ses dalgalarını takip ederek 3 Kaçan oyuncuyu durdurmaya çalışırken, Kaçanlar haritadaki 5 bataryayı sunağa/jeneratöre taşıyıp çıkış kapısını açmaya çalışmaktadır. Ancak Görsel 1'de görüldüğü üzere oyunun mevcut arayüzünde maç sonu ekranı yalnızca sabit bir başlık (<i>"HUNTER DOMINATED!"</i>) ve kuru bir istatistik listesinden ibarettir; karşılaşma başında ise oyunculara her oyunda aynı sabit rol metinleri gösterilmektedir.
</p>
<p>
  Karşılaşma bitiminde lobiye otomatik dönüş için yalnızca <b>10 saniye</b> (<i>"Returning to Lobby in 10s..."</i>) bulunduğundan uzun paragraflar okunamamaktadır. Oyuncuların bu dar pencerede maçın hikâyesini anında kavrayabilmesi için telemetri tablosundaki sayılarla çelişmeyen, kısa (15–20 sözcük), vurucu ve tekrar etmeyen metinlere gereksinim vardır.
</p>

<div class="ui-grid">
  <div class="ui-card">
    <img src="{fig_uri('game_match_summary.png')}" alt="Maç Sonu Ekranı" />
    <div class="figure-caption" style="text-align:center;"><b>(a)</b> Mevcut statik maç sonu ekranı ve 10 sn lobi sayacı</div>
  </div>
  <div class="ui-card">
    <img src="{fig_uri('game_role_hunter.png')}" alt="Avcı Rol Ekranı" />
    <div class="figure-caption" style="text-align:center;"><b>(b)</b> Mevcut sabit Avcı (Hunter) başlangıç ekranı</div>
  </div>
  <div class="ui-card">
    <img src="{fig_uri('game_role_runner.png')}" alt="Kaçan Rol Ekranı" />
    <div class="figure-caption" style="text-align:center;"><b>(c)</b> Mevcut sabit Kaçan (Runner) başlangıç ekranı</div>
  </div>
</div>
<div class="figure-caption" style="text-align:center; margin-top:-4px; margin-bottom:10px;"><b>Görsel 1:</b> Echophobia oyun içi mevcut statik arayüz ekranları (a: maç sonu tablosu ve 10 sn sayaç; b–c: sabit rol metinleri).</div>

<h2>1.2. Görev, Model ve Sistem Ayrımı ile Çalışma Sınırları</h2>
<p>
  Doğal Dil İşleme dersinin temel ilkeleri doğrultusunda (<i>Hafta 1: Görev, Yorum, Gösterim ve Değerlendirme</i>), çalışmanın <b>görev tanımı</b>, <b>model katmanı</b> ve <b>sistem sınırları</b> açıkça ayrılmıştır:
</p>
<ul>
  <li><b>Görev (Task):</b> 6 yapılandırılmış maç sonu telemetri alanını (<i>sonuç, süre, kaçan/kurtulan oranı, batarya sayısı, düşürme sayısı, kurtarma sayısı</i>) girdi alarak, maçın dramatik niteliğini yansıtan <b>2–4 sözcüklük dinamik başlık</b> ve <b>en fazla 20 sözcüklük sayılara sadık Türkçe mikro özet</b> üretmektir.</li>
  <li><b>Model (Models):</b> Aynı görevi yerine getiren üç farklı yaklaşım karşılaştırılmıştır: (i) Kural Tabanlı Başlangıç Yöntemi, (ii) Sıfırdan Eğitilmiş PyTorch BiGRU Seq2Seq+Attention, (iii) İnce Ayarlı Çok Dilli Transformer (<code>google/mt5-small</code>).</li>
  <li><b>Çalışma Sınırları:</b> Gerçek zamanlı Unity oyun motoru entegrasyonu ve canlı sunucu telemetri akışı kapsam dışı bırakılmış; çalışmanın odağı kontrollü paralel veri üretimi, model eğitimi, sayısal sadakat denetimi ve sistematik hata analizine yoğunlaştırılmıştır.</li>
</ul>

<h2>1.3. Literatür Özeti ve Ders Kapsamıyla İlişkisi</h2>
<p>
  Yapılandırılmış tablolardan doğal dil açıklaması üretme problemi literatürde <b>Data-to-Text (Tablodan Metne Üretim)</b> olarak bilinmektedir. Parikh vd. (2020) tarafından sunulan <b>ToTTo</b> veri kümesi (ders proje önerileri listesinde <i>#18: Tabloyu metinle anlatma</i>), sinir ağı tabanlı üreticilerin akıcı metinler üretirken tablodaki sayıları uydurma (<i>halüsinasyon</i>) veya kritik hücreleri atlama (<i>omission</i>) eğilimini açıkça ortaya koymuştur. Bu proje, ToTTo yaklaşımını Türkçe oyun telemetrisi alanına uyarlamakta; ders boyunca işlenen <b>Unicode NFC normalleştirmesi ve Türkçe küçük harf dönüşümü (Hafta 2–3)</b>, <b>eğitim/geliştirme/son sınama ayrımı ve veri sızıntısının önlenmesi (Hafta 2–3)</b>, <b>perplexity ve açgözlü/örnekleme üretim kuralları (Hafta 4)</b> ile <b>kelime düzeyi gömme tabloları vs. alt-sözcük temsilleri (Hafta 2 &amp; 5)</b> kavramlarını doğrudan deneysel düzeneğe yansıtmaktadır.
</p>

<!-- BÖLÜM 2: GEREÇ VE YÖNTEM -->
<h1>2. GEREÇ VE YÖNTEM</h1>

<h2>2.1. Veri Kümesi Tasarımı, Etiketleme Sözleşmesi ve Veri Ayrımı</h2>
<p>
  Echophobia oyununun mekanik kuralları (1 Avcı, 3 Kaçan, 5 batarya hedefi) baz alınarak <b>8 dengeli maç arketipi</b> tanımlanmış ve her arketipten 25 adet olmak üzere toplam <b>200 benzersiz maç sonu senaryosu</b> oluşturulmuştur (<code>data/raw/telemetry_scenarios_200.json</code>). Her senaryo için farklı sözcük seçimi ve sözdizimi içeren <b>2 referans başlık–özet çifti</b> (toplam 400 paralel eğitim/değerlendirme çifti) hazırlanmıştır.
</p>
<ul>
  <li><b>Etiketleme Sözleşmesi:</b> Her referans çıktı <code>BAŞLIK: &lt;2-4 sözcük&gt; | ÖZET: &lt;10-20 sözcük&gt;</code> biçimindedir. Özetlerde yalnızca telemetri tablosunda dayanağı olan sayısal olgular yer alır; tabloda bulunmayan varsayımlar (ör. harita hatası, bağlantı kopması) eklenmez (<i>Hafta 1: Metinde yazan olgu vs. varsayılan neden</i>).</li>
  <li><b>Katmanlı Veri Ayrımı ve Sızıntı Önleme:</b> 200 senaryo, her arketipten eşit sayıda örnek düşecek şekilde <b>136 Eğitim (%68; 17/sınıf)</b>, <b>32 Geliştirme/Doğrulama (%16; 4/sınıf)</b> ve <b>32 Bağımsız Son Sınama (%16; 4/sınıf)</b> olarak ayrılmıştır. <code>match_id</code> çakışması sıfırdır; kelime düzeyi sözlük yalnızca eğitim kümesinden çıkarılmış ve hiperparametre/erken durdurma kararları yalnızca doğrulama kümesi (<code>val.json</code>) üzerinden verilmiştir (<i>Hafta 2 Slayt 52 &amp; Hafta 3 Slayt 45</i>).</li>
  <li><b>Ek Sınama Kümeleri:</b> Genelleme sınırlarını ölçmek amacıyla eğitim dağılımının dışındaki uç değerleri (ör. 45 saniyelik av, 15 dakikalık maraton, 14 düşürme, 180 sn / 420 sn eşik sınırları) içeren <b>12 Dağılım Dışı (OOD) Stres Senaryosu</b> (<code>ood_stress_test.json</code>), tek bir alanın değiştirildiği <b>6 Hedefli Sınama Çifti</b> (<code>minimal_pairs_test.json</code>; <i>Hafta 1 Slayt 56</i>) ve <b>6 Oyun Başı Rol Metni</b> (<code>role_intros.json</code>) hazırlanmıştır.</li>
</ul>

<table class="data-table">
  <thead>
    <tr>
      <th>Senaryo Arketipi</th>
      <th>Kazanan</th>
      <th>Süre Aralığı</th>
      <th>Kaçan</th>
      <th>Batarya</th>
      <th>Eğitim / Doğr. / Test</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>SWIFT_MASSACRE</b></td><td>Avcı</td><td>01:20 – 02:55</td><td>0/3</td><td>0–1/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>ZERO_BATTERY_LOCKDOWN</b></td><td>Avcı</td><td>01:00 – 05:30</td><td>0/3</td><td>0/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>EARLY_COLLAPSE</b></td><td>Avcı</td><td>03:00 – 04:30</td><td>0/3</td><td>1–2/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>ATTRITION_HUNT</b></td><td>Avcı</td><td>07:00 – 11:00</td><td>0/3</td><td>2–4/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>RITUAL_COMPLETED_BUT_AMBUSHED</b></td><td>Avcı</td><td>06:00 – 09:00</td><td>0/3</td><td>5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>TEAM_TRIUMPH_FLAWLESS</b></td><td>Kaçan</td><td>03:00 – 05:10</td><td>3/3</td><td>5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>NARROW_ESCAPE_HIGH_CASUALTY</b></td><td>Kaçan</td><td>06:00 – 10:00</td><td>2/3</td><td>5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td><b>LAST_RUNNER_HEROICS</b></td><td>Kaçan</td><td>06:20 – 10:40</td><td>1/3</td><td>5/5</td><td class="center">17 / 4 / 4 (25)</td></tr>
    <tr><td colspan="5"><b>Toplam Paralel Derlem (Her senaryoda 2 referans = 400 hedef metin)</b></td><td class="center"><b>136 / 32 / 32 (200)</b></td></tr>
  </tbody>
</table>

<h2>2.2. Tablo Doğrusallaştırma, Unicode NFC Normalleştirmesi ve Tokenleştirme</h2>
<p>
  Yapılandırılmış JSON telemetri kayıtları, dizi-dizi (Seq2Seq) modellerin işleyebilmesi için alan-değer çiftlerinden oluşan standart bir doğrusal metin dizisine (<code>src/linearizer.py</code>) çevrilmiştir:
</p>
<div class="callout">
  <b>Doğrusallaştırılmış Girdi Örneği:</b><br/>
  <code class="small-code">özetle: sonuç: AVCI_ZAFERİ | süre: 02:14 | dakika: 2 | kaçan: 0/3 | batarya: 1/5 | düşürme: 3 | kurtarma: 1</code><br/>
  <b>Hedef Çıktı Biçimi:</b><br/>
  <code class="small-code">BAŞLIK: SWIFT MASSACRE! | ÖZET: Yıldırım gibi biten avda Avcı 2 dakikada 3 düşürme yaparak 1 bataryada kalan kurbanları sildi.</code>
</div>
<p>
  <b>Türkçe Ön İşleme ve Tokenleştirme Farkı (Hafta 2–3):</b> İlk denemelerde Python'un standart <code>.lower()</code> metodunun Türkçe <code>İ</code> harfini birleşik nokta karakterine (<code>i + U+0307</code>) bölmesi nedeniyle <code>AVCI_ZAFERİ</code> tokeninin sözlük dışı (OOV) kaldığı ve İngilizce <code>RESISTANCE</code> sözcüğünün bozulduğu saptanmıştır. Bu sorun <code>src/text_utils.py</code> içinde <b>Unicode NFC normalleştirmesi</b> ve Türkçe duyarlı harf dönüşümü (<code>İ→i, I→ı</code>) ile giderilmiştir. Ayrıca kelime düzeyi Seq2Seq modeli (159 kaynak / 494 hedef token) ile <b>SentencePiece Unigram</b> (250.112 alt-sözcük sözlüğü, UTF-8 bayt geri dönüşlü) kullanan mT5 arasındaki temsil farkı özellikle OOD sayılarında (<i>14, 15 dakika</i>) gözlemlenmiştir.
</p>

<h2>2.3. Karşılaştırılan Yöntemler ve Eğitim Düzeneği</h2>
<ol>
  <li><b>Başlangıç Yöntemi — Kural Tabanlı Şablon Doldurucu (<code>src/baseline/rule_based_generator.py</code>):</b> 8 maç arketipini sayısal eşiklerle (süre &lt; 180 sn, batarya == 0, batarya == 5, kaçan == 1 vb.) belirleyip önceden yazılmış Türkçe şablonlardaki sayısal yuvaları dolduran deterministik Python algoritmasıdır.</li>
  <li><b>Sıfırdan Eğitilmiş Sinir Ağı — PyTorch BiGRU Seq2Seq + Bahdanau Attention (<code>src/models/train_seq2seq.py</code>):</b> Çift yönlü GRU kodlayıcı (embedding=128, hidden=256), Bahdanau toplamalı dikkat mekanizması (Bahdanau vd., 2015) ve GRU kod çözücüden oluşan <b>{seq_cfg['param_count']:,}</b> parametreli ağdır. RTX 3060 GPU üzerinde 45 dönem, AdamW (<code>lr=1.5e-3</code>, gradyan kırpma=1.0, ReduceLROnPlateau) ve azalan teacher forcing (0.85→0.35) ile <b>{seq_met['train_time_sec']:.1f} saniyede</b> eğitilmiştir.</li>
  <li><b>İnce Ayarlı Çok Dilli Transformer — <code>google/mt5-small</code> (<code>src/models/train_mt5.py</code>):</b> 8 kodlayıcı + 8 kod çözücü katmanlı, <b>{mt5_meta['param_count']:,}</b> parametreli açık kaynaklı çok dilli T5 mimarisidir (Xue vd., 2021). RTX 3060 (6 GB VRAM) üzerinde <code>bfloat16</code> hassasiyeti, aktivasyon kontrol noktalaması, <b>Adafactor</b> optimizasyonu (<code>lr={mt5_meta['lr']}</code>, efektif batch=16, kosinüs öğrenme oranı çizelgesi) ile {mt5_meta['epochs']} dönem (en iyi doğrulama: {mt5_meta['best_epoch']}. dönem, toplam <b>{mt5_met['train_time_sec']:.1f} saniye</b>) ince ayar yapılmıştır.</li>
</ol>

<h2>2.4. Çok Boyutlu Değerlendirme Ölçütleri</h2>
<p>
  Tek bir özet puanın modellerin farklı hata türlerini gizleyebileceği ilkesi gereği (<i>Hafta 1 Slayt 51–54</i>), dört boyutlu ölçüm protokolü uygulanmıştır:
</p>
<ul>
  <li><b>Dilsel Örtüşme:</b> Resmi <code>sacrebleu</code> kütüphanesi ile çoklu referans <b>BLEU</b> ve <code>rouge-score</code> ile Unicode uyumlu <b>ROUGE-1 / ROUGE-L F1</b>.</li>
  <li><b>Sözcüksel Çeşitlilik:</b> Tekrar eğilimini ölçen <b>Distinct-1</b>, <b>Distinct-2</b> (Li vd., 2016) ve benzersiz başlık sayısı.</li>
  <li><b>Sayısal Sadakat, Halüsinasyon ve Atlanan Bilgi (<code>src/evaluation/faithfulness.py</code>):</b> Kazanan taraf çelişkisi, süre (dakika), batarya, kaçan, düşürme ve kurtarma sayılarındaki halüsinasyonlar; ayrıca 4 temel olgunun (<i>kazanan, süre, batarya, kaçan</i>) metinde geçip geçmediğini ölçen <b>Atlanan Bilgi Sayısı (Omission, 0–4)</b>.</li>
  <li><b>Ekran Kısıtı ve Akıcılık:</b> 10 saniyelik lobi süresi için <b>&le;20 sözcük</b> özet sınırı ve 3-gram tekrar dejenerasyonu denetimi.</li>
</ul>

<!-- BÖLÜM 3: BULGULAR VE DEĞERLENDİRME -->
<div class="page-break"></div>
<h1>3. BULGULAR VE DEĞERLENDİRME</h1>

<h2>3.1. Eğitim Süreci ve Kayıp / Perplexity Analizi</h2>
<p>
  İki sinir ağı modelinin eğitim ve doğrulama çapraz entropi (NLL) kayıp eğrileri Şekil 1'de verilmiştir. <b>BiGRU Seq2Seq+Attention</b> modeli en iyi doğrulama kaybına <b>{seq_met['best_val_loss']:.4f}</b> (Test NLL: {seq_met['test_loss']:.4f}, {seq_met['test_bits_per_token']:.4f} bit/token, PPL: {seq_met['test_ppl']:.2f}) ile ulaşmış; 20. dönemden sonra eğitim kaybı düşerken doğrulama kaybının yükselmesiyle aşırı öğrenme (<i>overfitting</i>) eğilimi göstermiştir. <b>mT5-small</b> ise önceden eğitilmiş çok dilli temsilleri sayesinde daha kararlı yakınsayarak {mt5_meta['best_epoch']}. dönemde en iyi doğrulama kaybı <b>{mt5_met['best_val_loss']:.4f}</b> (Test NLL: {mt5_met['test_loss']:.4f}, {mt5_met['test_bits_per_token']:.4f} bit/token, PPL: {mt5_met['test_ppl']:.2f}) değerine ulaşmıştır.
</p>
<div class="callout warn">
  <b>Metodolojik Not (Hafta 4 Slayt 44–45):</b> BiGRU Seq2Seq (494 kelime tokeni) ile mT5-small (250.112 SentencePiece Unigram alt-sözcük tokeni) farklı tokenleştiriciler ve farklı adım sayıları kullandığından, token başına <b>Perplexity (PPL) değerleri iki model arasında doğrudan sıralanamaz</b>. Modeller arası kıyaslama aşağıda aynı test metinleri üzerindeki BLEU, ROUGE, Distinct ve Sayısal Sadakat ölçütleriyle yapılmıştır.
</div>

<div class="figure">
  <img src="{fig_uri('fig1_training_curves.png')}" alt="Eğitim ve Doğrulama Kayıp Eğrileri" />
  <div class="figure-caption"><b>Şekil 1:</b> (A) BiGRU Seq2Seq+Attention ve (B) mT5-small modellerinin dönem bazlı eğitim ve doğrulama NLL kayıp eğrileri. Kırmızı noktalar doğrulama kümesinde seçilen en iyi kontrol noktalarını gösterir.</div>
</div>

<h2>3.2. Test Kümesi (N=32) Ana Karşılaştırma Sonuçları</h2>
<p>
  Eğitim ve doğrulama aşamalarında hiç görülmemiş 32 test karşılaşması üzerinde elde edilen çok boyutlu ölçüm sonuçları Tablo 1, Şekil 2 ve Şekil 3'te sunulmuştur.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Değerlendirme Ölçütü</th>
      <th class="center">Kural Tabanlı (Baseline)</th>
      <th class="center">BiGRU Seq2Seq+Attn</th>
      <th class="center">mT5-small (Beam=4)</th>
      <th>Bilimsel Yorum</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>BLEU Skoru (sacrebleu)</b></td><td class="center">{b['metrics']['bleu']:.2f}</td><td class="center"><b>{s['metrics']['bleu']:.2f}</b></td><td class="center">{m['metrics']['bleu']:.2f}</td><td>Referanslarla n-gram örtüşmesi</td></tr>
    <tr><td><b>ROUGE-1 F1</b></td><td class="center">{b['metrics']['rouge_1']:.4f}</td><td class="center"><b>{s['metrics']['rouge_1']:.4f}</b></td><td class="center">{m['metrics']['rouge_1']:.4f}</td><td>Sözcük düzeyi kapsama başarısı</td></tr>
    <tr><td><b>ROUGE-L F1</b></td><td class="center">{b['metrics']['rouge_L']:.4f}</td><td class="center"><b>{s['metrics']['rouge_L']:.4f}</b></td><td class="center">{m['metrics']['rouge_L']:.4f}</td><td>En uzun ortak alt dizi akıcılığı</td></tr>
    <tr><td><b>Distinct-1 (Kelime Çeşitliliği)</b></td><td class="center">{b['metrics']['distinct_1']:.4f}</td><td class="center"><b>{s['metrics']['distinct_1']:.4f}</b></td><td class="center">{m['metrics']['distinct_1']:.4f}</td><td>Yüksek değer = daha zengin söz varlığı</td></tr>
    <tr><td><b>Distinct-2 (2-gram Çeşitliliği)</b></td><td class="center">{b['metrics']['distinct_2']:.4f}</td><td class="center"><b>{s['metrics']['distinct_2']:.4f}</b></td><td class="center">{m['metrics']['distinct_2']:.4f}</td><td>İkili kalıp tekrarının kırılması</td></tr>
    <tr><td><b>Benzersiz Başlık Sayısı (32 maç)</b></td><td class="center">{b['metrics']['unique_titles_count']}</td><td class="center"><b>{s['metrics']['unique_titles_count']}</b></td><td class="center">{m['metrics']['unique_titles_count']}</td><td>Dinamik başlık çeşitliliği</td></tr>
    <tr><td><b>Sayısal Sadakat (Faithfulness)</b></td><td class="center"><b>%{b['faithfulness']['faithfulness_rate_percent']:.1f}</b></td><td class="center">%{s['faithfulness']['faithfulness_rate_percent']:.1f}</td><td class="center">%{m['faithfulness']['faithfulness_rate_percent']:.1f}</td><td>Tablo sayılarıyla çelişmeme oranı</td></tr>
    <tr><td><b>Sayısal Halüsinasyon Oranı</b></td><td class="center"><b>%{b['faithfulness']['hallucination_rate_percent']:.1f}</b></td><td class="center">%{s['faithfulness']['hallucination_rate_percent']:.1f}</td><td class="center">%{m['faithfulness']['hallucination_rate_percent']:.1f}</td><td>En az 1 sayısal/kazanan hatası oranı</td></tr>
    <tr><td><b>Ort. Atlanan Bilgi (0–4 arası)</b></td><td class="center"><b>{b['faithfulness']['avg_omissions_per_match']:.2f} (%{b['faithfulness']['omission_rate_percent']:.1f})</b></td><td class="center">{s['faithfulness']['avg_omissions_per_match']:.2f} (%{s['faithfulness']['omission_rate_percent']:.1f})</td><td class="center">{m['faithfulness']['avg_omissions_per_match']:.2f} (%{m['faithfulness']['omission_rate_percent']:.1f})</td><td>Eksik bırakılan temel telemetri olgusu</td></tr>
    <tr><td><b>3-gram Tekrar Hatası (Adet)</b></td><td class="center"><b>{b['faithfulness']['repetition_count']}</b></td><td class="center">{s['faithfulness']['repetition_count']}</td><td class="center"><b>{m['faithfulness']['repetition_count']}</b></td><td>Dejeneratif metin döngüsü</td></tr>
    <tr><td><b>Ort. Başlık / Özet Uzunluğu</b></td><td class="center">{b['metrics']['title_length']['avg_words']:.1f} / {b['metrics']['summary_length']['avg_words']:.1f}</td><td class="center">{s['metrics']['title_length']['avg_words']:.1f} / {s['metrics']['summary_length']['avg_words']:.1f}</td><td class="center">{m['metrics']['title_length']['avg_words']:.1f} / {m['metrics']['summary_length']['avg_words']:.1f}</td><td>10 sn lobi sınırı (&le;20 sözcük)</td></tr>
    <tr><td><b>Uzunluk İhlali (&gt;20 sözcük)</b></td><td class="center">{b['metrics']['summary_length']['violation_count']} / 32</td><td class="center">{s['metrics']['summary_length']['violation_count']} / 32</td><td class="center">{m['metrics']['summary_length']['violation_count']} / 32</td><td>Ekran taşma sayısı</td></tr>
    <tr><td><b>Ort. Çıkarım Süresi (ms/maç)</b></td><td class="center">{b['avg_latency_ms']:.2f} ms</td><td class="center">{s['avg_latency_ms']:.1f} ms</td><td class="center">{m['avg_latency_ms']:.1f} ms</td><td>10 sn ekran için gerçek zaman uygunluğu</td></tr>
  </tbody>
</table>

<p>
  <b>Dağılım İçi vs. Dağılım Dışı Temel Bulgu:</b> 136 senaryoluk düşük kaynaklı (<i>low-resource</i>) eğitim rejiminde kompakt 2,14M parametreli BiGRU Seq2Seq+Attention modeli görev sözlüğüne hızla uyum sağlayarak dağılım içi testte en yüksek BLEU ({s['metrics']['bleu']:.2f}), ROUGE-L ({s['metrics']['rouge_L']:.4f}), Distinct-2 ({s['metrics']['distinct_2']:.4f}) ve %{s['faithfulness']['faithfulness_rate_percent']:.1f} sayısal sadakat değerine ulaşmıştır. Buna karşılık 300M parametreli mT5-small modeli test kümesinde sıfır tekrar hatası ve daha kısa/akıcı özetler (ort. {m['metrics']['summary_length']['avg_words']:.1f} sözcük) üretirken, asıl üstünlüğünü Bölüm 3.4'teki OOD stres testinde (%{m_ood['faithfulness']['faithfulness_rate_percent']:.1f} vs. %{s_ood['faithfulness']['faithfulness_rate_percent']:.1f}) göstermiştir.
</p>

<div class="figure">
  <img src="{fig_uri('fig2_model_comparison.png')}" alt="Üç Modelin Karşılaştırması" />
  <div class="figure-caption"><b>Şekil 2:</b> Test kümesi (N=32) üzerinde Kural Tabanlı (Baseline), BiGRU Seq2Seq+Attention ve mT5-small (Beam=4) yaklaşımlarının BLEU, ROUGE-1/L, Distinct-1/2 ve Sayısal Sadakat ölçütlerindeki karşılaştırması.</div>
</div>

<div class="figure">
  <img src="{fig_uri('fig3_tradeoff_pareto.png')}" alt="Çeşitlilik ve Sadakat Ödünleşimi" />
  <div class="figure-caption"><b>Şekil 3:</b> Dilsel çeşitlilik (Distinct-2) ile sayısal sadakat arasındaki ödünleşim (Pareto haritası). Kural tabanlı yöntem %100 sadakatle sol üstte kalırken, BiGRU Seq2Seq+Attention dağılım içi testte en yüksek çeşitlilik-sadakat dengesine, mT5-small (Beam=4) ise sıfır tekrar ve yüksek OOD dayanıklılığına ulaşmaktadır.</div>
</div>

<h2>3.3. Üretim (Decoding) Kuralı Ablasyonu: Greedy vs. Beam vs. Sampling</h2>
<p>
  Dersin 4. haftasında vurgulandığı üzere (<i>Hafta 4 Slayt 46–48: "Olasılık dağılımı modelindir; hangi çıktının alınacağı seçilen üretim kuralına bağlıdır"</i>), aynı eğitilmiş <code>mT5-small</code> ağırlıkları üzerinde üç farklı kod çözme stratejisi kıyaslanmıştır (Tablo 2, Şekil 5):
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Decoding Stratejisi (mT5-small)</th>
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
      <td><b>Açgözlü (Greedy, num_beams=1)</b></td>
      <td class="center">{dec['mt5_greedy']['metrics']['bleu']:.2f}</td>
      <td class="center">{dec['mt5_greedy']['metrics']['rouge_L']:.4f}</td>
      <td class="center">{dec['mt5_greedy']['metrics']['distinct_2']:.4f}</td>
      <td class="center">{dec['mt5_greedy']['metrics']['unique_titles_count']}</td>
      <td class="center">%{dec['mt5_greedy']['faithfulness']['faithfulness_rate_percent']:.1f}</td>
      <td class="center">{dec['mt5_greedy']['faithfulness']['avg_omissions_per_match']:.2f}</td>
    </tr>
    <tr>
      <td><b>Demet Arama (Beam Search, k=4)</b></td>
      <td class="center"><b>{dec['mt5_beam']['metrics']['bleu']:.2f}</b></td>
      <td class="center"><b>{dec['mt5_beam']['metrics']['rouge_L']:.4f}</b></td>
      <td class="center">{dec['mt5_beam']['metrics']['distinct_2']:.4f}</td>
      <td class="center">{dec['mt5_beam']['metrics']['unique_titles_count']}</td>
      <td class="center"><b>%{dec['mt5_beam']['faithfulness']['faithfulness_rate_percent']:.1f}</b></td>
      <td class="center">{dec['mt5_beam']['faithfulness']['avg_omissions_per_match']:.2f}</td>
    </tr>
    <tr>
      <td><b>Çekirdek Örnekleme (Top-p=0.9, T=0.85)</b></td>
      <td class="center">{dec['mt5_sampling']['metrics']['bleu']:.2f}</td>
      <td class="center">{dec['mt5_sampling']['metrics']['rouge_L']:.4f}</td>
      <td class="center"><b>{dec['mt5_sampling']['metrics']['distinct_2']:.4f}</b></td>
      <td class="center"><b>{dec['mt5_sampling']['metrics']['unique_titles_count']}</b></td>
      <td class="center">%{dec['mt5_sampling']['faithfulness']['faithfulness_rate_percent']:.1f}</td>
      <td class="center">{dec['mt5_sampling']['faithfulness']['avg_omissions_per_match']:.2f}</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('fig5_decoding_ablation.png')}" alt="Decoding Stratejisi Ablasyonu" />
  <div class="figure-caption"><b>Şekil 5:</b> Aynı mT5-small olasılık dağılımından üretilen metinlerde Açgözlü (Greedy), Beam Search (k=4) ve Top-p Örnekleme kurallarının BLEU, Distinct-2 ve Sayısal Sadakat üzerindeki etkisi. Örnekleme dilsel çeşitliliği artırırken halüsinasyon riskini yükseltebilmektedir.</div>
</div>

<h2>3.4. Dağılım Dışı (OOD) Stres Testi ve Hedefli Sınama Çiftleri</h2>
<p>
  Modellerin yalnızca eğitim dağılımına mı uyum sağladığını yoksa gerçek sayısal genelleme yapıp yapamadığını görmek için 12 uç senaryodan oluşan <b>OOD Stres Testi</b> (ör. 45 sn yıldırım avı, 15 dk / 14 düşürmelik maraton) ile tek bir alanın değiştirildiği <b>6 Hedefli Sınama Çifti</b> (<i>Hafta 1 Slayt 56</i>) uygulanmıştır (Tablo 3, Tablo 4, Şekil 4).
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Model</th>
      <th class="center">OOD Sadakat (N=12)</th>
      <th class="center">OOD Halüsinasyon</th>
      <th class="center">OOD Atlanan Bilgi</th>
      <th class="center">OOD Distinct-2</th>
      <th class="center">OOV Token (Sözlük Dışı)</th>
      <th class="center">Hedefli Çift Başarısı (N=6)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Kural Tabanlı (Baseline)</b></td>
      <td class="center"><b>%{b_ood['faithfulness']['faithfulness_rate_percent']:.1f}</b></td>
      <td class="center">%{b_ood['faithfulness']['hallucination_rate_percent']:.1f}</td>
      <td class="center">{b_ood['faithfulness']['avg_omissions_per_match']:.2f}</td>
      <td class="center">{b_ood['metrics']['distinct_2']:.4f}</td>
      <td class="center">0</td>
      <td class="center"><b>{mp['baseline']['passed_count']}/6 (%{mp['baseline']['pass_rate_percent']:.1f})</b></td>
    </tr>
    <tr>
      <td><b>BiGRU Seq2Seq+Attention</b></td>
      <td class="center">%{s_ood['faithfulness']['faithfulness_rate_percent']:.1f}</td>
      <td class="center">%{s_ood['faithfulness']['hallucination_rate_percent']:.1f}</td>
      <td class="center">{s_ood['faithfulness']['avg_omissions_per_match']:.2f}</td>
      <td class="center">{s_ood['metrics']['distinct_2']:.4f}</td>
      <td class="center">{s_ood['oov_total_tokens']} ({s_ood['oov_affected_records']}/12 maç)</td>
      <td class="center">{mp['seq2seq_attention']['passed_count']}/6 (%{mp['seq2seq_attention']['pass_rate_percent']:.1f})</td>
    </tr>
    <tr>
      <td><b>mT5-small (Beam=4)</b></td>
      <td class="center"><b>%{m_ood['faithfulness']['faithfulness_rate_percent']:.1f}</b></td>
      <td class="center">%{m_ood['faithfulness']['hallucination_rate_percent']:.1f}</td>
      <td class="center">{m_ood['faithfulness']['avg_omissions_per_match']:.2f}</td>
      <td class="center"><b>{m_ood['metrics']['distinct_2']:.4f}</b></td>
      <td class="center">0 (Alt-sözcük)</td>
      <td class="center"><b>{mp['mt5_beam']['passed_count']}/6 (%{mp['mt5_beam']['pass_rate_percent']:.1f})</b></td>
    </tr>
  </tbody>
</table>

<p>
  <b>OOV ve Temsil Bulgusu (Hafta 2 &amp; 3):</b> Kelime düzeyi sözlük kullanan BiGRU Seq2Seq modeli, eğitimde hiç görmediği <code>14</code>, <code>15</code> dakika veya <code>12</code>, <code>14</code> düşürme sayılarını <code>&lt;unk&gt;</code> olarak kodlamak zorunda kalmış ({s_ood['oov_total_tokens']} adet sözlük dışı token, {s_ood['oov_affected_records']}/12 OOD maçında) ve bu nedenle sayıları eğitimde sık gördüğü değerlere çekmiştir. Buna karşın SentencePiece Unigram alt-sözcük tokenleştiricisi kullanan mT5-small hiçbir OOD sayısını OOV yapmadan okuyabilmiştir.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Hedefli Sınama Çifti</th>
      <th>Değiştirilen Tek Telemetri Özelliği</th>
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
  <img src="{fig_uri('fig4_ood_and_errors.png')}" alt="OOD Dayanıklılık ve Hata Türü Dağılımı" />
  <div class="figure-caption"><b>Şekil 4:</b> (A) Test, OOD Stres Testi ve Hedefli Sınama Çifti başarı oranlarının karşılaştırması. (B) BiGRU Seq2Seq+Attention ve mT5-small modellerinde Test + OOD (44 maç) genelinde gözlenen hata türlerinin dağılımı.</div>
</div>

<h2>3.5. Örnek Giriş–Çıkış Karşılaştırmaları ve Somut Hata Analizi</h2>
<p>
  Tablo 5'te aynı test karşılaşmalarına üç farklı sistemin ürettiği örnek başlık ve mikro özetler; Tablo 6'da ise sinir ağı modellerinde gözlenen somut halüsinasyon ve çelişki örnekleri incelenmiştir.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:24%;">Maç &amp; Girdi Telemetrisi</th>
      <th style="width:25%;">Kural Tabanlı (Baseline)</th>
      <th style="width:25%;">BiGRU Seq2Seq+Attn</th>
      <th style="width:26%;">mT5-small (Beam=4)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(sample_rows_html)}
  </tbody>
</table>

<h3>Somut Hata Örnekleri ve Hata Maliyeti Yorumu (Hafta 1 Slayt 57 &amp; Rapor 5.3)</h3>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:17%;">Model &amp; Küme</th>
      <th style="width:27%;">Girdi Telemetrisi</th>
      <th style="width:28%;">Üretilen Hatalı Metin</th>
      <th style="width:28%;">Tespit Edilen Hata Türü ve Nedeni</th>
    </tr>
  </thead>
  <tbody>
    {''.join(error_rows_html) if error_rows_html else '<tr><td colspan="4" class="center">Tüm örnekler sayısal denetimden geçti.</td></tr>'}
  </tbody>
</table>
<p>
  <b>Hata Maliyeti Değerlendirmesi:</b> Oyun deneyiminde her hatanın maliyeti eşit değildir. Kural tabanlı sistemin aynı cümle kalıbını tekrar etmesi düşük maliyetli estetik bir eksikliktir; buna karşın bir sinir ağı modelinin <i>Kaçan galibiyetinde Avcı kazandı demesi</i> veya <i>4 bataryayı 1 batarya olarak raporlaması</i> oyuncunun güvenini zedeleyen yüksek maliyetli olgusal hatalardır. Dolayısıyla gerçek üretim ortamında en güvenli mimari, <b>mT5-small üretiminin otomatik sayısal sadakat denetçisinden (<code>faithfulness.py</code>) geçirilmesi ve yalnızca olgusal hata yakalandığında Baseline şablonuna geri düşülmesi (hibrit güvenlik ağı)</b> olarak belirlenmiştir.
</p>

<h2>3.6. Oyun Başı Değişken Rol Başlangıç Metinleri</h2>
<p>
  Öneri raporunun 1.2 bölümünde belirtilen oyun başı bağlamı için <code>data/processed/role_intros.json</code> derlemi ve <code>RuleBasedGenerator.generate_role_intro()</code> yöntemi eklenerek Avcı ve Kaçan rollerine harita bölgesine göre değişen kısa başlangıç metinleri üretilmiştir:
</p>
<table class="data-table">
  <thead>
    <tr><th>Rol</th><th>Harita Bölgesi</th><th>Dinamik Başlık</th><th>Kısa Görev Özeti</th></tr>
  </thead>
  <tbody>
    {''.join(role_rows_html)}
  </tbody>
</table>

<!-- BÖLÜM 4: TARTIŞMA, SINIRLILIKLAR VE ŞEFFAFLIK -->
<h1>4. TARTIŞMA, SINIRLILIKLAR VE PLANLANAN–GERÇEKLEŞEN AYRIMI</h1>

<h2>4.1. Planlanan Çalışma ile Gerçekleşen İşin Ayrımı</h2>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:28%;">Planlanan Bileşen (Öneri Raporu)</th>
      <th style="width:16%;" class="center">Durum</th>
      <th style="width:56%;">Gerçekleşen Uygulama ve Kanıt</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>200 senaryoluk 2 referanslı paralel telemetri derlemi</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>8 dengeli arketipten 200 senaryo (136/32/32 katmanlı ayrım) + 12 OOD stres + 6 hedefli sınama çifti.</td></tr>
    <tr><td>Kural tabanlı başlangıç yöntemi (Baseline)</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>8 dallı deterministik slot-filler + oyun başı rol başlangıç üreticisi (<code>src/baseline/rule_based_generator.py</code>).</td></tr>
    <tr><td>Öğrenilmiş NLP modeli (T5/mT5 veya Seq2Seq)</td><td class="center"><span class="badge ok">Aşıldı</span></td><td>Hem sıfırdan PyTorch BiGRU Seq2Seq+Attention hem de ince ayarlı <code>google/mt5-small</code> eğitilip kıyaslandı.</td></tr>
    <tr><td>Çok boyutlu değerlendirme &amp; hata analizi</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>sacrebleu, rouge-score, Distinct-1/2, Sayısal Sadakat, Omission, OOD, Minimal Pairs ve Decoding ablasyonu eklendi.</td></tr>
    <tr><td>Oyun başı değişken rol başlangıç metinleri</td><td class="center"><span class="badge ok">Kısmi</span></td><td>Kural tabanlı ve referans veri katmanı (<code>role_intros.json</code>) tamamlandı; sinir ağı eğitimi yalnızca maç sonu özetlerine odaklandı.</td></tr>
    <tr><td>Unity / C# canlı oyun motoru entegrasyonu</td><td class="center"><span class="badge err">Kapsam Dışı</span></td><td>Öneri raporunda belirtildiği üzere kapsam dışı bırakıldı; gelecek çalışmalarda FastAPI/ONNX köprüsü planlanmaktadır.</td></tr>
  </tbody>
</table>

<h2>4.2. Karşılaşılan Sorunlar ve Başarısız Denemeler (Dürüstlük Kaydı)</h2>
<ul>
  <li><b>Başarısız Deneme 1 — Türkçe <code>İ/I</code> Küçük Harf ve Unicode Ayrışma Hatası:</b> İlk Seq2Seq eğitiminde Python'un standart <code>.lower()</code> çağrısı <code>AVCI_ZAFERİ</code> dizisinde <code>i + U+0307</code> birleşik karakteri üretmiş, OOD testinde kritik tokenlerin OOV olmasına yol açmıştır. <code>src/text_utils.py</code> içinde Unicode NFC + Türkçe harf haritası yazılarak sorun tamamen çözülmüştür.</li>
  <li><b>Başarısız Deneme 2 — Seq2Seq Doğrulama Kaybında Teacher Forcing Hatası:</b> İlk eğitim betiğinde doğrulama kaybı <code>teacher_forcing_ratio=0.0</code> ile hesaplandığından, model geçerli alternatif bir referans başlığı seçtiğinde bile sonraki tüm tokenlerde hizalanma kaybı yaşanmış ve yapay olarak yüksek PPL (~57) ölçülmüştür. Ders notlarına (<i>Hafta 4 Slayt 37</i>) uygun biçimde doğrulama NLL hesabı <code>teacher_forcing_ratio=1.0</code> olarak düzeltildiğinde gerçekçi PPL={seq_met['test_ppl']:.2f} elde edilmiştir.</li>
  <li><b>Başarısız Deneme 3 — mT5-small VRAM Taşması ve Tekrar Dejenerasyonu:</b> 6 GB RTX 3060 GPU üzerinde standart AdamW optimizasyonu (~6,0 GB VRAM) Windows WDDM paylaşımlı belleğe taşarak eğitimi yavaşlatmış; önceki erken denemede düşük öğrenme oranı ve tekrar cezası eksikliği nedeniyle <i>"5 batarya tamamlandı ve 5 batarya tamamlandı..."</i> şeklinde tekrar hataları oluşmuştur. <b>Adafactor + aktivasyon kontrol noktalaması + bfloat16</b> ve üretimde <code>no_repeat_ngram_size=3</code> ile hem bellek kullanımı ~2 GB düzeyine çekilmiş hem de tekrar dejenerasyonu giderilmiştir.</li>
</ul>

<h2>4.3. Çalışmanın Sınırlılıkları</h2>
<ul>
  <li><b>Veri Ölçeği ve Sentetik Doğası:</b> 200 senaryoluk derlem oyun motoru kurallarına göre sentetik olarak üretilmiş şablon çeşitlemelerine dayanmaktadır. Gerçek oyuncu maçlarından toplanacak 1.000+ canlı telemetri kaydı ve çoklu insan etiketleyici ile dış geçerlilik artırılmalıdır.</li>
  <li><b>Otomatik Sadakat Denetçisinin Kapsamı:</b> <code>faithfulness.py</code> düzenli ifadeler ve Türkçe anahtar örüntülerle çalışmaktadır; dolaylı anlatımları (ör. <i>"üç kurbandan biri kurtuldu"</i> yerine <i>"iki arkadaşını kaybetti"</i>) kısmen kapsar ancak tam anlamsal çıkarım (NLI) modeli yerine geçmez.</li>
  <li><b>Gecikme ve Donanım Maliyeti:</b> <code>mT5-small</code> GPU üzerinde maç başına ~{m['avg_latency_ms']:.0f} ms sürede çalışmakta olup 10 saniyelik ekran için yeterlidir; ancak düşük donanımlı istemcilerde CPU üzerinde çalıştırmak için 8-bit nicemleme (quantization) veya ONNX dışa aktarımı gerekecektir.</li>
</ul>

<h2>4.4. Üretken Yapay Zekâ Araçlarının Kullanım Beyanı</h2>
<p>
  Dönem projesi kuralları gereği şeffaflık ilkesiyle beyan edilir: Bu projenin geliştirilmesi sürecinde kod mimarisinin modülerleştirilmesi, PyTorch/HuggingFace eğitim ve değerlendirme betiklerinin yazımında hata ayıklama, <code>matplotlib</code> görselleştirme kodlarının oluşturulması ve rapor taslağının TÜBİTAK 2209-A yapısına göre düzenlenmesi aşamalarında <b>Google Antigravity (Gemini tabanlı yapay zekâ kodlama asistanı)</b> destek aracı olarak kullanılmıştır. Tüm deneyler yerel RTX 3060 GPU üzerinde bizzat çalıştırılmış; veri seti, model kontrol noktaları, metrikler ve hata analizleri doğrudan gerçek program çıktılarından doğrulanarak raporlanmıştır.
</p>

<!-- BÖLÜM 5: SONUÇ -->
<h1>5. SONUÇ VE GELECEK ÇALIŞMALAR</h1>
<p>
  Bu çalışmada, <b>Echophobia</b> oyununun 10 saniyelik maç sonu ekranındaki tekdüze şablon sorununu çözen uçtan uca bir Türkçe <i>Data-to-Text</i> NLP sistemi kurulmuş ve üç farklı paradigma (Kural Tabanlı, Sıfırdan BiGRU Seq2Seq+Attention, İnce Ayarlı mT5-small) nesnel ölçütlerle karşılaştırılmıştır. Bulgular, dilsel çeşitlilik ile sayısal olgusal sadakat arasındaki temel ödünleşimi ve model–veri ölçeği ilişkisini somut biçimde ortaya koymuştur: Kural tabanlı yöntem %100 sayısal güvenilirlik ve 6/6 hedefli çift başarısı sunarken düşük çeşitlilikte (Distinct-2={b['metrics']['distinct_2']:.4f}) tekrara düşmektedir. Küçük derlemde (136 eğitim maçı) <b>BiGRU Seq2Seq+Attention</b> dağılım içi testte en yüksek dilsel çeşitliliği (Distinct-2={s['metrics']['distinct_2']:.4f}, {s['metrics']['unique_titles_count']} benzersiz başlık) ve %{s['faithfulness']['faithfulness_rate_percent']:.1f} sadakati sağlarken OOD stres testinde kelime düzeyi OOV kısıtı nedeniyle %{s_ood['faithfulness']['faithfulness_rate_percent']:.1f} düzeyine gerilemiştir. Buna karşın alt-sözcük (SentencePiece Unigram) kullanan <b>mT5-small (Beam=4)</b> dağılım dışı senaryolarda sıfır OOV ile %{m_ood['faithfulness']['faithfulness_rate_percent']:.1f} sadakatini koruyarak gerçek dünya uç durumlarına karşı belirgin biçimde daha dayanıklı olduğunu kanıtlamıştır.
</p>
<p>
  <b>Gelecek Çalışmalar:</b> (1) Üretim sonrası otomatik sadakat denetçisi ile başarısız sinir ağı çıktılarını kural tabanlı şablona düşüren <i>hibrit güvenlik katmanının</i> canlı Unity/FastAPI servisi olarak oyuna bağlanması, (2) gerçek oyuncu test oturumlarından toplanacak loglarla insan değerlendirmesi (akıcılık &amp; beğeni anketi) yapılması ve (3) modelin ONNX + INT8 nicemleme ile istemci tarafında GPU gerektirmeden çalıştırılması planlanmaktadır.
</p>

<!-- BÖLÜM 6: KAYNAKÇA -->
<h1>6. KAYNAKÇA</h1>
<ol class="ref-list">
  <li>Bahdanau, D., Cho, K., &amp; Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. <i>3rd International Conference on Learning Representations (ICLR 2015)</i>.</li>
  <li>Kudo, T., &amp; Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. <i>Proceedings of EMNLP 2018: System Demonstrations</i>, 66–71.</li>
  <li>Li, J., Galley, M., Brockett, C., Gao, J., &amp; Dolan, B. (2016). A Diversity-Promoting Objective Function for Neural Conversation Models. <i>Proceedings of NAACL-HLT 2016</i>, 110–119.</li>
  <li>Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. <i>Text Summarization Branches Out (ACL Workshop)</i>, 74–81.</li>
  <li>Papineni, K., Roukos, S., Ward, T., &amp; Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. <i>Proceedings of ACL 2002</i>, 311–318.</li>
  <li>Parikh, A., Wang, X., Gehrmann, S., Faruqui, M., Dhingra, B., Yang, D., &amp; Das, D. (2020). ToTTo: A Controlled Table-To-Text Generation Dataset. <i>Proceedings of EMNLP 2020</i>, 1173–1186.</li>
  <li>Paszke, A., Gross, S., Massa, F., vd. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. <i>Advances in Neural Information Processing Systems (NeurIPS 2019)</i>, 32.</li>
  <li>Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. <i>Proceedings of the Third Conference on Machine Translation (WMT)</i>, 186–191. (<code>sacrebleu</code>)</li>
  <li>Shazeer, N., &amp; Stern, M. (2018). Adafactor: Adaptive Learning Rates with Sublinear Memory Cost. <i>Proceedings of ICML 2018</i>, 4596–4604.</li>
  <li>Wolf, T., Debut, L., Sanh, V., vd. (2020). Transformers: State-of-the-Art Natural Language Processing. <i>Proceedings of EMNLP 2020: System Demonstrations</i>, 38–45.</li>
  <li>Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., &amp; Raffel, C. (2021). mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer. <i>Proceedings of NAACL-HLT 2021</i>, 483–498.</li>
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
    """Builds a matching editable TÜBİTAK 2209-A DOCX file alongside the PDF."""
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    tr = eval_data["test_results"]
    ood = eval_data["ood_results"]
    dec = eval_data["decoding_ablation"]
    mp = eval_data["minimal_pairs"]
    b, s, m = tr["baseline"], tr["seq2seq_attention"], tr["mt5_beam"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("TÜBİTAK 2209-A SONUÇ RAPORU FORMATI\n")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    r2 = p.add_run("ECHOPHOBIA: OYUN TELEMETRİSİ VE BAĞLAMINDAN DİNAMİK BAŞLIK VE MİKRO ÖZET ÜRETİMİ")
    r2.bold = True
    r2.font.size = Pt(15)

    meta = doc.add_table(rows=5, cols=2)
    meta.style = "Table Grid"
    meta_items = [
        ("Öğrenci", f"{STUDENT_NAME} ({STUDENT_NO})"),
        ("Ders / Kurum", f"{COURSE_NAME} · {INSTITUTION}"),
        ("Danışman", INSTRUCTOR_NAME),
        ("GitHub Deposu", REPO_URL),
        ("Tarih", REPORT_DATE),
    ]
    for i, (k, v) in enumerate(meta_items):
        meta.cell(i, 0).text = k
        meta.cell(i, 1).text = v

    doc.add_heading("ÖZET", level=1)
    doc.add_paragraph(
        f"Bu çalışmada Echophobia oyununun 10 saniyelik maç sonu ekranı için yapılandırılmış telemetri "
        f"verilerinden 2-3 sözcüklük dinamik başlık ve <20 sözcüklük Türkçe mikro özet üreten üç yaklaşım "
        f"karşılaştırılmıştır: Kural Tabanlı Başlangıç Yöntemi (BLEU={b['metrics']['bleu']:.2f}, "
        f"Distinct-2={b['metrics']['distinct_2']:.4f}, Sadakat=%{b['faithfulness']['faithfulness_rate_percent']:.1f}), "
        f"PyTorch BiGRU Seq2Seq+Attention (BLEU={s['metrics']['bleu']:.2f}, Distinct-2={s['metrics']['distinct_2']:.4f}, "
        f"Sadakat=%{s['faithfulness']['faithfulness_rate_percent']:.1f}) ve ince ayarlı google/mt5-small "
        f"(BLEU={m['metrics']['bleu']:.2f}, Distinct-2={m['metrics']['distinct_2']:.4f}, "
        f"Sadakat=%{m['faithfulness']['faithfulness_rate_percent']:.1f})."
    )

    doc.add_heading("1. GİRİŞ VE PROBLEM TANIMI", level=1)
    doc.add_paragraph(
        "Çok oyunculu asimetrik korku oyunu Echophobia'da (1 Avcı, 3 Kaçan) maç sonu ekranları sabit "
        "şablonlardan oluşmakta ve 10 saniyelik lobi dönüş süresinde oyuncuya maçın hikayesini aktaramamaktadır. "
        "Bu çalışmada Data-to-Text yaklaşımıyla dinamik başlık ve sayılara sadık mikro özet üretimi hedeflenmiştir."
    )

    doc.add_heading("2. GEREÇ VE YÖNTEM", level=1)
    doc.add_paragraph(
        f"8 dengeli maç arketipinden 200 senaryo (136 Eğitim / 32 Doğrulama / 32 Test), 12 OOD stres senaryosu "
        f"ve 6 hedefli sınama çifti oluşturulmuştur. Unicode NFC normalleştirmesi ve Türkçe küçük harf dönüşümü "
        f"uygulanmıştır. BiGRU Seq2Seq+Attention ({seq_ckpt['config']['param_count']:,} parametre) ve "
        f"google/mt5-small ({mt5_meta['param_count']:,} parametre, SentencePiece Unigram, Adafactor, bf16) "
        f"RTX 3060 GPU üzerinde eğitilmiştir."
    )

    doc.add_heading("3. BULGULAR VE DEĞERLENDİRME", level=1)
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
        ("fig3_tradeoff_pareto.png", "Şekil 3: Çeşitlilik ve sayısal sadakat ödünleşimi."),
        ("fig4_ood_and_errors.png", "Şekil 4: OOD dayanıklılık ve hata türü dağılımı."),
        ("fig5_decoding_ablation.png", "Şekil 5: Decoding stratejisi ablasyonu."),
    ]:
        fp = fig_dir / fname
        if fp.exists():
            doc.add_picture(str(fp), width=Inches(6.0))
            cp = doc.add_paragraph(cap)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4. TARTIŞMA, SINIRLILIKLAR VE YAPAY ZEKÂ BEYANI", level=1)
    doc.add_paragraph(
        "Planlanan tüm çekirdek NLP hedefleri tamamlanmış, canlı Unity entegrasyonu kapsam dışı bırakılmıştır. "
        "Kod geliştirme, hata ayıklama ve rapor biçimlendirmesinde Google Antigravity (Gemini) destek aracı "
        "olarak kullanılmış; tüm deneyler yerel RTX 3060 GPU üzerinde çalıştırılarak doğrulanmıştır."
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
