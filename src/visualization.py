"""
Publication-Quality Visualization Script for Echophobia NLP Summary Report
Generates 300-DPI PNG charts in reports/figures/ directly from real experimental logs
and data/evaluation_results.json:
  1. fig1_training_curves.png       - Training & Validation Loss / Perplexity curves (Seq2Seq vs mT5)
  2. fig2_model_comparison.png      - Main Test Set Metrics (BLEU, ROUGE-1, ROUGE-L, Distinct-1/2, Faithfulness)
  3. fig3_tradeoff_pareto.png       - Faithfulness vs. Lexical Diversity (Distinct-2) Pareto Trade-off
  4. fig4_ood_and_errors.png        - Test vs OOD Faithfulness Drop & Error Type Distribution
  5. fig5_decoding_ablation.png     - mT5 Decoding Strategy Comparison (Greedy vs Beam vs Sampling)
"""

import sys
import json
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import numpy as np
import matplotlib.pyplot as plt

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
})

PALETTE = {
    "baseline": "#1f4e79",   # Deep academic navy
    "seq2seq": "#c55a11",    # Burnt orange
    "mt5": "#2e7d32",        # Forest green
    "accent": "#6a1b9a",     # Purple
    "danger": "#c62828",     # Crimson
}


def plot_training_curves(seq2seq_hist, mt5_hist, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)

    # Panel A: BiGRU Seq2Seq+Attention
    ax = axes[0]
    ep_s = [h["epoch"] for h in seq2seq_hist]
    tr_s = [h["train_loss"] for h in seq2seq_hist]
    va_s = [h["val_loss"] for h in seq2seq_hist]
    best_idx_s = int(np.argmin(va_s))
    ax.plot(ep_s, tr_s, label="Eğitim Kaybı (Train NLL)", color=PALETTE["seq2seq"], linewidth=2)
    ax.plot(ep_s, va_s, label="Doğrulama Kaybı (Val NLL)", color=PALETTE["baseline"], linewidth=2, linestyle="--")
    ax.scatter([ep_s[best_idx_s]], [va_s[best_idx_s]], color=PALETTE["danger"], zorder=5, s=55,
               label=f"En İyi Val ({va_s[best_idx_s]:.2f}, Ep.{ep_s[best_idx_s]})")
    ax.set_title("A) BiGRU Seq2Seq + Attention (Kelime Düzeyi)")
    ax.set_xlabel("Dönem (Epoch)")
    ax.set_ylabel("Çapraz Entropi Kaybı (NLL)")
    ax.legend(frameon=True, fontsize=9)

    # Panel B: mT5-small Transformer
    ax = axes[1]
    ep_m = [h["epoch"] for h in mt5_hist]
    tr_m = [h["train_loss"] for h in mt5_hist]
    va_m = [h["val_loss"] for h in mt5_hist]
    best_idx_m = int(np.argmin(va_m))
    ax.plot(ep_m, tr_m, label="Eğitim Kaybı (Train NLL)", color=PALETTE["mt5"], linewidth=2)
    ax.plot(ep_m, va_m, label="Doğrulama Kaybı (Val NLL)", color=PALETTE["baseline"], linewidth=2, linestyle="--")
    ax.scatter([ep_m[best_idx_m]], [va_m[best_idx_m]], color=PALETTE["danger"], zorder=5, s=55,
               label=f"En İyi Val ({va_m[best_idx_m]:.2f}, Ep.{ep_m[best_idx_m]})")
    ax.set_title("B) mT5-small İnce Ayar (SentencePiece Unigram)")
    ax.set_xlabel("Dönem (Epoch)")
    ax.set_ylabel("Çapraz Entropi Kaybı (NLL)")
    ax.legend(frameon=True, fontsize=9)

    fig.suptitle("Şekil 1: Sinir Ağı Modellerinin Eğitim ve Doğrulama Kayıp Eğrileri", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(test_res, out_path: Path):
    metrics_labels = [
        "BLEU\n(0-100)",
        "ROUGE-1\n(×100)",
        "ROUGE-L\n(×100)",
        "Distinct-1\n(×100)",
        "Distinct-2\n(×100)",
        "Sayısal\nSadakat (%)",
    ]

    def extract(r):
        return [
            r["metrics"]["bleu"],
            r["metrics"]["rouge_1"] * 100.0,
            r["metrics"]["rouge_L"] * 100.0,
            r["metrics"]["distinct_1"] * 100.0,
            r["metrics"]["distinct_2"] * 100.0,
            r["faithfulness"]["faithfulness_rate_percent"],
        ]

    v_base = extract(test_res["baseline"])
    v_seq = extract(test_res["seq2seq_attention"])
    v_mt5 = extract(test_res["mt5_beam"])

    x = np.arange(len(metrics_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    b1 = ax.bar(x - width, v_base, width, label="Kural Tabanlı (Baseline)", color=PALETTE["baseline"])
    b2 = ax.bar(x, v_seq, width, label="BiGRU Seq2Seq + Attention", color=PALETTE["seq2seq"])
    b3 = ax.bar(x + width, v_mt5, width, label="mT5-small (Beam=4)", color=PALETTE["mt5"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_ylabel("Skor (0–100 Ölçeği)")
    ax.set_title("Şekil 2: Test Kümesi (N=32) Üzerinde Üç Yöntemin Çok Boyutlu Karşılaştırması")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 114)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff_pareto(test_res, decoding_res, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)

    points = [
        ("Baseline (Kural Tabanlı)", test_res["baseline"], PALETTE["baseline"], "s", (16, -6)),
        ("BiGRU Seq2Seq+Attn", test_res["seq2seq_attention"], PALETTE["seq2seq"], "^", (16, -4)),
        ("mT5-small (Beam=4)", decoding_res["mt5_beam"], PALETTE["mt5"], "D", (-150, 26)),
        ("mT5-small (Greedy)", decoding_res["mt5_greedy"], "#43a047", "o", (24, -22)),
        ("mT5-small (Top-p Sampling)", decoding_res["mt5_sampling"], PALETTE["accent"], "*", (-155, -36)),
    ]

    for label, r, color, marker, offset in points:
        x_val = r["metrics"]["distinct_2"] * 100.0
        y_val = r["faithfulness"]["faithfulness_rate_percent"]
        size = 180 if marker == "*" else 110
        ax.scatter(x_val, y_val, color=color, marker=marker, s=size, zorder=5, edgecolors="black", linewidths=0.8, label=label)
        ax.annotate(
            f"{label}\n(Dist-2: {x_val:.1f}%, Sadakat: %{y_val:.1f})",
            xy=(x_val, y_val),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=color, lw=1.0, alpha=0.85),
        )

    ax.axhline(90, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.axvline(45, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(97, 98, "İdeal Bölge\n(Yüksek Çeşitlilik +\nYüksek Sadakat)", ha="right", va="top",
            fontsize=8.5, color="#1b5e20", style="italic", bbox=dict(boxstyle="round", fc="#e8f5e9", ec="#a5d6a7"))

    ax.set_xlabel("Dilsel Çeşitlilik — Distinct-2 (%)")
    ax.set_ylabel("Sayısal ve Olgusal Sadakat (%)")
    ax.set_title("Şekil 3: Dilsel Çeşitlilik ve Sayısal Sadakat Arasındaki Ödünleşim (Trade-off)")
    ax.set_xlim(15, 100)
    ax.set_ylim(-5, 108)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ood_and_errors(test_res, ood_res, mp_res, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Panel A: Test vs OOD vs Minimal Pairs Faithfulness/Pass
    ax = axes[0]
    models = ["Baseline", "Seq2Seq+Attn", "mT5-small\n(Beam=4)"]
    keys = ["baseline", "seq2seq_attention", "mt5_beam"]

    in_dist = [test_res[k]["faithfulness"]["faithfulness_rate_percent"] for k in keys]
    ood_dist = [ood_res[k]["faithfulness"]["faithfulness_rate_percent"] for k in keys]
    mp_pass = [mp_res[k]["pass_rate_percent"] for k in keys]

    x = np.arange(len(models))
    w = 0.26
    b1 = ax.bar(x - w, in_dist, w, label="Test Kümesi Sadakat (N=32)", color=PALETTE["baseline"])
    b2 = ax.bar(x, ood_dist, w, label="OOD Stres Testi Sadakat (N=12)", color=PALETTE["danger"])
    b3 = ax.bar(x + w, mp_pass, w, label="Hedefli Çift Başarısı (N=6)", color=PALETTE["mt5"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"%{h:.0f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_title("A) Dağılım İçi, OOD Stres ve Hedefli Çift Dayanıklılığı")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Başarı / Sadakat Oranı (%)")
    ax.set_ylim(0, 122)
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")

    # Panel B: Error Type Breakdown across Neural Models (Test + OOD combined)
    ax = axes[1]
    err_labels_map = {
        "BATTERY_HALLUCINATION": "Batarya Sayısı",
        "DURATION_HALLUCINATION": "Süre (Dakika)",
        "DOWNS_HALLUCINATION": "Düşürme Sayısı",
        "ESCAPED_HALLUCINATION": "Kaçan Sayısı",
        "REVIVES_HALLUCINATION": "Kurtarma Sayısı",
        "WINNER_HALLUCINATION": "Kazanan Çelişkisi",
        "TITLE_WINNER_MISMATCH": "Başlık-Kazanan",
        "BATTERY_SEMANTIC_CONTRADICTION": "Ritüel Çelişkisi",
        "REPETITION_DEGENERATION": "Metin Tekrarı",
    }

    def combined_errs(k):
        c = {}
        for split in (test_res[k], ood_res[k]):
            for et, cnt in split["faithfulness"].get("error_type_counts", {}).items():
                c[et] = c.get(et, 0) + cnt
        return c

    e_seq = combined_errs("seq2seq_attention")
    e_mt5 = combined_errs("mt5_beam")
    all_types = sorted(set(e_seq.keys()) | set(e_mt5.keys()), key=lambda t: -(e_seq.get(t, 0) + e_mt5.get(t, 0)))

    if not all_types:
        ax.text(0.5, 0.5, "Hata tespit edilmedi", ha="center", va="center")
    else:
        y = np.arange(len(all_types))
        h = 0.36
        seq_vals = [e_seq.get(t, 0) for t in all_types]
        mt5_vals = [e_mt5.get(t, 0) for t in all_types]
        ax.barh(y - h / 2, seq_vals, h, label="BiGRU Seq2Seq+Attn", color=PALETTE["seq2seq"])
        ax.barh(y + h / 2, mt5_vals, h, label="mT5-small (Beam=4)", color=PALETTE["mt5"])
        ax.set_yticks(y)
        ax.set_yticklabels([err_labels_map.get(t, t) for t in all_types], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Hata Örneği Sayısı (Test + OOD, Toplam 44 Maç)")
        ax.set_title("B) Sinir Ağı Modellerinde Hata Türü Dağılımı")
        ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle("Şekil 4: Dağılım Dışı (OOD) Dayanıklılık ve Somut Hata Türü Analizi", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_decoding_ablation(decoding_res, out_path: Path):
    strategies = ["Greedy\n(Açgözlü)", "Beam Search\n(k=4)", "Top-p Sampling\n(p=0.9, T=0.85)"]
    keys = ["mt5_greedy", "mt5_beam", "mt5_sampling"]

    bleu = [decoding_res[k]["metrics"]["bleu"] for k in keys]
    dist2 = [decoding_res[k]["metrics"]["distinct_2"] * 100.0 for k in keys]
    faith = [decoding_res[k]["faithfulness"]["faithfulness_rate_percent"] for k in keys]

    x = np.arange(len(strategies))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=300)
    b1 = ax.bar(x - w, bleu, w, label="BLEU Skoru", color=PALETTE["baseline"])
    b2 = ax.bar(x, dist2, w, label="Distinct-2 (%)", color=PALETTE["accent"])
    b3 = ax.bar(x + w, faith, w, label="Sayısal Sadakat (%)", color=PALETTE["mt5"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(strategies)
    ax.set_ylabel("Skor / Yüzde")
    ax.set_ylim(0, 114)
    ax.set_title("Şekil 5: Aynı mT5-small Dağılımında Üretim (Decoding) Kuralı Etkisi (Hafta 4)")
    ax.legend(frameon=True, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    project_root = Path(__file__).resolve().parent.parent
    fig_dir = project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    eval_data = json.loads((project_root / "data" / "evaluation_results.json").read_text(encoding="utf-8"))
    seq_ckpt = torch.load(project_root / "models_saved" / "seq2seq_attention.pt", map_location="cpu", weights_only=False)
    mt5_meta = json.loads((project_root / "models_saved" / "mt5_echophobia" / "training_meta.json").read_text(encoding="utf-8"))

    plot_training_curves(seq_ckpt["history"], mt5_meta["history"], fig_dir / "fig1_training_curves.png")
    plot_model_comparison(eval_data["test_results"], fig_dir / "fig2_model_comparison.png")
    plot_tradeoff_pareto(eval_data["test_results"], eval_data["decoding_ablation"], fig_dir / "fig3_tradeoff_pareto.png")
    plot_ood_and_errors(eval_data["test_results"], eval_data["ood_results"], eval_data["minimal_pairs"], fig_dir / "fig4_ood_and_errors.png")
    plot_decoding_ablation(eval_data["decoding_ablation"], fig_dir / "fig5_decoding_ablation.png")

    print(f"Generated 5 publication-quality figures in: {fig_dir}")


if __name__ == "__main__":
    main()
