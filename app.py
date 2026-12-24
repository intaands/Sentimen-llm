import html
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
try:
    from statsmodels.stats.proportion import proportion_confint
except ImportError:
    def proportion_confint(count, nobs, alpha=0.05, method="wilson"):
        z = 1.959963984540054
        p = count / nobs
        denom = 1 + z**2 / nobs
        center = (p + z**2 / (2 * nobs)) / denom
        half = z * np.sqrt((p * (1 - p) + z**2 / (4 * nobs)) / nobs) / denom
        return max(0.0, center - half), min(1.0, center + half)

# ----------------------------- konfigurasi ---------------------------------
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"
PREDICTIONS = DATA_DIR / "hasil_prediksi_eksperimen_prdect_3model.csv"
CAPSULE_URL = "https://codeocean.com/capsule/7921223/tree/v1"

LABELS = ["Negative", "Positive"]
MODEL_NAMES = {
    "Qwen": "Qwen2.5-7B",
    "DeepSeek": "DeepSeek-R1-Distill-7B",
    "Gemma": "Gemma-2-2B",
}
MODEL_BADGE = {
    "Qwen": ("QW", "#EEF2FF", "#4F46E5"),
    "DeepSeek": ("DS", "#ECFDF5", "#059669"),
    "Gemma": ("GM", "#FFFBEB", "#D97706"),
}
SCEN_NAMES = {
    "ZeroShot": "Zero-Shot",
    "FewShot_3": "3-Shot",
    "FewShot_5": "5-Shot",
}
SCENARIOS = {
    "ZeroShot": ("Zero-Shot", "zero_shot"),
    "FewShot_3": ("3-Shot", "few_shot_3"),
    "FewShot_5": ("5-Shot", "few_shot_5"),
}

# Palet modern SaaS (mengikuti referensi desain)
C = dict(
    BG="#F8F9FB",
    SURFACE="#FFFFFF",
    INK="#101828",
    MUTED="#667085",
    LINE="#EAECF0",
    PRIMARY="#4F46E5",
    GREEN="#059669",
    GREEN_SOFT="#ECFDF5",
    GREEN_BORDER="#A7F3D0",
    AMBER="#D97706",
    AMBER_SOFT="#FFF4E6",
    NEG="#E11D48",
    NEG_SOFT="#FFF1F2",
    CODE="#0F172A",
    CODEFG="#E2E8F0",
)
PLOT_COLORS = ["#4F46E5", "#059669", "#F59E0B"]  # Qwen, DeepSeek, Gemma

# ----------------------------- prompt --------------------------------------
FEW_SHOT_3 = """Ulasan: "barangnya bagus banget, saya sangat suka dan puas!"
Sentimen: Positive

Ulasan: "kecewa sekali, baru dipakai sehari sudah rusak."
Sentimen: Negative

Ulasan: "pengiriman cepat, kurir ramah, kualitas standar."
Sentimen: Positive"""

FEW_SHOT_5 = """Ulasan: "barangnya bagus banget, saya sangat suka dan puas!"
Sentimen: Positive

Ulasan: "kecewa sekali, baru dipakai sehari sudah rusak."
Sentimen: Negative

Ulasan: "pengiriman cepat, kurir ramah, kualitas standar."
Sentimen: Positive

Ulasan: "tidak sesuai ekpektasi, bahan tipis dan kasar."
Sentimen: Negative

Ulasan: "lumayan bagus dengan harga segitu, mantap."
Sentimen: Positive"""

INSTRUKSI = 'Jawab HANYA dengan satu kata persis: "Positive" atau "Negative".'


def build_prompt(review_text: str, scenario_type: str = "zero_shot") -> str:
    if scenario_type == "zero_shot":
        return (
            f"Analisis sentimen dari ulasan produk berikut. {INSTRUKSI} "
            f"Jangan berikan kalimat atau penjelasan lain.\n"
            f'Ulasan: "{review_text}"\nSentimen:'
        )
    contoh = FEW_SHOT_3 if scenario_type == "few_shot_3" else FEW_SHOT_5
    return (
        f"Berikut adalah beberapa contoh analisis sentimen:\n{contoh}\n\n"
        f"Sekarang tentukan sentimen untuk ulasan baru di bawah ini. {INSTRUKSI}\n"
        f'Ulasan: "{review_text}"\nSentimen:'
    )


# ----------------------------- metrik & uji statistik ----------------------
def metrics_table(df, y_true, y_bin):
    rows, experiments = [], {}
    for m, ml in MODEL_NAMES.items():
        for s, sl in SCEN_NAMES.items():
            y_pred = df[f"{m}_Pred_{s}"].tolist()
            exp = f"{ml} - {sl}"
            experiments[exp] = y_pred
            rows.append({
                "Model & Skenario": exp,
                "Accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
                "Precision (macro)": round(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0) * 100, 2),
                "Recall (macro)": round(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0) * 100, 2),
                "F1 (macro)": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0) * 100, 2),
                "AUC": round(roc_auc_score(y_bin, df[f"{m}_Prob_{s}"]), 4),
                "Unknown": y_pred.count("Unknown"),
                "CM [[TN,FP],[FN,TP]]": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
            })
    return pd.DataFrame(rows), experiments


def wilson_table(experiments, y_true):
    rows = []
    for exp, y_pred in experiments.items():
        benar = sum(int(a == b) for a, b in zip(y_true, y_pred))
        lo, hi = proportion_confint(benar, len(y_true), alpha=0.05, method="wilson")
        rows.append({
            "Model & Skenario": exp,
            "Accuracy": f"{benar / len(y_true) * 100:.1f}%",
            "CI 95%": f"[{lo * 100:.1f}%, {hi * 100:.1f}%]",
        })
    return pd.DataFrame(rows)


def mcnemar_table(df, y_true):
    y = pd.Series(y_true)
    correct = {
        f"{m}|{s}": (df[f"{m}_Pred_{s}"].values == y.values)
        for m in MODEL_NAMES
        for s in SCEN_NAMES
    }
    pairs = []
    for m in MODEL_NAMES:
        for a, b in [("ZeroShot", "FewShot_3"), ("ZeroShot", "FewShot_5"), ("FewShot_3", "FewShot_5")]:
            pairs.append((f"{m}|{a}", f"{m}|{b}", f"{MODEL_NAMES[m]}: {SCEN_NAMES[a]} vs {SCEN_NAMES[b]}"))
    for s in SCEN_NAMES:
        for a, b in [("Qwen", "DeepSeek"), ("Qwen", "Gemma"), ("Gemma", "DeepSeek")]:
            pairs.append((f"{a}|{s}", f"{b}|{s}", f"{SCEN_NAMES[s]}: {MODEL_NAMES[a]} vs {MODEL_NAMES[b]}"))
    k = len(pairs)
    alpha_adj = 0.05 / k
    rows = []
    for ka, kb, label in pairs:
        only_a = int((correct[ka] & ~correct[kb]).sum())
        only_b = int((~correct[ka] & correct[kb]).sum())
        n = only_a + only_b
        p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5).pvalue
        rows.append({
            "Perbandingan": label,
            "Hanya A benar": only_a,
            "Hanya B benar": only_b,
            "p-value": p,
            "p Bonferroni": min(1.0, p * k),
            f"Signifikan (p < {alpha_adj:.4f})": "Ya" if p < alpha_adj else "Tidak",
        })
    return pd.DataFrame(rows)


# ----------------------------- page config & CSS ---------------------------
st.set_page_config(
    page_title="SentimenLLM · PRDECT-ID Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes growBar {
  from { width: 0%; }
}
@keyframes pulseDot {
  0%, 100% { transform: scale(1); opacity: 1; }
  50% { transform: scale(1.35); opacity: 0.7; }
}

html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: @INK@;
}
.stApp { background: @BG@; }

/* Sembunyikan chrome bawaan Streamlit tapi pertahankan tombol toggle sidebar mobile */
#MainMenu, footer { visibility: hidden; height: 0; }
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.5rem;
}

.block-container {
  max-width: 1320px;
  padding-top: 1.2rem !important;
  padding-bottom: 3rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
}

/* ---------------- Sidebar SaaS ---------------- */
section[data-testid="stSidebar"] {
  background: @SURFACE@ !important;
  border-right: 1px solid @LINE@ !important;
  width: 260px !important;
}
section[data-testid="stSidebar"] > div {
  padding-top: 1rem !important;
}
.sb-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 6px 14px;
  border-bottom: 1px solid @LINE@;
  margin-bottom: 12px;
}
.sb-logo {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: #101828;
  color: #FFFFFF;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 0.95rem;
  box-shadow: 0 2px 6px rgba(16, 24, 40, 0.16);
}
.sb-title { font-weight: 700; font-size: 0.95rem; line-height: 1.2; color: @INK@; }
.sb-sub { font-size: 0.75rem; color: @MUTED@; }
.sb-group {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  color: #98A2B3;
  text-transform: uppercase;
  margin: 14px 6px 6px;
}

/* Tombol navigasi di sidebar */
section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: flex-start !important;
  text-align: left !important;
  border-radius: 10px !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  color: #475467 !important;
  font-weight: 500 !important;
  font-size: 0.875rem !important;
  padding: 0.5rem 0.75rem !important;
  transition: all 0.18s ease !important;
  margin-bottom: 2px !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: #F2F4F7 !important;
  color: @INK@ !important;
  transform: translateX(2px);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: @AMBER_SOFT@ !important;
  color: #B45309 !important;
  font-weight: 600 !important;
  border-color: #FDE68A !important;
}
.sb-footer {
  margin-top: 18px;
  padding: 12px;
  background: #F9FAFB;
  border: 1px solid @LINE@;
  border-radius: 12px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.sb-avatar {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  background: @GREEN@;
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 0.8rem;
  flex-shrink: 0;
}

/* ---------------- Top Header & Banner ---------------- */
.topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 16px;
  animation: fadeInUp 0.35s ease both;
}
.topbar h1 {
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0;
  color: @INK@;
}
.topbar p {
  font-size: 0.875rem;
  color: @MUTED@;
  margin: 3px 0 0;
}
.insight-banner {
  background: @GREEN_SOFT@;
  border: 1px solid @GREEN_BORDER@;
  border-radius: 12px;
  padding: 12px 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 18px;
  animation: fadeInUp 0.4s ease both;
}
.insight-left { display: flex; align-items: center; gap: 12px; flex: 1; min-width: 240px; }
.insight-icon {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: @GREEN@;
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1rem;
  flex-shrink: 0;
}
.insight-title { font-size: 0.875rem; font-weight: 600; color: #064E3B; }
.insight-sub { font-size: 0.8rem; color: #047857; margin-top: 1px; }

/* ---------------- KPI Cards ---------------- */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
  margin-bottom: 18px;
}
.kpi-card {
  background: @SURFACE@;
  border: 1px solid @LINE@;
  border-radius: 14px;
  padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
  animation: fadeInUp 0.45s ease both;
}
.kpi-card:nth-child(2) { animation-delay: 0.06s; }
.kpi-card:nth-child(3) { animation-delay: 0.12s; }
.kpi-card:nth-child(4) { animation-delay: 0.18s; }
.kpi-card:hover {
  transform: translateY(-3px);
  box-shadow: 0 10px 24px rgba(16, 24, 40, 0.07);
  border-color: #D0D5DD;
}
.kpi-label { font-size: 0.78rem; font-weight: 500; color: @MUTED@; }
.kpi-val {
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: @INK@;
  margin: 4px 0 2px;
}
.kpi-sub { font-size: 0.76rem; color: @GREEN@; font-weight: 500; }

/* ---------------- SaaS Dashboard Cards ---------------- */
.saas-card {
  background: @SURFACE@;
  border: 1px solid @LINE@;
  border-radius: 14px;
  padding: 18px 20px;
  box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
  animation: fadeInUp 0.5s ease both;
  height: 100%;
}
.saas-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 10px 26px rgba(16, 24, 40, 0.06);
  border-color: #D0D5DD;
}
.card-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  margin-bottom: 12px;
}
.card-title { font-size: 0.98rem; font-weight: 600; color: @INK@; margin: 0; }
.card-sub { font-size: 0.78rem; color: @MUTED@; margin: 2px 0 0; }

/* Tabel Leaderboard & Sumber */
.saas-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
}
.saas-table th {
  text-align: left;
  font-size: 0.73rem;
  font-weight: 600;
  color: @MUTED@;
  padding: 8px 6px;
  border-bottom: 1px solid @LINE@;
}
.saas-table td {
  padding: 9px 6px;
  border-bottom: 1px solid #F2F4F7;
  color: @INK@;
  vertical-align: middle;
  transition: background 0.15s ease;
}
.saas-table tr:last-child td { border-bottom: none; }
.saas-table tbody tr:hover td { background: #F9FAFB; }

.model-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-weight: 500;
}
.model-ico {
  width: 24px;
  height: 24px;
  border-radius: 7px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.68rem;
  font-weight: 700;
  flex-shrink: 0;
}
.dot-live {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  margin-right: 6px;
}
.cls-pill {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
}

/* Progress Bars Komposisi */
.comp-row {
  display: grid;
  grid-template-columns: 165px 1fr 48px;
  align-items: center;
  gap: 10px;
  margin-bottom: 11px;
  font-size: 0.81rem;
}
.comp-label { display: flex; align-items: center; gap: 7px; color: #344054; font-weight: 500; }
.comp-track {
  height: 9px;
  background: #F2F4F7;
  border-radius: 999px;
  overflow: hidden;
}
.comp-fill {
  height: 100%;
  border-radius: 999px;
  animation: growBar 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.comp-pct { text-align: right; font-weight: 600; color: @INK@; }

.mention-box {
  margin-top: 14px;
  padding: 11px 13px;
  background: #F9FAFB;
  border: 1px solid @LINE@;
  border-radius: 10px;
  display: flex;
  align-items: flex-start;
  gap: 10px;
}

/* Review Explorer Cards */
.rv-card {
  background: @SURFACE@;
  border: 1px solid @LINE@;
  border-radius: 14px;
  padding: 16px 18px;
  margin: 10px 0;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
  animation: fadeInUp 0.35s ease both;
}
.rv-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 20px rgba(16, 24, 40, 0.05);
}
.rv-card .meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  color: @MUTED@;
  font-size: 0.8rem;
  margin-bottom: 8px;
}
.rv-card .rv { font-size: 0.96rem; line-height: 1.6; margin: 0 0 12px; color: @INK@; }
.rv-card mark { background: #FEF08A; color: @INK@; padding: 0 3px; border-radius: 4px; }
.tag { padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.74rem; }
.tag.pos { background: @GREEN_SOFT@; color: @GREEN@; }
.tag.neg { background: @NEG_SOFT@; color: @NEG@; }

.preds {
  display: grid;
  grid-template-columns: 165px repeat(3, 1fr);
  gap: 6px 8px;
  align-items: center;
  font-size: 0.8rem;
  border-top: 1px dashed @LINE@;
  padding-top: 10px;
}
.preds .h { color: @MUTED@; font-weight: 600; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.04em; }
.chip {
  padding: 4px 8px;
  border-radius: 8px;
  text-align: center;
  font-weight: 500;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
}
.chip.ok { background: @GREEN_SOFT@; color: @GREEN@; }
.chip.bad { background: @NEG_SOFT@; color: @NEG@; }

/* Buttons & Code */
.stButton > button {
  border-radius: 10px;
  border: 1px solid @LINE@;
  background: @SURFACE@;
  color: @INK@;
  font-weight: 500;
  font-size: 0.83rem;
  transition: all 0.18s ease;
}
.stButton > button:hover {
  border-color: #D0D5DD;
  background: #F9FAFB;
}
div[data-testid="stCodeBlock"] pre { background: @CODE@ !important; border-radius: 12px; }
div[data-testid="stCodeBlock"] code { color: @CODEFG@ !important; font-family: 'JetBrains Mono', monospace !important; }
.code-title { font-weight: 600; margin: 18px 0 6px; font-size: 0.95rem; }
.code-title span {
  display: inline-block; width: 22px; height: 22px; line-height: 22px;
  text-align: center; border-radius: 50%; background: @PRIMARY@; color: #fff;
  font-size: 0.75rem; margin-right: 8px;
}
.foot {
  color: @MUTED@;
  font-size: 0.82rem;
  border-top: 1px solid @LINE@;
  margin-top: 34px;
  padding-top: 14px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}

/* Responsif Tablet & Mobile */
@media (max-width: 960px) {
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 600px) {
  .kpi-grid { grid-template-columns: 1fr; }
  .comp-row { grid-template-columns: 130px 1fr 42px; }
  .preds { grid-template-columns: 105px repeat(3, 1fr); font-size: 0.74rem; }
}
</style>
"""
for k, v in C.items():
    CSS = CSS.replace(f"@{k}@", v)
st.markdown(CSS, unsafe_allow_html=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": C["LINE"],
    "axes.labelcolor": C["MUTED"],
    "xtick.color": C["MUTED"],
    "ytick.color": C["MUTED"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": C["SURFACE"],
    "axes.facecolor": C["SURFACE"],
})


# ----------------------------- data (di-cache) -----------------------------
@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS)


@st.cache_data
def load_tables():
    df_ = load_predictions()
    y_true_ = df_["Sentiment"].tolist()
    y_bin_ = (df_["Sentiment"] == "Positive").astype(int).values

    def baca(nama, hitung):
        f = RESULTS_DIR / nama
        return pd.read_csv(f) if f.exists() else hitung()

    rekap_ = baca("rekapitulasi_metrik_evaluasi_3model.csv", lambda: metrics_table(df_, y_true_, y_bin_)[0])
    ci_ = baca("selang_kepercayaan_wilson.csv", lambda: wilson_table(metrics_table(df_, y_true_, y_bin_)[1], y_true_))
    viz_ = pd.read_csv(RESULTS_DIR / "metrik_bootstrap_acc_f1.csv")
    mc_ = baca("uji_mcnemar_bonferroni.csv", lambda: mcnemar_table(df_, y_true_))
    return rekap_, ci_, viz_, mc_


df = load_predictions()
rekap, ci, viz, mc = load_tables()
y_true = df["Sentiment"].tolist()
y_bin = (df["Sentiment"] == "Positive").astype(int).values
exp_names = [f"{ml} - {sl}" for ml in MODEL_NAMES.values() for sl in SCEN_NAMES.values()]
exp_key = {f"{ml} - {sl}": (m, s) for m, ml in MODEL_NAMES.items() for s, sl in SCEN_NAMES.items()}
best = rekap.sort_values("Accuracy", ascending=False).iloc[0]


def idn(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


# ----------------------------- session state -------------------------------
if "page" not in st.session_state:
    st.session_state["page"] = "Dashboard"
if "show_banner" not in st.session_state:
    st.session_state["show_banner"] = True
if "q" not in st.session_state:
    st.session_state["q"] = "kecewa"
if "chart_metric" not in st.session_state:
    st.session_state["chart_metric"] = "Accuracy"


def go(page_name: str):
    st.session_state["page"] = page_name


# ----------------------------- interactive SVG chart -----------------------
def render_interactive_line_chart(metric_mode: str):
    """Render grafik garis SVG interaktif dengan animasi draw-in & tooltip hover."""
    x_labels = list(SCEN_NAMES.values())  # Zero-Shot, 3-Shot, 5-Shot
    series = []
    for (mk, ml), col in zip(MODEL_NAMES.items(), PLOT_COLORS):
        vals = []
        for sk, sl in SCEN_NAMES.items():
            row = rekap[rekap["Model & Skenario"] == f"{ml} - {sl}"].iloc[0]
            if metric_mode == "Accuracy":
                vals.append(float(row["Accuracy"]))
            elif metric_mode == "Macro-F1":
                vals.append(float(row["F1 (macro)"]))
            else:
                vals.append(round(float(row["AUC"]) * 100, 2))
        series.append({"name": ml, "color": col, "values": vals})

    all_v = [v for s in series for v in s["values"]]
    y_min = max(0, int((min(all_v) - 6) // 5 * 5))
    y_max = min(100, int((max(all_v) + 6) // 5 * 5 + 5))
    if y_max <= y_min:
        y_min, y_max = 40, 100

    payload = json.dumps({"labels": x_labels, "series": series, "yMin": y_min, "yMax": y_max, "unit": "%" if metric_mode != "AUC" else " (×100)"})

    chart_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, sans-serif; }}
      body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
      .wrap {{ position: relative; width: 100%; }}
      svg {{ width: 100%; height: 240px; overflow: visible; }}
      .grid-line {{ stroke: #F2F4F7; stroke-width: 1; }}
      .axis-txt {{ fill: #98A2B3; font-size: 11px; }}
      .line-path {{
        fill: none;
        stroke-width: 2.6;
        stroke-linecap: round;
        stroke-linejoin: round;
        stroke-dasharray: 800;
        stroke-dashoffset: 800;
        animation: draw 1.1s cubic-bezier(0.22, 1, 0.36, 1) forwards;
      }}
      @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
      .pt {{ cursor: pointer; transition: r 0.15s ease; }}
      .pt:hover {{ r: 6.5; }}
      .legend {{
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 16px;
        margin-top: 6px;
        font-size: 12px;
        color: #475467;
      }}
      .leg-item {{ display: flex; align-items: center; gap: 6px; font-weight: 500; }}
      .leg-dot {{ width: 9px; height: 9px; border-radius: 3px; }}
      .tooltip {{
        position: absolute;
        pointer-events: none;
        background: #101828;
        color: #fff;
        padding: 8px 11px;
        border-radius: 9px;
        font-size: 12px;
        box-shadow: 0 8px 20px rgba(16, 24, 40, 0.22);
        opacity: 0;
        transform: translate(-50%, -110%);
        transition: opacity 0.15s ease;
        white-space: nowrap;
        z-index: 10;
      }}
    </style>
    </head>
    <body>
      <div class="wrap">
        <div id="tip" class="tooltip"></div>
        <svg id="chart" viewBox="0 0 520 230"></svg>
        <div id="legend" class="legend"></div>
      </div>
      <script>
        const data = {payload};
        const svg = document.getElementById('chart');
        const tip = document.getElementById('tip');
        const leg = document.getElementById('legend');
        const W = 520, H = 230, padL = 42, padR = 26, padT = 16, padB = 28;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const ns = "http://www.w3.org/2000/svg";

        function el(tag, attrs) {{
          const node = document.createElementNS(ns, tag);
          for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
          return node;
        }}

        // Grid Y
        const steps = 4;
        for (let i = 0; i <= steps; i++) {{
          const val = data.yMin + (data.yMax - data.yMin) * (i / steps);
          const y = padT + plotH - (i / steps) * plotH;
          svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, class: 'grid-line' }}));
          const txt = el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', class: 'axis-txt' }});
          txt.textContent = val.toFixed(0) + '%';
          svg.appendChild(txt);
        }}

        // Label X
        const xs = data.labels.map((_, i) => padL + (i / (data.labels.length - 1)) * plotW);
        data.labels.forEach((lbl, i) => {{
          const txt = el('text', {{ x: xs[i], y: H - 6, 'text-anchor': 'middle', class: 'axis-txt' }});
          txt.textContent = lbl;
          svg.appendChild(txt);
        }});

        // Series
        data.series.forEach((s) => {{
          const pts = s.values.map((v, i) => {{
            const y = padT + plotH - ((v - data.yMin) / (data.yMax - data.yMin)) * plotH;
            return [xs[i], y, v];
          }});
          const d = pts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
          svg.appendChild(el('path', {{ d, stroke: s.color, class: 'line-path' }}));

          pts.forEach((p, idx) => {{
            const c = el('circle', {{
              cx: p[0], cy: p[1], r: 4.5,
              fill: '#fff', stroke: s.color, 'stroke-width': 2.5, class: 'pt'
            }});
            c.addEventListener('mouseenter', (e) => {{
              tip.innerHTML = `<strong>${{s.name}}</strong><br>${{data.labels[idx]}}: <b>${{p[2].toFixed(2)}}%</b>`;
              const rect = svg.getBoundingClientRect();
              tip.style.left = (p[0] / W * rect.width) + 'px';
              tip.style.top = (p[1] / H * rect.height) + 'px';
              tip.style.opacity = 1;
            }});
            c.addEventListener('mouseleave', () => {{ tip.style.opacity = 0; }});
            svg.appendChild(c);
          }});

          const item = document.createElement('div');
          item.className = 'leg-item';
          item.innerHTML = `<span class="leg-dot" style="background:${{s.color}}"></span>${{s.name}}`;
          leg.appendChild(item);
        }});
      </script>
    </body>
    </html>
    """
    components.html(chart_html, height=275)


# ----------------------------- Sidebar -------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <div class="sb-logo">SL</div>
      <div>
        <div class="sb-title">SentimenLLM</div>
        <div class="sb-sub">PRDECT-ID Benchmark</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    quick_q = st.text_input("Cari ulasan cepat", placeholder="Ketik kata kunci...", label_visibility="collapsed")
    if quick_q:
        st.session_state["q"] = quick_q
        if st.session_state["page"] != "Cari Ulasan":
            st.session_state["page"] = "Cari Ulasan"
            st.rerun()

    NAV_GROUPS = [
        ("OVERVIEW", [
            ("Dashboard", "⊞  Dashboard"),
            ("Ringkasan Eksekutif", "≡  Ringkasan Eksekutif"),
            ("Skenario Prompt", "◈  Skenario Prompt"),
        ]),
        ("ANALYTICS", [
            ("Cari Ulasan", "⌕  Cari Ulasan"),
            ("Performa Model", "◔  Performa Model"),
            ("Uji Statistik", "∑  Uji Statistik"),
        ]),
        ("DOKUMENTASI", [
            ("Contoh Penggunaan", "⌘  Contoh Penggunaan"),
        ]),
    ]

    for grp, items in NAV_GROUPS:
        st.markdown(f'<div class="sb-group">{grp}</div>', unsafe_allow_html=True)
        for key, label in items:
            is_active = st.session_state["page"] == key
            st.button(
                label,
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                on_click=go,
                args=(key,),
                use_container_width=True,
            )

    st.markdown(f"""
    <div class="sb-footer">
      <div class="sb-avatar">ID</div>
      <div>
        <div style="font-size:0.82rem;font-weight:600;color:#101828;">UMM · PRDECT-ID</div>
        <div style="font-size:0.72rem;color:#667085;">{len(df)} ulasan · 3 LLM terbuka</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------- Top Header & Insight Banner -----------------
PAGE_SUB = {
    "Dashboard": "Pantau performa klasifikasi sentimen 3 LLM terbuka pada 500 ulasan e-commerce Indonesia.",
    "Ringkasan Eksekutif": "Temuan utama eksperimen zero-shot, 3-shot, dan 5-shot pada dataset PRDECT-ID.",
    "Skenario Prompt": "Bandingkan konstruksi prompt Zero-Shot, 3-Shot, dan 5-Shot beserta akurasi tiap model.",
    "Cari Ulasan": "Telusuri 500 ulasan uji dan bandingkan prediksi dari seluruh 9 konfigurasi model.",
    "Performa Model": "Leaderboard lengkap, interval kepercayaan bootstrap 95%, Confusion Matrix, dan Kurva ROC.",
    "Uji Statistik": "Uji McNemar exact dengan koreksi Bonferroni (18 perbandingan) dan CI Wilson 95%.",
    "Contoh Penggunaan": "Panduan penggunaan dashboard, reproduksi Code Ocean, dan cuplikan kode Python.",
}

h_left, h_right = st.columns([3, 2])
with h_left:
    st.markdown(f"""
    <div class="topbar">
      <div>
        <h1>{html.escape(st.session_state['page'])}</h1>
        <p>{PAGE_SUB[st.session_state['page']]}</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

with h_right:
    c_dl, c_cap = st.columns([1, 1])
    with c_dl:
        st.download_button(
            "⬇ Ekspor Rekap CSV",
            data=rekap.drop(columns=["CM [[TN,FP],[FN,TP]]"]).to_csv(index=False).encode("utf-8"),
            file_name="rekap_metrik_sentimen_llm.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c_cap:
        st.link_button("↗ Code Ocean", CAPSULE_URL, use_container_width=True)

if st.session_state["show_banner"]:
    b1, b2, b3 = st.columns([7, 1.5, 0.6])
    with b1:
        st.markdown(f"""
        <div class="insight-banner" style="margin-bottom:0;">
          <div class="insight-left">
            <div class="insight-icon">✦</div>
            <div>
              <div class="insight-title">Insight Utama: {html.escape(best['Model & Skenario'])} mencapai akurasi tertinggi {idn(best['Accuracy'])}%</div>
              <div class="insight-sub">Gemma-2-2B (2B) tidak berbeda signifikan dari Qwen2.5-7B (7B), sedangkan DeepSeek turun signifikan pada 5-shot.</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    with b2:
        st.button("Lihat Detail ↗", key="banner_detail", on_click=go, args=("Performa Model",), use_container_width=True)
    with b3:
        if st.button("✕", key="banner_close", use_container_width=True):
            st.session_state["show_banner"] = False
            st.rerun()
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)


# ===========================================================================
# HALAMAN 1: DASHBOARD (2x2 Grid sesuai referensi)
# ===========================================================================
page = st.session_state["page"]

if page == "Dashboard":
    pos_cnt = int((df["Sentiment"] == "Positive").sum())
    neg_cnt = int((df["Sentiment"] == "Negative").sum())
    total_pred = f"{len(df) * 9:,}".replace(",", ".")

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Ulasan Uji</div>
        <div class="kpi-val">{len(df)}</div>
        <div class="kpi-sub">{pos_cnt} Positif · {neg_cnt} Negatif</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Konfigurasi Dievaluasi</div>
        <div class="kpi-val">9</div>
        <div class="kpi-sub">3 LLM × 3 Skenario Prompt</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Prediksi</div>
        <div class="kpi-val">{total_pred}</div>
        <div class="kpi-sub">100% tervalidasi pada PRDECT-ID</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Akurasi Tertinggi</div>
        <div class="kpi-val">{idn(best['Accuracy'])}%</div>
        <div class="kpi-sub">{html.escape(best['Model & Skenario'])}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Baris 1 Grid: Grafik Tren (Kiri) & Leaderboard (Kanan)
    row1_l, row1_r = st.columns([1.08, 1], gap="medium")

    with row1_l:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        ch_l, ch_r = st.columns([1.4, 1.2])
        with ch_l:
            st.markdown("""
            <div class="card-head" style="margin-bottom:4px;">
              <div>
                <div class="card-title">Performa Model per Skenario</div>
                <div class="card-sub">Perbandingan Zero-Shot, 3-Shot, dan 5-Shot</div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        with ch_r:
            m_choice = st.radio(
                "Metrik",
                ["Accuracy", "Macro-F1", "AUC"],
                horizontal=True,
                label_visibility="collapsed",
                key="dash_metric_radio",
            )
        render_interactive_line_chart(m_choice)
        st.markdown("</div>", unsafe_allow_html=True)

    with row1_r:
        top6 = rekap.sort_values("Accuracy", ascending=False).head(6).reset_index(drop=True)
        rows_html = ""
        for idx, r in top6.iterrows():
            exp = r["Model & Skenario"]
            mkey = next((k for k, v in MODEL_NAMES.items() if exp.startswith(v)), "Qwen")
            code, bg, fg = MODEL_BADGE[mkey]
            f1_val = float(r["F1 (macro)"])
            dot_col = "#10B981" if f1_val >= 85 else ("#F59E0B" if f1_val >= 75 else "#EF4444")
            rows_html += f"""
            <tr>
              <td style="color:#667085;font-weight:600;">{idx + 1}</td>
              <td>
                <div class="model-pill">
                  <span class="model-ico" style="background:{bg};color:{fg};">{code}</span>
                  <span>{html.escape(exp)}</span>
                </div>
              </td>
              <td style="font-weight:600;">{idn(r['Accuracy'])}%</td>
              <td><span class="dot-live" style="background:{dot_col};"></span>{idn(f1_val, 1)}%</td>
              <td style="font-weight:600;">{idn(r['AUC'], 3)}</td>
            </tr>
            """
        st.markdown(f"""
        <div class="saas-card">
          <div class="card-head">
            <div>
              <div class="card-title">Leaderboard Performa Model</div>
              <div class="card-sub">Peringkat teratas berdasarkan akurasi klasifikasi</div>
            </div>
          </div>
          <table class="saas-table">
            <thead>
              <tr><th>#</th><th>Model & Skenario</th><th>Accuracy</th><th>Macro-F1</th><th>AUC</th></tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
        """, unsafe_allow_html=True)
        st.button("Lihat semua leaderboard ›", key="dash_to_perf", on_click=go, args=("Performa Model",))

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Baris 2 Grid: Kategori Produk (Kiri) & Komposisi Konsistensi (Kanan)
    row2_l, row2_r = st.columns([1.08, 1], gap="medium")

    with row2_l:
        best_m, best_s = exp_key[best["Model & Skenario"]]
        top_cats = df["Category"].value_counts().head(6).index.tolist()
        cat_rows = ""
        for cat in top_cats:
            sub = df[df["Category"] == cat]
            acc_cat = (sub[f"{best_m}_Pred_{best_s}"] == sub["Sentiment"]).mean() * 100
            pos_ratio = (sub["Sentiment"] == "Positive").mean() * 100
            if pos_ratio >= 58:
                cls_lbl, cls_bg, cls_fg = "Positif Dominan", "#ECFDF5", "#059669"
            elif pos_ratio <= 42:
                cls_lbl, cls_bg, cls_fg = "Negatif Dominan", "#FFF1F2", "#E11D48"
            else:
                cls_lbl, cls_bg, cls_fg = "Seimbang", "#EFF6FF", "#2563EB"
            cat_rows += f"""
            <tr>
              <td style="font-weight:500;">{html.escape(str(cat))}</td>
              <td>{len(sub)} ulasan</td>
              <td style="font-weight:600;">{idn(acc_cat, 1)}%</td>
              <td><span class="cls-pill" style="background:{cls_bg};color:{cls_fg};">{cls_lbl}</span></td>
            </tr>
            """
        st.markdown(f"""
        <div class="saas-card">
          <div class="card-head">
            <div>
              <div class="card-title">Performa per Kategori Produk</div>
              <div class="card-sub">Akurasi {html.escape(best['Model & Skenario'])} pada 6 kategori terbanyak</div>
            </div>
          </div>
          <table class="saas-table">
            <thead>
              <tr><th>Kategori</th><th>Jumlah</th><th>Akurasi</th><th>Distribusi</th></tr>
            </thead>
            <tbody>{cat_rows}</tbody>
          </table>
        </div>
        """, unsafe_allow_html=True)

    with row2_r:
        cols_pred = [f"{m}_Pred_{s}" for m in MODEL_NAMES for s in SCEN_NAMES]
        correct_counts = df.apply(lambda r: sum(r[c] == r["Sentiment"] for c in cols_pred), axis=1)
        buckets = [
            ("Sepakat Benar (9/9)", int((correct_counts == 9).sum()), "#6366F1"),
            ("Mayoritas Benar (6–8/9)", int(((correct_counts >= 6) & (correct_counts <= 8)).sum()), "#10B981"),
            ("Terbelah (4–5/9)", int(((correct_counts >= 4) & (correct_counts <= 5)).sum()), "#F59E0B"),
            ("Mayoritas Salah (1–3/9)", int(((correct_counts >= 1) & (correct_counts <= 3)).sum()), "#EC4899"),
            ("Semua Salah (0/9)", int((correct_counts == 0).sum()), "#94A3B8"),
        ]
        bars_html = ""
        for lbl, cnt, col in buckets:
            pct = cnt / len(df) * 100
            bars_html += f"""
            <div class="comp-row">
              <div class="comp-label"><span class="dot-live" style="background:{col};margin-right:2px;"></span>{lbl}</div>
              <div class="comp-track"><div class="comp-fill" style="width:{pct:.1f}%;background:{col};"></div></div>
              <div class="comp-pct">{idn(pct, 0)}%</div>
            </div>
            """

        hard_row = df[correct_counts <= 3].iloc[0] if (correct_counts <= 3).any() else df.iloc[0]
        snippet = html.escape(str(hard_row["Customer Review"])[:105]) + "..."
        st.markdown(f"""
        <div class="saas-card">
          <div class="card-head">
            <div>
              <div class="card-title">Komposisi Konsistensi Prediksi</div>
              <div class="card-sub">Tingkat kesepakatan benar dari 9 konfigurasi pada 500 ulasan</div>
            </div>
          </div>
          {bars_html}
          <div class="mention-box">
            <span class="model-ico" style="background:#FFF1F2;color:#E11D48;">!</span>
            <div>
              <div style="font-size:0.77rem;font-weight:600;color:#101828;">Contoh Kasus Sulit ({html.escape(str(hard_row['Category']))} · {hard_row['Sentiment']})</div>
              <div style="font-size:0.76rem;color:#667085;margin-top:2px;">“{snippet}”</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.button("Telusuri ulasan sulit ›", key="dash_to_search", on_click=go, args=("Cari Ulasan",))


# ===========================================================================
# HALAMAN 2: RINGKASAN EKSEKUTIF
# ===========================================================================
elif page == "Ringkasan Eksekutif":
    st.markdown("""
    <div class="saas-card" style="margin-bottom:16px;">
      <div class="card-title" style="font-size:1.05rem;">Ringkasan Eksperimen SentimenLLM · PRDECT-ID</div>
      <p style="color:#475467;font-size:0.9rem;line-height:1.65;margin-top:8px;">
        Penelitian ini mengevaluasi tiga Large Language Model (LLM) terbuka — <b>Qwen2.5-7B</b>,
        <b>DeepSeek-R1-Distill-7B</b>, dan <b>Gemma-2-2B</b> — tanpa proses fine-tuning pada <b>500 ulasan uji</b>
        e-commerce Indonesia (dataset PRDECT-ID). Setiap model diuji dengan tiga skenario prompt:
        <i>Zero-Shot</i>, <i>3-Shot</i>, dan <i>5-Shot</i>, menghasilkan total <b>4.500 prediksi</b>.
      </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    for col, (mkey, ml) in zip([c1, c2, c3], MODEL_NAMES.items()):
        sub = rekap[rekap["Model & Skenario"].str.startswith(ml)]
        top_m = sub.sort_values("Accuracy", ascending=False).iloc[0]
        code, bg, fg = MODEL_BADGE[mkey]
        col.markdown(f"""
        <div class="saas-card">
          <div class="model-pill" style="margin-bottom:10px;">
            <span class="model-ico" style="background:{bg};color:{fg};">{code}</span>
            <span style="font-weight:700;font-size:0.95rem;">{ml}</span>
          </div>
          <div style="font-size:1.65rem;font-weight:700;color:#101828;">{idn(top_m['Accuracy'])}%</div>
          <div style="font-size:0.8rem;color:#667085;margin-bottom:10px;">Terbaik pada {top_m['Model & Skenario'].split(' - ')[1]}</div>
          <div style="font-size:0.8rem;color:#344054;border-top:1px solid #F2F4F7;padding-top:8px;">
            Macro-F1: <b>{idn(top_m['F1 (macro)'], 2)}%</b> · AUC: <b>{idn(top_m['AUC'], 4)}</b>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="saas-card">
      <div class="card-title">Poin Temuan Statistik</div>
      <ul style="color:#475467;font-size:0.88rem;line-height:1.75;margin:10px 0 0;padding-left:18px;">
        <li><b>Qwen2.5-7B</b> mencatat akurasi tertinggi secara numerik, namun selisihnya dengan <b>Gemma-2-2B</b> (yang berukuran 3,5× lebih kecil) tidak signifikan secara statistik pada uji McNemar.</li>
        <li><b>Few-shot tidak selalu unggul:</b> penambahan contoh hingga 5-shot justru menurunkan performa <b>DeepSeek-R1-Distill-7B</b> secara signifikan (p Bonferroni &lt; 0,0028).</li>
        <li>Output <code>Unknown</code> (format jawaban di luar "Positive"/"Negative") dihitung sebagai prediksi salah dalam perhitungan akurasi dan Macro-F1.</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)


# ===========================================================================
# HALAMAN 3: SKENARIO PROMPT
# ===========================================================================
elif page == "Skenario Prompt":
    ulasan = st.text_area("Masukkan contoh ulasan untuk melihat simulasi prompt:", df["Cleaned_Review"].iloc[0], height=85)
    URAIAN = {
        "ZeroShot": ("Zero-Shot", "0 contoh", "Model hanya diberi instruksi klasifikasi tanpa contoh jawaban."),
        "FewShot_3": ("3-Shot", "3 contoh", "Instruksi ditambah 3 contoh berlabel (Positive, Negative, Positive)."),
        "FewShot_5": ("5-Shot", "5 contoh", "Instruksi ditambah 5 contoh berlabel (3 Positive, 2 Negative)."),
    }
    for skey, (sl, jml, ket_) in URAIAN.items():
        st.markdown(f"""
        <div class="saas-card" style="margin:12px 0 8px;">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
            <span class="tag pos">{sl}</span>
            <span style="font-size:0.8rem;color:#667085;font-weight:500;">{jml}</span>
          </div>
          <div style="font-size:0.9rem;color:#344054;">{ket_}</div>
        </div>
        """, unsafe_allow_html=True)
        cm_ = st.columns(3, gap="medium")
        for col, (mkey, ml) in zip(cm_, MODEL_NAMES.items()):
            r = rekap[rekap["Model & Skenario"] == f"{ml} - {sl}"].iloc[0]
            code, bg, fg = MODEL_BADGE[mkey]
            col.markdown(f"""
            <div class="kpi-card" style="padding:14px 16px;">
              <div class="model-pill" style="margin-bottom:6px;">
                <span class="model-ico" style="background:{bg};color:{fg};">{code}</span>
                <span style="font-size:0.82rem;">{ml}</span>
              </div>
              <div class="kpi-val" style="font-size:1.45rem;">{idn(r['Accuracy'])}%</div>
              <div class="kpi-sub" style="color:#667085;">Macro-F1 {idn(r['F1 (macro)'], 2)}%</div>
            </div>
            """, unsafe_allow_html=True)
        with st.expander(f"Lihat template prompt {sl}"):
            st.code(build_prompt(ulasan.strip().lower(), SCENARIOS[skey][1]), language="text", wrap_lines=True)


# ===========================================================================
# HALAMAN 4: CARI ULASAN
# ===========================================================================
elif page == "Cari Ulasan":
    CONTOH = ["kecewa", "bagus", "rusak", "cepat", "tidak sesuai", "puas"]

    def set_q(v):
        st.session_state["q"] = v

    st.text_input("Kata kunci ulasan", key="q", placeholder="mis. kecewa, bagus, rusak ...")
    cols = st.columns(len(CONTOH))
    for c, v in zip(cols, CONTOH):
        c.button(v, key=f"ex_{v}", on_click=set_q, args=(v,), use_container_width=True)

    f1, f2, f3, f4 = st.columns([1, 1.2, 1.3, 0.9])
    kelas = f1.selectbox("Label sebenarnya", ["Semua", "Positive", "Negative"])
    kategori = f2.selectbox("Kategori produk", ["Semua"] + sorted(df["Category"].dropna().unique().tolist()))
    salah = f3.checkbox("Hanya yang salah ≥ 1 konfigurasi")
    batas = f4.selectbox("Maksimal tampil", [5, 10, 20, 50], index=1)

    q = st.session_state["q"].strip().lower()
    cols_pred = [f"{m}_Pred_{s}" for m in MODEL_NAMES for s in SCEN_NAMES]
    mask = pd.Series(True, index=df.index)
    if q:
        mask &= df["Cleaned_Review"].fillna("").str.lower().str.contains(q, regex=False)
    if kelas != "Semua":
        mask &= df["Sentiment"] == kelas
    if kategori != "Semua":
        mask &= df["Category"] == kategori
    if salah:
        mask &= df.apply(lambda r: any(r[c] != r["Sentiment"] for c in cols_pred), axis=1)

    hasil = df[mask]
    ket = f'untuk “{html.escape(q)}”' if q else ""
    st.markdown(f"**{len(hasil)} ulasan ditemukan** {ket}", unsafe_allow_html=True)

    pat = re.compile(re.escape(html.escape(q)), re.I) if q else None
    for _, row in hasil.head(batas).iterrows():
        teks = html.escape(str(row["Customer Review"]))
        if pat:
            teks = pat.sub(lambda m_: f"<mark>{m_.group(0)}</mark>", teks)
        tag = "pos" if row["Sentiment"] == "Positive" else "neg"
        grid = '<div class="h">Model</div>' + "".join(
            f'<div class="h" style="text-align:center">{sl}</div>' for sl in SCEN_NAMES.values()
        )
        for m, ml in MODEL_NAMES.items():
            grid += f"<div style='font-weight:500'>{ml}</div>"
            for s in SCEN_NAMES:
                pred, prob = row[f"{m}_Pred_{s}"], row[f"{m}_Prob_{s}"]
                ok = pred == row["Sentiment"]
                if pred == "Unknown":
                    isi = "?"
                else:
                    conf = prob if pred == "Positive" else 1 - prob
                    isi = f"{pred[:3]} {idn(conf, 2)}"
                grid += f'<div class="chip {"ok" if ok else "bad"}">{"✓" if ok else "✗"} {isi}</div>'
        st.markdown(f"""
        <div class="rv-card">
          <div class="meta">
            <span class="tag {tag}">{row['Sentiment']}</span>
            <span>★ {row['Customer Rating']}</span>
            <span>·</span>
            <span>{html.escape(str(row['Category']))}</span>
          </div>
          <p class="rv">{teks}</p>
          <div class="preds">{grid}</div>
        </div>
        """, unsafe_allow_html=True)
    if len(hasil) > batas:
        st.caption(f"Menampilkan {batas} dari {len(hasil)} hasil.")


# ===========================================================================
# HALAMAN 5: PERFORMA MODEL
# ===========================================================================
elif page == "Performa Model":
    st.markdown('<div class="saas-card" style="margin-bottom:16px;"><div class="card-title">Rekapitulasi Metrik Evaluasi (500 Ulasan)</div>', unsafe_allow_html=True)
    tab = rekap.drop(columns=["CM [[TN,FP],[FN,TP]]"]).set_index("Model & Skenario")
    st.dataframe(
        tab.style.format({
            "Accuracy": "{:.2f}",
            "Precision (macro)": "{:.2f}",
            "Recall (macro)": "{:.2f}",
            "F1 (macro)": "{:.2f}",
            "AUC": "{:.4f}",
        }).highlight_max(subset=["Accuracy", "F1 (macro)", "AUC"], color=C["GREEN_SOFT"]),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    metrik = st.radio(
        "Pilih Metrik Grafik Bootstrap CI 95%",
        ["Accuracy", "MacroF1"],
        horizontal=True,
        format_func=lambda k: {"Accuracy": "Accuracy", "MacroF1": "Macro-F1"}[k],
    )
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(SCEN_NAMES))
    w = 0.25
    for i, ml in enumerate(MODEL_NAMES.values()):
        sub = viz[viz["Model"] == ml].set_index("Skenario").loc[list(SCEN_NAMES.values())]
        val, lo, hi = sub[metrik].values, sub[metrik + "_lo"].values, sub[metrik + "_hi"].values
        pos = x + (i - 1) * w
        ax.bar(pos, val, w, label=ml, color=PLOT_COLORS[i], yerr=[val - lo, hi - val], capsize=3,
               error_kw={"elinewidth": 1, "ecolor": C["MUTED"]})
        for px, v, h in zip(pos, val, hi):
            ax.text(px, h + 0.015, f"{v:.3f}".replace(".", ","), ha="center", fontsize=8, color=C["INK"])
    ax.set_xticks(x)
    ax.set_xticklabels(list(SCEN_NAMES.values()))
    ax.set_ylim(0, 1.14)
    ax.set_ylabel(f"{'Accuracy' if metrik == 'Accuracy' else 'Macro-F1'} (CI 95% bootstrap)")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("##### Confusion Matrix")
        pilih = st.selectbox("Model & skenario", exp_names, index=2)
        m, s = exp_key[pilih]
        cm = confusion_matrix(y_true, df[f"{m}_Pred_{s}"], labels=LABELS)
        fig, ax = plt.subplots(figsize=(4.4, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(C["GREEN"], as_cmap=True), cbar=False, ax=ax,
                    xticklabels=LABELS, yticklabels=LABELS, linewidths=2, linecolor=C["SURFACE"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("##### Kurva ROC")
        model_pilih = st.selectbox("Model", list(MODEL_NAMES.values()))
        mk = [k for k, v in MODEL_NAMES.items() if v == model_pilih][0]
        fig, ax = plt.subplots(figsize=(4.4, 3.5))
        for (sk, sl), col in zip(SCEN_NAMES.items(), PLOT_COLORS):
            prob = df[f"{mk}_Prob_{sk}"].values
            fpr, tpr, _ = roc_curve(y_bin, prob)
            ax.plot(fpr, tpr, color=col, lw=2, label=f"{sl} (AUC = {roc_auc_score(y_bin, prob):.3f})")
        ax.plot([0, 1], [0, 1], "--", color=C["LINE"], lw=1.2)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ===========================================================================
# HALAMAN 6: UJI STATISTIK
# ===========================================================================
elif page == "Uji Statistik":
    st.markdown("""
    <div class="saas-card" style="margin-bottom:16px;">
      <div class="card-title">Uji McNemar Exact + Koreksi Bonferroni</div>
      <p style="color:#475467;font-size:0.88rem;margin:6px 0 0;">
        Membandingkan dua konfigurasi pada ulasan yang sama. Dengan 18 perbandingan berpasangan,
        ambang signifikansi dikoreksi Bonferroni menjadi <b>α = 0,05 / 18 ≈ 0,0028</b>.
      </p>
    </div>
    """, unsafe_allow_html=True)

    sig_col = [c for c in mc.columns if c.startswith("Signifikan")][0]
    hanya = st.checkbox("Tampilkan hanya perbandingan yang signifikan")
    shown = mc[mc[sig_col] == "Ya"] if hanya else mc
    st.dataframe(
        shown.set_index("Perbandingan").style.format({"p-value": "{:.3g}", "p Bonferroni": "{:.3g}"}),
        use_container_width=True,
    )

    st.markdown("##### Interval Kepercayaan 95% Wilson untuk Accuracy")
    st.dataframe(ci.set_index("Model & Skenario"), use_container_width=True)


# ===========================================================================
# HALAMAN 7: CONTOH PENGGUNAAN
# ===========================================================================
elif page == "Contoh Penggunaan":
    st.markdown('<div class="code-title"><span>1</span>Cari ulasan di dashboard</div>', unsafe_allow_html=True)
    st.markdown("Buka menu **Cari Ulasan** di sidebar, ketik kata kunci (atau klik chip contoh), lalu atur filter label atau kategori.")

    st.markdown('<div class="code-title"><span>2</span>Reproduksi hasil di Code Ocean (CPU)</div>', unsafe_allow_html=True)
    st.code("bash code/run        # evaluasi dari prediksi tersimpan, hasil di /results", language="bash")

    st.markdown('<div class="code-title"><span>3</span>Jalankan ulang inferensi model (butuh GPU)</div>', unsafe_allow_html=True)
    st.code(
        "export HF_TOKEN=hf_xxx\n"
        "python code/main.py --mode inference --models Gemma --limit 20\n"
        "python code/main.py --mode all        # 3 model x 3 skenario x 500 ulasan",
        language="bash",
    )

    st.markdown('<div class="code-title"><span>4</span>Baca prediksi dengan Python</div>', unsafe_allow_html=True)
    st.code(
        '''import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("data/hasil_prediksi_eksperimen_prdect_3model.csv")
print(df[df.Cleaned_Review.str.contains("kecewa")][["Sentiment", "Qwen_Pred_FewShot_5"]].head())

for m in ["Qwen", "DeepSeek", "Gemma"]:
    for s in ["ZeroShot", "FewShot_3", "FewShot_5"]:
        pred = df[f"{m}_Pred_{s}"]
        acc = accuracy_score(df.Sentiment, pred) * 100
        f1 = f1_score(df.Sentiment, pred, labels=["Negative", "Positive"], average="macro") * 100
        print(f"{m:9s} {s:10s} acc={acc:.1f}  macroF1={f1:.2f}")''',
        language="python",
    )

st.markdown(
    f'<div class="foot"><span>Fatimatus Zahroh · Intan Dwi Safrida · Agus Eko Minarno — Universitas Muhammadiyah Malang</span>'
    f'<a href="{CAPSULE_URL}" target="_blank" style="color:{C["PRIMARY"]};text-decoration:none;font-weight:500;">Capsule Code Ocean ↗</a></div>',
    unsafe_allow_html=True,
)
