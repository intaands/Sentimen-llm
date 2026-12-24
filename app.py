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
    "Qwen": ("QW", "linear-gradient(135deg,#6366F1,#4F46E5)", "#EEF2FF", "#4338CA"),
    "DeepSeek": ("DS", "linear-gradient(135deg,#10B981,#059669)", "#ECFDF5", "#047857"),
    "Gemma": ("GM", "linear-gradient(135deg,#F59E0B,#D97706)", "#FFFBEB", "#B45309"),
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

C = dict(
    BG="#F4F7FB",
    SURFACE="#FFFFFF",
    INK="#0F172A",
    MUTED="#64748B",
    LINE="#E2E8F0",
    PRIMARY="#4F46E5",
    GREEN="#059669",
    GREEN_SOFT="#ECFDF5",
    GREEN_BORDER="#6EE7B7",
    AMBER="#D97706",
    AMBER_SOFT="#FEF3C7",
    NEG="#E11D48",
    NEG_SOFT="#FFE4E6",
    CODE="#0F172A",
    CODEFG="#E2E8F0",
)
PLOT_COLORS = ["#4F46E5", "#10B981", "#F59E0B"]  # Qwen, DeepSeek, Gemma


def render_html(raw: str):
    """Render HTML tanpa indentasi agar Markdown tidak mengubahnya jadi blok kode."""
    clean = "\n".join(line.lstrip() for line in raw.strip().splitlines())
    st.markdown(clean, unsafe_allow_html=True)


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
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(14px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes growBar {
  from { width: 0%; }
}

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif;
  color: @INK@;
}
.stApp {
  background:
    radial-gradient(circle at 12% 8%, rgba(99, 102, 241, 0.08) 0%, transparent 34%),
    radial-gradient(circle at 88% 12%, rgba(16, 185, 129, 0.08) 0%, transparent 32%),
    radial-gradient(circle at 75% 85%, rgba(245, 158, 11, 0.06) 0%, transparent 35%),
    @BG@;
}

#MainMenu, footer { visibility: hidden; height: 0; }
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.5rem;
}

.block-container {
  max-width: 1320px;
  padding-top: 1rem !important;
  padding-bottom: 3rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
}

/* ---------------- Sidebar Modern Berwarna ---------------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%) !important;
  border-right: 1px solid @LINE@ !important;
  width: 265px !important;
}
section[data-testid="stSidebar"] > div { padding-top: 1rem !important; }

.sb-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 6px 6px 14px;
  border-bottom: 1px solid @LINE@;
  margin-bottom: 12px;
}
.sb-logo {
  width: 36px;
  height: 36px;
  border-radius: 11px;
  background: linear-gradient(135deg, #4F46E5 0%, #059669 100%);
  color: #FFFFFF;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 0.95rem;
  box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28);
}
.sb-title { font-weight: 700; font-size: 0.98rem; line-height: 1.2; color: @INK@; }
.sb-sub { font-size: 0.74rem; color: @MUTED@; font-weight: 500; }
.sb-group {
  font-size: 0.67rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #94A3B8;
  text-transform: uppercase;
  margin: 14px 6px 6px;
}

section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: flex-start !important;
  text-align: left !important;
  border-radius: 11px !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  color: #475569 !important;
  font-weight: 500 !important;
  font-size: 0.86rem !important;
  padding: 0.52rem 0.8rem !important;
  transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
  margin-bottom: 3px !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: #EEF2FF !important;
  color: #4338CA !important;
  transform: translateX(3px);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, #FEF3C7 0%, #FFFBEB 100%) !important;
  color: #B45309 !important;
  font-weight: 700 !important;
  border: 1px solid #FDE68A !important;
  box-shadow: 0 2px 8px rgba(245, 158, 11, 0.14) !important;
}

.sb-footer {
  margin-top: 18px;
  padding: 12px;
  background: linear-gradient(135deg, #EEF2FF 0%, #ECFDF5 100%);
  border: 1px solid #C7D2FE;
  border-radius: 13px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.sb-avatar {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: linear-gradient(135deg, #059669, #10B981);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 0.8rem;
  flex-shrink: 0;
  box-shadow: 0 2px 6px rgba(5, 150, 105, 0.25);
}

/* ---------------- Top Header & Banner ---------------- */
.topbar {
  margin-bottom: 8px;
  animation: fadeInUp 0.35s ease both;
}
.topbar h1 {
  font-size: 1.65rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  margin: 0;
  background: linear-gradient(90deg, #0F172A 0%, #4F46E5 65%, #059669 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.topbar p {
  font-size: 0.875rem;
  color: @MUTED@;
  margin: 4px 0 0;
}
.insight-banner {
  background: linear-gradient(90deg, #ECFDF5 0%, #F0FDF4 60%, #EEF2FF 100%);
  border: 1px solid #6EE7B7;
  border-radius: 14px;
  padding: 13px 16px;
  display: flex;
  align-items: center;
  gap: 12px;
  box-shadow: 0 4px 14px rgba(16, 185, 129, 0.08);
  animation: fadeInUp 0.4s ease both;
}
.insight-icon {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: linear-gradient(135deg, #10B981, #059669);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.05rem;
  flex-shrink: 0;
  box-shadow: 0 3px 8px rgba(5, 150, 105, 0.28);
}
.insight-title { font-size: 0.88rem; font-weight: 700; color: #064E3B; }
.insight-sub { font-size: 0.79rem; color: #047857; margin-top: 2px; }

/* ---------------- KPI Cards Berwarna ---------------- */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
  margin-bottom: 18px;
}
.kpi-card {
  position: relative;
  overflow: hidden;
  background: @SURFACE@;
  border: 1px solid @LINE@;
  border-radius: 16px;
  padding: 16px 18px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
  animation: fadeInUp 0.45s ease both;
}
.kpi-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 4px;
}
.kpi-c1::before { background: linear-gradient(90deg, #6366F1, #818CF8); }
.kpi-c2::before { background: linear-gradient(90deg, #0EA5E9, #38BDF8); }
.kpi-c3::before { background: linear-gradient(90deg, #F59E0B, #FBBF24); }
.kpi-c4::before { background: linear-gradient(90deg, #10B981, #34D399); }
.kpi-card:nth-child(2) { animation-delay: 0.06s; }
.kpi-card:nth-child(3) { animation-delay: 0.12s; }
.kpi-card:nth-child(4) { animation-delay: 0.18s; }
.kpi-card:hover {
  transform: translateY(-4px);
  box-shadow: 0 14px 28px rgba(15, 23, 42, 0.08);
  border-color: #CBD5E1;
}
.kpi-top { display: flex; justify-content: space-between; align-items: center; }
.kpi-label { font-size: 0.78rem; font-weight: 600; color: @MUTED@; }
.kpi-badge {
  width: 28px; height: 28px; border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.85rem; font-weight: 700;
}
.kpi-val {
  font-size: 1.72rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: @INK@;
  margin: 6px 0 3px;
}
.kpi-sub { font-size: 0.76rem; font-weight: 600; }

/* ---------------- Container Card Streamlit ---------------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: @SURFACE@ !important;
  border: 1px solid @LINE@ !important;
  border-radius: 16px !important;
  padding: 18px 20px !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease !important;
  animation: fadeInUp 0.5s ease both;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: 0 12px 28px rgba(15, 23, 42, 0.07) !important;
  border-color: #CBD5E1 !important;
}

.saas-card {
  background: @SURFACE@;
  border: 1px solid @LINE@;
  border-radius: 16px;
  padding: 18px 20px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
  animation: fadeInUp 0.5s ease both;
}
.saas-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 28px rgba(15, 23, 42, 0.07);
  border-color: #CBD5E1;
}

.card-title { font-size: 1rem; font-weight: 700; color: @INK@; margin: 0; }
.card-sub { font-size: 0.78rem; color: @MUTED@; margin: 2px 0 10px; }

/* Segmented Pill Toggle untuk Radio Horizontal */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  background: #F1F5F9;
  padding: 3px;
  border-radius: 10px;
  display: inline-flex;
  gap: 2px;
}
div[data-testid="stRadio"] label {
  background: transparent;
  border-radius: 8px;
  padding: 4px 10px !important;
  margin: 0 !important;
  font-size: 0.76rem !important;
  font-weight: 600 !important;
  color: #475569 !important;
  transition: all 0.15s ease;
}
div[data-testid="stRadio"] label:has(input:checked) {
  background: #FFFFFF !important;
  color: #4F46E5 !important;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.1);
}
div[data-testid="stRadio"] label > div:first-child { display: none !important; }

/* Tabel Leaderboard & Kategori */
.saas-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
}
.saas-table th {
  text-align: left;
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: @MUTED@;
  padding: 8px 6px;
  border-bottom: 1px solid @LINE@;
}
.saas-table td {
  padding: 9px 6px;
  border-bottom: 1px solid #F1F5F9;
  color: @INK@;
  vertical-align: middle;
  transition: background 0.15s ease;
}
.saas-table tr:last-child td { border-bottom: none; }
.saas-table tbody tr:hover td { background: #F8FAFC; }

.model-pill { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; }
.model-ico {
  width: 25px;
  height: 25px;
  border-radius: 8px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.68rem;
  font-weight: 700;
  color: #fff;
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
  grid-template-columns: 170px 1fr 48px;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  font-size: 0.81rem;
}
.comp-label { display: flex; align-items: center; gap: 7px; color: #334155; font-weight: 600; }
.comp-track {
  height: 10px;
  background: #F1F5F9;
  border-radius: 999px;
  overflow: hidden;
}
.comp-fill {
  height: 100%;
  border-radius: 999px;
  animation: growBar 0.9s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.comp-pct { text-align: right; font-weight: 700; color: @INK@; }

.mention-box {
  margin-top: 14px;
  padding: 12px 14px;
  background: linear-gradient(90deg, #FFF1F2 0%, #FFFBEB 100%);
  border: 1px solid #FECDD3;
  border-radius: 12px;
  display: flex;
  align-items: flex-start;
  gap: 10px;
}

/* Review Explorer Cards */
.rv-card {
  background: @SURFACE@;
  border: 1px solid @LINE@;
  border-radius: 15px;
  padding: 16px 18px;
  margin: 10px 0;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
  animation: fadeInUp 0.35s ease both;
}
.rv-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
  border-color: #CBD5E1;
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
.rv-card mark { background: #FEF08A; color: @INK@; padding: 1px 4px; border-radius: 4px; font-weight: 600; }
.tag { padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.74rem; }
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
.preds .h { color: @MUTED@; font-weight: 700; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.04em; }
.chip {
  padding: 4px 8px;
  border-radius: 8px;
  text-align: center;
  font-weight: 600;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
}
.chip.ok { background: @GREEN_SOFT@; color: @GREEN@; }
.chip.bad { background: @NEG_SOFT@; color: @NEG@; }

/* Global Interactive Buttons (non-sidebar) */
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  border-radius: 10px !important;
  border: 1px solid #CBD5E1 !important;
  background: #FFFFFF !important;
  color: #1E293B !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important;
  transition: all 0.18s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
  border-color: #4F46E5 !important;
  background: #EEF2FF !important;
  color: #4338CA !important;
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(79, 70, 229, 0.14) !important;
}

div[data-testid="stCodeBlock"] pre { background: @CODE@ !important; border-radius: 12px; }
div[data-testid="stCodeBlock"] code { color: @CODEFG@ !important; font-family: 'JetBrains Mono', monospace !important; }
.code-title { font-weight: 700; margin: 18px 0 6px; font-size: 0.95rem; }
.code-title span {
  display: inline-block; width: 23px; height: 23px; line-height: 23px;
  text-align: center; border-radius: 50%;
  background: linear-gradient(135deg, #4F46E5, #059669);
  color: #fff; font-size: 0.75rem; margin-right: 8px;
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


def go(page_name: str):
    st.session_state["page"] = page_name


# ----------------------------- interactive SVG chart -----------------------
def render_interactive_line_chart(metric_mode: str):
    x_labels = list(SCEN_NAMES.values())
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

    payload = json.dumps({"labels": x_labels, "series": series, "yMin": y_min, "yMax": y_max})

    chart_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; }}
      body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
      .wrap {{ position: relative; width: 100%; }}
      svg {{ width: 100%; height: 235px; overflow: visible; }}
      .grid-line {{ stroke: #F1F5F9; stroke-width: 1.2; }}
      .axis-txt {{ fill: #64748B; font-size: 11px; font-weight: 500; }}
      .line-path {{
        fill: none;
        stroke-width: 2.8;
        stroke-linecap: round;
        stroke-linejoin: round;
        stroke-dasharray: 900;
        stroke-dashoffset: 900;
        animation: draw 1.05s cubic-bezier(0.22, 1, 0.36, 1) forwards;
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
        color: #334155;
      }}
      .leg-item {{ display: flex; align-items: center; gap: 6px; font-weight: 600; }}
      .leg-dot {{ width: 10px; height: 10px; border-radius: 3px; }}
      .tooltip {{
        position: absolute;
        pointer-events: none;
        background: #0F172A;
        color: #fff;
        padding: 8px 12px;
        border-radius: 10px;
        font-size: 12px;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.25);
        opacity: 0;
        transform: translate(-50%, -115%);
        transition: opacity 0.15s ease;
        white-space: nowrap;
        z-index: 10;
      }}
    </style>
    </head>
    <body>
      <div class="wrap">
        <div id="tip" class="tooltip"></div>
        <svg id="chart" viewBox="0 0 520 225"></svg>
        <div id="legend" class="legend"></div>
      </div>
      <script>
        const data = {payload};
        const svg = document.getElementById('chart');
        const tip = document.getElementById('tip');
        const leg = document.getElementById('legend');
        const W = 520, H = 225, padL = 42, padR = 26, padT = 16, padB = 28;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const ns = "http://www.w3.org/2000/svg";

        function el(tag, attrs) {{
          const node = document.createElementNS(ns, tag);
          for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
          return node;
        }}

        const steps = 4;
        for (let i = 0; i <= steps; i++) {{
          const val = data.yMin + (data.yMax - data.yMin) * (i / steps);
          const y = padT + plotH - (i / steps) * plotH;
          svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, class: 'grid-line' }}));
          const txt = el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', class: 'axis-txt' }});
          txt.textContent = val.toFixed(0) + '%';
          svg.appendChild(txt);
        }}

        const xs = data.labels.map((_, i) => padL + (i / (data.labels.length - 1)) * plotW);
        data.labels.forEach((lbl, i) => {{
          const txt = el('text', {{ x: xs[i], y: H - 6, 'text-anchor': 'middle', class: 'axis-txt' }});
          txt.textContent = lbl;
          svg.appendChild(txt);
        }});

        data.series.forEach((s) => {{
          const pts = s.values.map((v, i) => {{
            const y = padT + plotH - ((v - data.yMin) / (data.yMax - data.yMin)) * plotH;
            return [xs[i], y, v];
          }});
          const d = pts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
          svg.appendChild(el('path', {{ d, stroke: s.color, class: 'line-path' }}));

          pts.forEach((p, idx) => {{
            const c = el('circle', {{
              cx: p[0], cy: p[1], r: 4.8,
              fill: '#fff', stroke: s.color, 'stroke-width': 2.6, class: 'pt'
            }});
            c.addEventListener('mouseenter', () => {{
              tip.innerHTML = `<span style="color:${{s.color}};font-weight:700;">●</span> <strong>${{s.name}}</strong><br>${{data.labels[idx]}}: <b>${{p[2].toFixed(2)}}%</b>`;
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
    components.html(chart_html, height=270)


# ----------------------------- Sidebar -------------------------------------
with st.sidebar:
    render_html("""
    <div class="sb-brand">
      <div class="sb-logo">SL</div>
      <div>
        <div class="sb-title">SentimenLLM</div>
        <div class="sb-sub">PRDECT-ID Intelligence</div>
      </div>
    </div>
    """)

    quick_q = st.text_input("Cari ulasan cepat", placeholder="🔍 Cari ulasan cepat...", label_visibility="collapsed")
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
        render_html(f'<div class="sb-group">{grp}</div>')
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

    render_html(f"""
    <div class="sb-footer">
      <div class="sb-avatar">ID</div>
      <div>
        <div style="font-size:0.82rem;font-weight:700;color:#0F172A;">UMM · PRDECT-ID</div>
        <div style="font-size:0.72rem;color:#475569;">{len(df)} ulasan · 3 LLM terbuka</div>
      </div>
    </div>
    """)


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

h_left, h_right = st.columns([3, 1.8], vertical_alignment="center")
with h_left:
    render_html(f"""
    <div class="topbar">
      <h1>{html.escape(st.session_state['page'])}</h1>
      <p>{PAGE_SUB[st.session_state['page']]}</p>
    </div>
    """)

with h_right:
    c_dl, c_cap = st.columns([1, 1])
    with c_dl:
        st.download_button(
            "⬇ Ekspor CSV",
            data=rekap.drop(columns=["CM [[TN,FP],[FN,TP]]"]).to_csv(index=False).encode("utf-8"),
            file_name="rekap_metrik_sentimen_llm.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c_cap:
        st.link_button("↗ Code Ocean", CAPSULE_URL, use_container_width=True)

if st.session_state["show_banner"]:
    b1, b2, b3 = st.columns([7, 1.5, 0.55], vertical_alignment="center")
    with b1:
        render_html(f"""
        <div class="insight-banner">
          <div class="insight-icon">✦</div>
          <div>
            <div class="insight-title">Insight Utama: {html.escape(best['Model & Skenario'])} mencapai akurasi tertinggi {idn(best['Accuracy'])}%</div>
            <div class="insight-sub">Gemma-2-2B (2B) tidak berbeda signifikan dari Qwen2.5-7B (7B), sedangkan DeepSeek turun signifikan pada 5-shot.</div>
          </div>
        </div>
        """)
    with b2:
        st.button("Lihat Detail ↗", key="banner_detail", on_click=go, args=("Performa Model",), use_container_width=True)
    with b3:
        if st.button("✕", key="banner_close", use_container_width=True):
            st.session_state["show_banner"] = False
            st.rerun()
    render_html("<div style='height:12px'></div>")


# ===========================================================================
# HALAMAN 1: DASHBOARD (2x2 Grid rapi & berwarna)
# ===========================================================================
page = st.session_state["page"]

if page == "Dashboard":
    pos_cnt = int((df["Sentiment"] == "Positive").sum())
    neg_cnt = int((df["Sentiment"] == "Negative").sum())
    total_pred = f"{len(df) * 9:,}".replace(",", ".")

    render_html(f"""
    <div class="kpi-grid">
      <div class="kpi-card kpi-c1">
        <div class="kpi-top">
          <span class="kpi-label">Total Ulasan Uji</span>
          <span class="kpi-badge" style="background:#EEF2FF;color:#4F46E5;">▤</span>
        </div>
        <div class="kpi-val">{len(df)}</div>
        <div class="kpi-sub" style="color:#4F46E5;">{pos_cnt} Positif · {neg_cnt} Negatif</div>
      </div>
      <div class="kpi-card kpi-c2">
        <div class="kpi-top">
          <span class="kpi-label">Konfigurasi Dievaluasi</span>
          <span class="kpi-badge" style="background:#E0F2FE;color:#0284C7;">◈</span>
        </div>
        <div class="kpi-val">9</div>
        <div class="kpi-sub" style="color:#0284C7;">3 LLM × 3 Skenario Prompt</div>
      </div>
      <div class="kpi-card kpi-c3">
        <div class="kpi-top">
          <span class="kpi-label">Total Prediksi</span>
          <span class="kpi-badge" style="background:#FEF3C7;color:#D97706;">⚡</span>
        </div>
        <div class="kpi-val">{total_pred}</div>
        <div class="kpi-sub" style="color:#D97706;">Tervalidasi pada PRDECT-ID</div>
      </div>
      <div class="kpi-card kpi-c4">
        <div class="kpi-top">
          <span class="kpi-label">Akurasi Tertinggi</span>
          <span class="kpi-badge" style="background:#ECFDF5;color:#059669;">★</span>
        </div>
        <div class="kpi-val">{idn(best['Accuracy'])}%</div>
        <div class="kpi-sub" style="color:#059669;">{html.escape(best['Model & Skenario'])}</div>
      </div>
    </div>
    """)

    # Baris 1 Grid
    row1_l, row1_r = st.columns([1.05, 1], gap="medium")

    with row1_l:
        with st.container(border=True):
            ch_l, ch_r = st.columns([1.3, 1.2], vertical_alignment="center")
            with ch_l:
                render_html("""
                <div class="card-title">Performa Model per Skenario</div>
                <div class="card-sub">Perbandingan Zero-Shot, 3-Shot, dan 5-Shot</div>
                """)
            with ch_r:
                m_choice = st.radio(
                    "Metrik",
                    ["Accuracy", "Macro-F1", "AUC"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="dash_metric_radio",
                )
            render_interactive_line_chart(m_choice)

    with row1_r:
        with st.container(border=True):
            lb_h, lb_b = st.columns([2, 1], vertical_alignment="center")
            with lb_h:
                render_html("""
                <div class="card-title">Leaderboard Performa Model</div>
                <div class="card-sub">Peringkat teratas berdasarkan akurasi klasifikasi</div>
                """)
            with lb_b:
                st.button("Semua ›", key="dash_to_perf", on_click=go, args=("Performa Model",), use_container_width=True)

            top6 = rekap.sort_values("Accuracy", ascending=False).head(6).reset_index(drop=True)
            rows_html = ""
            for idx, r in top6.iterrows():
                exp = r["Model & Skenario"]
                mkey = next((k for k, v in MODEL_NAMES.items() if exp.startswith(v)), "Qwen")
                code, grad, _, _ = MODEL_BADGE[mkey]
                f1_val = float(r["F1 (macro)"])
                dot_col = "#10B981" if f1_val >= 85 else ("#F59E0B" if f1_val >= 75 else "#EF4444")
                rows_html += f"""
                <tr>
                  <td style="color:#64748B;font-weight:700;">{idx + 1}</td>
                  <td>
                    <div class="model-pill">
                      <span class="model-ico" style="background:{grad};">{code}</span>
                      <span>{html.escape(exp)}</span>
                    </div>
                  </td>
                  <td style="font-weight:700;color:#0F172A;">{idn(r['Accuracy'])}%</td>
                  <td><span class="dot-live" style="background:{dot_col};"></span>{idn(f1_val, 1)}%</td>
                  <td style="font-weight:600;color:#475569;">{idn(r['AUC'], 3)}</td>
                </tr>
                """
            render_html(f"""
            <table class="saas-table">
              <thead>
                <tr><th>#</th><th>Model & Skenario</th><th>Accuracy</th><th>Macro-F1</th><th>AUC</th></tr>
              </thead>
              <tbody>{rows_html}</tbody>
            </table>
            """)

    render_html("<div style='height:14px'></div>")

    # Baris 2 Grid
    row2_l, row2_r = st.columns([1.05, 1], gap="medium")

    with row2_l:
        with st.container(border=True):
            render_html(f"""
            <div class="card-title">Performa per Kategori Produk</div>
            <div class="card-sub">Akurasi {html.escape(best['Model & Skenario'])} pada 6 kategori terbanyak</div>
            """)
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
                    cls_lbl, cls_bg, cls_fg = "Negatif Dominan", "#FFE4E6", "#E11D48"
                else:
                    cls_lbl, cls_bg, cls_fg = "Seimbang", "#EEF2FF", "#4F46E5"
                cat_rows += f"""
                <tr>
                  <td style="font-weight:600;">{html.escape(str(cat))}</td>
                  <td style="color:#64748B;">{len(sub)} ulasan</td>
                  <td style="font-weight:700;">{idn(acc_cat, 1)}%</td>
                  <td><span class="cls-pill" style="background:{cls_bg};color:{cls_fg};">{cls_lbl}</span></td>
                </tr>
                """
            render_html(f"""
            <table class="saas-table">
              <thead>
                <tr><th>Kategori</th><th>Jumlah</th><th>Akurasi</th><th>Distribusi</th></tr>
              </thead>
              <tbody>{cat_rows}</tbody>
            </table>
            """)

    with row2_r:
        with st.container(border=True):
            kh, kb = st.columns([2, 1], vertical_alignment="center")
            with kh:
                render_html("""
                <div class="card-title">Komposisi Konsistensi Prediksi</div>
                <div class="card-sub">Tingkat kesepakatan benar dari 9 konfigurasi</div>
                """)
            with kb:
                st.button("Telusuri ›", key="dash_to_search", on_click=go, args=("Cari Ulasan",), use_container_width=True)

            cols_pred = [f"{m}_Pred_{s}" for m in MODEL_NAMES for s in SCEN_NAMES]
            correct_counts = df.apply(lambda r: sum(r[c] == r["Sentiment"] for c in cols_pred), axis=1)
            buckets = [
                ("Sepakat Benar (9/9)", int((correct_counts == 9).sum()), "linear-gradient(90deg,#6366F1,#4F46E5)", "#4F46E5"),
                ("Mayoritas Benar (6–8/9)", int(((correct_counts >= 6) & (correct_counts <= 8)).sum()), "linear-gradient(90deg,#34D399,#059669)", "#059669"),
                ("Terbelah (4–5/9)", int(((correct_counts >= 4) & (correct_counts <= 5)).sum()), "linear-gradient(90deg,#FBBF24,#D97706)", "#D97706"),
                ("Mayoritas Salah (1–3/9)", int(((correct_counts >= 1) & (correct_counts <= 3)).sum()), "linear-gradient(90deg,#F472B6,#E11D48)", "#E11D48"),
                ("Semua Salah (0/9)", int((correct_counts == 0).sum()), "#94A3B8", "#64748B"),
            ]
            bars_html = ""
            for lbl, cnt, grad, dot_c in buckets:
                pct = cnt / len(df) * 100
                bars_html += f"""
                <div class="comp-row">
                  <div class="comp-label"><span class="dot-live" style="background:{dot_c};margin-right:2px;"></span>{lbl}</div>
                  <div class="comp-track"><div class="comp-fill" style="width:{pct:.1f}%;background:{grad};"></div></div>
                  <div class="comp-pct">{idn(pct, 0)}%</div>
                </div>
                """

            hard_row = df[correct_counts <= 3].iloc[0] if (correct_counts <= 3).any() else df.iloc[0]
            snippet = html.escape(str(hard_row["Customer Review"])[:100]) + "..."
            render_html(f"""
            {bars_html}
            <div class="mention-box">
              <span class="model-ico" style="background:linear-gradient(135deg,#F43F5E,#E11D48);">!</span>
              <div>
                <div style="font-size:0.78rem;font-weight:700;color:#9F1239;">Contoh Kasus Sulit ({html.escape(str(hard_row['Category']))} · {hard_row['Sentiment']})</div>
                <div style="font-size:0.77rem;color:#475569;margin-top:2px;">“{snippet}”</div>
              </div>
            </div>
            """)


# ===========================================================================
# HALAMAN 2: RINGKASAN EKSEKUTIF
# ===========================================================================
elif page == "Ringkasan Eksekutif":
    render_html("""
    <div class="saas-card" style="margin-bottom:16px;">
      <div class="card-title" style="font-size:1.05rem;">Ringkasan Eksperimen SentimenLLM · PRDECT-ID</div>
      <p style="color:#475569;font-size:0.9rem;line-height:1.65;margin-top:8px;">
        Penelitian ini mengevaluasi tiga Large Language Model (LLM) terbuka — <b>Qwen2.5-7B</b>,
        <b>DeepSeek-R1-Distill-7B</b>, dan <b>Gemma-2-2B</b> — tanpa proses fine-tuning pada <b>500 ulasan uji</b>
        e-commerce Indonesia (dataset PRDECT-ID). Setiap model diuji dengan tiga skenario prompt:
        <i>Zero-Shot</i>, <i>3-Shot</i>, dan <i>5-Shot</i>, menghasilkan total <b>4.500 prediksi</b>.
      </p>
    </div>
    """)

    c1, c2, c3 = st.columns(3, gap="medium")
    for col, (mkey, ml) in zip([c1, c2, c3], MODEL_NAMES.items()):
        sub = rekap[rekap["Model & Skenario"].str.startswith(ml)]
        top_m = sub.sort_values("Accuracy", ascending=False).iloc[0]
        code, grad, _, fg = MODEL_BADGE[mkey]
        with col:
            render_html(f"""
            <div class="saas-card">
              <div class="model-pill" style="margin-bottom:10px;">
                <span class="model-ico" style="background:{grad};">{code}</span>
                <span style="font-weight:700;font-size:0.95rem;">{ml}</span>
              </div>
              <div style="font-size:1.7rem;font-weight:800;color:#0F172A;">{idn(top_m['Accuracy'])}%</div>
              <div style="font-size:0.8rem;color:{fg};font-weight:600;margin-bottom:10px;">Terbaik pada {top_m['Model & Skenario'].split(' - ')[1]}</div>
              <div style="font-size:0.8rem;color:#334155;border-top:1px solid #F1F5F9;padding-top:8px;">
                Macro-F1: <b>{idn(top_m['F1 (macro)'], 2)}%</b> · AUC: <b>{idn(top_m['AUC'], 4)}</b>
              </div>
            </div>
            """)

    render_html("<div style='height:14px'></div>")
    render_html("""
    <div class="saas-card">
      <div class="card-title">Poin Temuan Statistik</div>
      <ul style="color:#475569;font-size:0.88rem;line-height:1.75;margin:10px 0 0;padding-left:18px;">
        <li><b>Qwen2.5-7B</b> mencatat akurasi tertinggi secara numerik, namun selisihnya dengan <b>Gemma-2-2B</b> (yang berukuran 3,5× lebih kecil) tidak signifikan secara statistik pada uji McNemar.</li>
        <li><b>Few-shot tidak selalu unggul:</b> penambahan contoh hingga 5-shot justru menurunkan performa <b>DeepSeek-R1-Distill-7B</b> secara signifikan (p Bonferroni &lt; 0,0028).</li>
        <li>Output <code>Unknown</code> (format jawaban di luar "Positive"/"Negative") dihitung sebagai prediksi salah dalam perhitungan akurasi dan Macro-F1.</li>
      </ul>
    </div>
    """)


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
        render_html(f"""
        <div class="saas-card" style="margin:12px 0 8px;">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
            <span class="tag pos">{sl}</span>
            <span style="font-size:0.8rem;color:#64748B;font-weight:600;">{jml}</span>
          </div>
          <div style="font-size:0.9rem;color:#334155;">{ket_}</div>
        </div>
        """)
        cm_ = st.columns(3, gap="medium")
        for col, (mkey, ml) in zip(cm_, MODEL_NAMES.items()):
            r = rekap[rekap["Model & Skenario"] == f"{ml} - {sl}"].iloc[0]
            code, grad, _, _ = MODEL_BADGE[mkey]
            with col:
                render_html(f"""
                <div class="kpi-card" style="padding:14px 16px;">
                  <div class="model-pill" style="margin-bottom:6px;">
                    <span class="model-ico" style="background:{grad};">{code}</span>
                    <span style="font-size:0.82rem;">{ml}</span>
                  </div>
                  <div class="kpi-val" style="font-size:1.45rem;">{idn(r['Accuracy'])}%</div>
                  <div class="kpi-sub" style="color:#64748B;">Macro-F1 {idn(r['F1 (macro)'], 2)}%</div>
                </div>
                """)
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
    st.markdown(f"**{len(hasil)} ulasan ditemukan** {ket}")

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
            grid += f"<div style='font-weight:600'>{ml}</div>"
            for s in SCEN_NAMES:
                pred, prob = row[f"{m}_Pred_{s}"], row[f"{m}_Prob_{s}"]
                ok = pred == row["Sentiment"]
                if pred == "Unknown":
                    isi = "?"
                else:
                    conf = prob if pred == "Positive" else 1 - prob
                    isi = f"{pred[:3]} {idn(conf, 2)}"
                grid += f'<div class="chip {"ok" if ok else "bad"}">{"✓" if ok else "✗"} {isi}</div>'
        render_html(f"""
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
        """)
    if len(hasil) > batas:
        st.caption(f"Menampilkan {batas} dari {len(hasil)} hasil.")


# ===========================================================================
# HALAMAN 5: PERFORMA MODEL
# ===========================================================================
elif page == "Performa Model":
    with st.container(border=True):
        render_html('<div class="card-title" style="margin-bottom:8px;">Rekapitulasi Metrik Evaluasi (500 Ulasan)</div>')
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

    render_html("<div style='height:12px'></div>")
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
        sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(C["PRIMARY"], as_cmap=True), cbar=False, ax=ax,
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
    render_html("""
    <div class="saas-card" style="margin-bottom:16px;">
      <div class="card-title">Uji McNemar Exact + Koreksi Bonferroni</div>
      <p style="color:#475569;font-size:0.88rem;margin:6px 0 0;">
        Membandingkan dua konfigurasi pada ulasan yang sama. Dengan 18 perbandingan berpasangan,
        ambang signifikansi dikoreksi Bonferroni menjadi <b>α = 0,05 / 18 ≈ 0,0028</b>.
      </p>
    </div>
    """)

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
    render_html('<div class="code-title"><span>1</span>Cari ulasan di dashboard</div>')
    st.markdown("Buka menu **Cari Ulasan** di sidebar, ketik kata kunci (atau klik chip contoh), lalu atur filter label atau kategori.")

    render_html('<div class="code-title"><span>2</span>Reproduksi hasil di Code Ocean (CPU)</div>')
    st.code("bash code/run        # evaluasi dari prediksi tersimpan, hasil di /results", language="bash")

    render_html('<div class="code-title"><span>3</span>Jalankan ulang inferensi model (butuh GPU)</div>')
    st.code(
        "export HF_TOKEN=hf_xxx\n"
        "python code/main.py --mode inference --models Gemma --limit 20\n"
        "python code/main.py --mode all        # 3 model x 3 skenario x 500 ulasan",
        language="bash",
    )

    render_html('<div class="code-title"><span>4</span>Baca prediksi dengan Python</div>')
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

render_html(
    f'<div class="foot"><span>Fatimatus Zahroh · Intan Dwi Safrida · Agus Eko Minarno — Universitas Muhammadiyah Malang</span>'
    f'<a href="{CAPSULE_URL}" target="_blank" style="color:{C["PRIMARY"]};text-decoration:none;font-weight:600;">Capsule Code Ocean ↗</a></div>'
)
