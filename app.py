import html
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from statsmodels.stats.proportion import proportion_confint

# ----------------------------- konfigurasi ---------------------------------
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"          # prediksi tiap ulasan
RESULTS_DIR = BASE / "results"    # hasil evaluasi (keluaran capsule Code Ocean)
PREDICTIONS = DATA_DIR / "hasil_prediksi_eksperimen_prdect_3model.csv"
CAPSULE_URL = "https://codeocean.com/capsule/7921223/tree/v1"
LABELS = ["Negative", "Positive"]
MODEL_NAMES = {"Qwen": "Qwen2.5-7B", "DeepSeek": "DeepSeek-R1-Distill-7B", "Gemma": "Gemma-2-2B"}
SCEN_NAMES = {"ZeroShot": "Zero-Shot", "FewShot_3": "3-Shot", "FewShot_5": "5-Shot"}
SCENARIOS = {"ZeroShot": ("Zero-Shot", "zero_shot"), "FewShot_3": ("3-Shot", "few_shot_3"),
             "FewShot_5": ("5-Shot", "few_shot_5")}

# palet (hijau pertanian, krem, terakota untuk negatif)
C = dict(BG="#F7F8F3", SURFACE="#FFFFFF", INK="#17261E", MUTED="#5E6E64", LINE="#E2E8DD",
         GREEN="#1F6B45", SOFT="#E5F0E3", LEAF="#7DB35C", NEG="#B5503A", NEGSOFT="#F6E4DE",
         AMBER="#C98A1B", CODE="#13201A", CODEFG="#DCE8DF")
PLOT_COLORS = [C["GREEN"], C["AMBER"], C["LEAF"]]            # Qwen, DeepSeek, Gemma

# ----------------------------- prompt --------------------------------------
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
        return f"""Analisis sentimen dari ulasan produk berikut. {INSTRUKSI} Jangan berikan kalimat atau penjelasan lain.
Ulasan: "{review_text}"
Sentimen:"""
    contoh = FEW_SHOT_3 if scenario_type == "few_shot_3" else FEW_SHOT_5
    return f"""Berikut adalah beberapa contoh analisis sentimen:
{contoh}

Sekarang tentukan sentimen untuk ulasan baru di bawah ini. {INSTRUKSI}
Ulasan: "{review_text}"
Sentimen:"""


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
        rows.append({"Model & Skenario": exp, "Accuracy": f"{benar / len(y_true) * 100:.1f}%",
                     "CI 95%": f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"})
    return pd.DataFrame(rows)


def mcnemar_table(df, y_true):
    """McNemar exact (binomial dua sisi) untuk 18 perbandingan + koreksi Bonferroni."""
    y = pd.Series(y_true)
    correct = {f"{m}|{s}": (df[f"{m}_Pred_{s}"].values == y.values)
               for m in MODEL_NAMES for s in SCEN_NAMES}
    pairs = []
    for m in MODEL_NAMES:                                   # dalam model: antar skenario
        for a, b in [("ZeroShot", "FewShot_3"), ("ZeroShot", "FewShot_5"), ("FewShot_3", "FewShot_5")]:
            pairs.append((f"{m}|{a}", f"{m}|{b}", f"{MODEL_NAMES[m]}: {SCEN_NAMES[a]} vs {SCEN_NAMES[b]}"))
    for s in SCEN_NAMES:                                    # antar model: skenario sama
        for a, b in [("Qwen", "DeepSeek"), ("Qwen", "Gemma"), ("Gemma", "DeepSeek")]:
            pairs.append((f"{a}|{s}", f"{b}|{s}", f"{SCEN_NAMES[s]}: {MODEL_NAMES[a]} vs {MODEL_NAMES[b]}"))
    k = len(pairs)                                          # = 18
    alpha_adj = 0.05 / k
    rows = []
    for ka, kb, label in pairs:
        only_a = int((correct[ka] & ~correct[kb]).sum())    # A benar, B salah
        only_b = int((~correct[ka] & correct[kb]).sum())    # A salah, B benar
        n = only_a + only_b
        p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5).pvalue
        rows.append({"Perbandingan": label, "Hanya A benar": only_a, "Hanya B benar": only_b,
                     "p-value": p, "p Bonferroni": min(1.0, p * k),
                     f"Signifikan (p < {alpha_adj:.4f})": "Ya" if p < alpha_adj else "Tidak"})
    return pd.DataFrame(rows)




# ----------------------------- halaman -------------------------------------
st.set_page_config(page_title="SentimenLLM · PRDECT-ID", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: @BG@; color: @INK@; }
header[data-testid="stHeader"], #MainMenu, footer { visibility: hidden; height: 0; }
.block-container { max-width: 1600px; padding-top: 0 !important; padding-bottom: 3rem; padding-left: 3.5rem !important; padding-right: 3.5rem !important; }
.nav { display:flex; align-items:center; justify-content:space-between; padding:18px 0;
       border-bottom:1px solid @LINE@; margin-bottom: 8px; }
.brand { font-weight:700; font-size:1.05rem; letter-spacing:-.01em; display:flex; align-items:center; gap:10px; }
.brand .dot { width:14px; height:14px; border-radius:50% 50% 50% 0; background:@GREEN@; transform:rotate(-45deg); }
.brand b { color:@GREEN@; }
.nav .links a { color:@MUTED@; text-decoration:none; font-size:.9rem; margin-left:22px; }
.nav .links a:hover { color:@GREEN@; }
.hero { padding: 54px 0 26px; }
.hero h1 { font-size: 2.7rem; line-height:1.12; letter-spacing:-.03em; font-weight:700; margin:0 0 14px; max-width: 760px; }
.hero h1 em { font-style:normal; color:@GREEN@; }
.hero p { color:@MUTED@; font-size:1.08rem; max-width: 640px; margin:0 0 20px; line-height:1.6; }
.pill { display:inline-block; padding:6px 12px; border-radius:999px; background:@SOFT@; color:@GREEN@;
        font-size:.82rem; font-weight:600; margin: 0 8px 8px 0; }
.stats { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin: 14px 0 26px; }
.stat { background:@SURFACE@; border:1px solid @LINE@; border-radius:14px; padding:16px 18px; }
.stat .n { font-size:1.75rem; font-weight:700; letter-spacing:-.02em; color:@GREEN@; }
.stat .l { color:@MUTED@; font-size:.85rem; margin-top:2px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom:1px solid @LINE@; }
.stTabs [data-baseweb="tab"] { height:44px; padding:0 14px; font-weight:600; color:@MUTED@; }
.stTabs [aria-selected="true"] { color:@GREEN@ !important; }
.stTabs [data-baseweb="tab-highlight"] { background:@GREEN@ !important; }
.card { background:@SURFACE@; border:1px solid @LINE@; border-radius:14px; padding:18px 20px; margin:12px 0; }
.card .meta { display:flex; flex-wrap:wrap; gap:8px; align-items:center; color:@MUTED@; font-size:.82rem; margin-bottom:8px; }
.card .rv { font-size:1rem; line-height:1.6; margin:0 0 14px; }
.card mark { background:#E7F3C9; color:@INK@; padding:0 2px; border-radius:3px; }
.tag { padding:3px 10px; border-radius:999px; font-weight:600; font-size:.78rem; }
.tag.pos { background:@SOFT@; color:@GREEN@; } .tag.neg { background:@NEGSOFT@; color:@NEG@; }
.preds { display:grid; grid-template-columns: 170px repeat(3, 1fr); gap:6px 8px; align-items:center;
         font-size:.82rem; border-top:1px dashed @LINE@; padding-top:12px; }
.preds .h { color:@MUTED@; font-weight:600; font-size:.74rem; text-transform:uppercase; letter-spacing:.04em; }
.chip { padding:4px 8px; border-radius:8px; text-align:center; font-weight:500; font-family:'JetBrains Mono',monospace; font-size:.78rem; }
.chip.ok { background:@SOFT@; color:@GREEN@; } .chip.bad { background:@NEGSOFT@; color:@NEG@; }
.section-note { color:@MUTED@; font-size:.92rem; margin: 6px 0 14px; }
.code-title { font-weight:600; margin:22px 0 6px; }
.code-title span { display:inline-block; width:24px; height:24px; line-height:24px; text-align:center; border-radius:50%;
                   background:@GREEN@; color:#fff; font-size:.8rem; margin-right:8px; }
div[data-testid="stCodeBlock"] pre, .stCodeBlock pre { background:@CODE@ !important; border-radius:12px; }
div[data-testid="stCodeBlock"] code, .stCodeBlock code { color:@CODEFG@ !important; font-family:'JetBrains Mono',monospace !important; }
.stButton > button { border-radius:999px; border:1px solid @LINE@; background:@SURFACE@; color:@GREEN@; font-weight:600; }
.stButton > button:hover { border-color:@GREEN@; background:@SOFT@; color:@GREEN@; }
.foot { color:@MUTED@; font-size:.85rem; border-top:1px solid @LINE@; margin-top:40px; padding-top:16px; }
@media (max-width: 780px) { .stats{grid-template-columns:repeat(2,1fr);} .hero h1{font-size:2rem;}
  .preds{grid-template-columns:110px repeat(3,1fr);} }

/* ---- navigasi atas ---- */
.brand svg { flex:none; }
.navline { border-bottom:1px solid @LINE@; margin: 2px 0 4px; }
.st-key-page { width:100% !important; display:flex; justify-content:flex-end; }
.st-key-page [data-testid="stRadio"], .st-key-page [role="radiogroup"] { width:auto; }
.st-key-page [role="radiogroup"] { gap:2px; justify-content:flex-end; flex-wrap:wrap; }
.st-key-page [data-testid="stRadioOption"] { padding:7px 14px; border-radius:999px; margin:0 !important; cursor:pointer; }
.st-key-page [data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) { display:none !important; }
.st-key-page [data-testid="stRadioOption"] p { font-weight:600; font-size:.92rem; color:@MUTED@; margin:0; }
.st-key-page [data-testid="stRadioOption"]:hover p { color:@GREEN@; }
.st-key-page [data-testid="stRadioOption"][data-selected="true"] { background:@SOFT@; }
.st-key-page [data-testid="stRadioOption"][data-selected="true"] p { color:@GREEN@; }
/* ---- tombol utama ---- */
.stButton button[kind="primary"] { background:@GREEN@; color:#fff; border:1px solid @GREEN@; border-radius:999px; font-weight:600; padding:.55rem 1rem; }
.stButton button[kind="primary"]:hover { background:#17573A; border-color:#17573A; color:#fff; }
.stButton button[kind="primary"] p { color:#fff; }
.stButton button[kind="secondary"] { padding:.55rem 1rem; }
/* ---- beranda ---- */
.hero2 { padding: 56px 0 10px; }
.badge { display:inline-block; padding:6px 12px; border-radius:999px; background:@SOFT@; color:@GREEN@; font-weight:600;
         font-size:.8rem; border:1px solid #D3E6CF; margin-bottom:16px; }
.hero2 h1 { font-size:3.7rem; line-height:1.05; letter-spacing:-.035em; font-weight:800; margin:0 0 20px; max-width:1000px; }
.hero2 h1 em { font-style:normal; color:@GREEN@; }
.hero2 p { color:@MUTED@; font-size:1.2rem; line-height:1.65; margin:0 0 20px; max-width:760px; }
.vis { position:relative; width:100%; max-width:390px; aspect-ratio:1; margin:10px auto; }
.donut { position:absolute; inset:7%; border-radius:50%; display:flex; align-items:center; justify-content:center;
         box-shadow:0 18px 50px rgba(31,107,69,.18); }
.hole { width:64%; height:64%; border-radius:50%; background:#fff; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.hole .big { font-size:2.6rem; font-weight:800; letter-spacing:-.03em; color:@GREEN@; line-height:1; }
.hole .sm { color:@MUTED@; font-size:.85rem; margin-top:4px; }
.fl { position:absolute; background:#fff; border:1px solid @LINE@; border-radius:12px; padding:8px 12px; font-size:.82rem;
      box-shadow:0 8px 24px rgba(23,38,30,.10); line-height:1.35; }
.fl .sw { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
.fl small { display:block; color:@MUTED@; font-size:.74rem; }
.fl b { font-weight:700; }
.fl.f1 { top:2%; left:0; } .fl.f2 { top:2%; right:0; } .fl.f3 { bottom:6%; left:-2%; }
.sec { margin:34px 0 14px; }
.sec .ey { font-size:.74rem; letter-spacing:.12em; font-weight:700; color:@GREEN@; text-transform:uppercase; }
.sec h2 { font-size:1.65rem; font-weight:700; letter-spacing:-.02em; margin:4px 0 0; padding:0 !important; }
.steps { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }
.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
.grid2 { display:grid; grid-template-columns:repeat(2,1fr); gap:14px; }
.box { background:@SURFACE@; border:1px solid @LINE@; border-radius:14px; padding:18px 20px; }
.box h4 { margin:0 0 6px; padding:0 !important; font-size:1.02rem; font-weight:700; }
.box p { margin:0; color:@MUTED@; font-size:.9rem; line-height:1.55; }
.box .num { width:28px; height:28px; line-height:28px; text-align:center; border-radius:50%; background:@GREEN@; color:#fff;
            font-weight:700; font-size:.85rem; margin-bottom:10px; }
.box .big { font-size:1.9rem; font-weight:800; letter-spacing:-.02em; color:@GREEN@; line-height:1.1; margin-bottom:4px; }
.box .mid { font-size:.78rem; font-weight:600; color:@MUTED@; text-transform:uppercase; letter-spacing:.05em; margin-bottom:6px; }
.ph h2 { font-size:1.7rem; font-weight:700; letter-spacing:-.02em; margin:22px 0 4px; padding:0 !important; }
.ph p { color:@MUTED@; margin:0 0 10px; }
@media (max-width: 780px) { .block-container{padding-left:1.1rem !important; padding-right:1.1rem !important;} .hero2{padding-top:28px;} .hero2 p{font-size:1.02rem;} .steps{grid-template-columns:repeat(2,1fr);} .grid3,.grid2{grid-template-columns:1fr;}
  .hero2 h1{font-size:2.1rem;} .st-key-page{justify-content:flex-start;} .st-key-page [role="radiogroup"]{justify-content:flex-start;} .vis{max-width:300px;} .fl{font-size:.74rem;padding:6px 9px;} }
</style>
"""
for k, v in C.items():
    CSS = CSS.replace(f"@{k}@", v)
st.markdown(CSS, unsafe_allow_html=True)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": C["LINE"],
                     "axes.labelcolor": C["MUTED"], "xtick.color": C["MUTED"], "ytick.color": C["MUTED"],
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": C["SURFACE"],
                     "axes.facecolor": C["SURFACE"]})


# ----------------------------- data (di-cache) -----------------------------
@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS)


@st.cache_data
def load_tables():
    """Baca tabel hasil dari results/; jika berkasnya tidak ada, hitung dari prediksi."""
    df = load_predictions()
    y_true = df["Sentiment"].tolist()
    y_bin = (df["Sentiment"] == "Positive").astype(int).values

    def baca(nama, hitung):
        f = RESULTS_DIR / nama
        return pd.read_csv(f) if f.exists() else hitung()

    rekap_ = baca("rekapitulasi_metrik_evaluasi_3model.csv", lambda: metrics_table(df, y_true, y_bin)[0])
    ci_ = baca("selang_kepercayaan_wilson.csv",
               lambda: wilson_table(metrics_table(df, y_true, y_bin)[1], y_true))
    viz_ = pd.read_csv(RESULTS_DIR / "metrik_bootstrap_acc_f1.csv")
    mc_ = baca("uji_mcnemar_bonferroni.csv", lambda: mcnemar_table(df, y_true))
    return rekap_, ci_, viz_, mc_


df = load_predictions()
rekap, ci, viz, mc = load_tables()
y_true = df["Sentiment"].tolist()
y_bin = (df["Sentiment"] == "Positive").astype(int).values
exp_names = [f"{ml} - {sl}" for ml in MODEL_NAMES.values() for sl in SCEN_NAMES.values()]
exp_key = {f"{ml} - {sl}": (m, s) for m, ml in MODEL_NAMES.items() for s, sl in SCEN_NAMES.items()}
best = rekap.sort_values("Accuracy", ascending=False).iloc[0]


def idn(x, d=1):
    """Angka berformat Indonesia (koma desimal)."""
    return f"{x:.{d}f}".replace(".", ",")


# ----------------------------- navigasi ------------------------------------
PAGES = ["Beranda", "Cari ulasan", "Skenario", "Hasil", "Uji statistik", "Tentang"]
if "page" not in st.session_state:
    st.session_state["page"] = "Beranda"


def go(p_):
    st.session_state["page"] = p_


BRAND_SVG = ('<svg width="30" height="30" viewBox="0 0 30 30"><rect width="30" height="30" rx="8" fill="#1F6B45"/>'
             '<path d="M8 10.5A2.5 2.5 0 0 1 10.5 8h9a2.5 2.5 0 0 1 2.5 2.5v6a2.5 2.5 0 0 1-2.5 2.5H14l-4 3v-3a2.5 2.5 0 0 1-2-2.45z" '
             'fill="none" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/>'
             '<path d="M11.5 13.5l2.2 2.2 4.3-4.3" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round" '
             'stroke-linejoin="round"/></svg>')
nav_l, nav_r = st.columns([1, 3], vertical_alignment="center")
nav_l.markdown(f'<div class="brand">{BRAND_SVG}<span>Sentimen<b>LLM</b></span></div>', unsafe_allow_html=True)
nav_r.radio("Halaman", PAGES, key="page", horizontal=True, label_visibility="collapsed")
st.markdown('<div class="navline"></div>', unsafe_allow_html=True)
page = st.session_state["page"]

JUDUL = {
    "Cari ulasan": ("Cari ulasan", "Telusuri ulasan uji dengan kata kunci dan lihat prediksi tiap model dan skenario."),
    "Skenario": ("Skenario prompt", "Perbedaan zero-shot, 3-shot, dan 5-shot beserta hasilnya pada tiap model."),
    "Hasil": ("Hasil evaluasi", "Metrik, grafik, confusion matrix, kurva ROC, dan selang kepercayaan."),
    "Uji statistik": ("Uji statistik", "Apakah selisih akurasi antar konfigurasi benar-benar nyata?"),
    "Tentang": ("Tentang", "Tentang proyek, cara memakai dashboard, dan cara mereproduksi hasilnya."),
}
if page != "Beranda":
    jd, ds = JUDUL[page]
    st.markdown(f'<div class="ph"><h2>{jd}</h2><p>{ds}</p></div>', unsafe_allow_html=True)


# ----------------------------- beranda -------------------------------------
def terbaik(model_label):
    sub = rekap[rekap["Model & Skenario"].str.startswith(model_label + " - ")]
    return sub.sort_values("Accuracy", ascending=False).iloc[0]


def akurasi(model_label, skenario_label):
    return float(rekap[rekap["Model & Skenario"] == f"{model_label} - {skenario_label}"]["Accuracy"].iloc[0])


if page == "Beranda":
    n_pos = int((df["Sentiment"] == "Positive").sum())
    n_neg = len(df) - n_pos
    pp = n_pos / len(df) * 100
    bm, bs = best["Model & Skenario"].split(" - ")
    qw, ds_, gm = (terbaik(MODEL_NAMES[k]) for k in ("Qwen", "DeepSeek", "Gemma"))

    st.markdown("""<div class="hero2"><span class="badge">LLM · Zero-shot &amp; Few-shot</span>
      <h1>Klasifikasi Sentimen Ulasan <em>E-Commerce Indonesia</em> dengan LLM</h1>
      <p>Tiga LLM terbuka diuji tanpa pelatihan ulang pada ulasan produk PRDECT-ID dengan prompt zero-shot,
      3-shot, dan 5-shot, lalu dibandingkan secara statistik.</p>
      <div><span class="pill">Qwen2.5-7B</span><span class="pill">DeepSeek-R1-Distill-7B</span>
      <span class="pill">Gemma-2-2B</span></div></div>""", unsafe_allow_html=True)
    b1, b2, _sp = st.columns([1.1, 1.1, 4])
    b1.button("Mulai cari ulasan  →", on_click=go, args=("Cari ulasan",), type="primary", width="stretch")
    b2.button("Lihat performa model", on_click=go, args=("Hasil",), width="stretch")

    st.markdown(f"""
    <div class="stats">
      <div class="stat"><div class="n">{len(df)}</div><div class="l">ulasan uji PRDECT-ID</div></div>
      <div class="stat"><div class="n">3</div><div class="l">model LLM terbuka</div></div>
      <div class="stat"><div class="n">3</div><div class="l">skenario prompt</div></div>
      <div class="stat"><div class="n">{idn(best['Accuracy'])}%</div><div class="l">akurasi terbaik · {html.escape(best['Model & Skenario'])}</div></div>
    </div>

    <div class="sec"><div class="ey">Alur analisis</div><h2>Cara kerja eksperimen</h2></div>
    <div class="steps">
      <div class="box"><div class="num">1</div><h4>Data</h4>
        <p>{len(df)} ulasan uji PRDECT-ID ({n_pos} positif, {n_neg} negatif). Teks dibersihkan sebelum dimasukkan ke prompt.</p></div>
      <div class="box"><div class="num">2</div><h4>Prompt</h4>
        <p>Tiga skenario: zero-shot, 3-shot, dan 5-shot dengan contoh berlabel yang ditulis manual.</p></div>
      <div class="box"><div class="num">3</div><h4>Inferensi</h4>
        <p>Tiga LLM dijalankan dalam 4-bit tanpa pelatihan; jawaban dibaca sebagai Positive atau Negative.</p></div>
      <div class="box"><div class="num">4</div><h4>Evaluasi</h4>
        <p>Accuracy, macro-F1, AUC, selang kepercayaan, dan uji McNemar dengan koreksi Bonferroni.</p></div>
    </div>

    <div class="sec"><div class="ey">Temuan utama</div><h2>Apa yang kami temukan</h2></div>
    <div class="grid3">
      <div class="box"><div class="mid">Paling akurat</div><div class="big">{idn(qw['Accuracy'])}%</div>
        <h4>Qwen2.5-7B</h4><p>Akurasi tertinggi pada {qw['Model & Skenario'].split(' - ')[1]}, dengan Macro-F1 {idn(qw['F1 (macro)'], 2)}%.</p></div>
      <div class="box"><div class="mid">Kecil tapi setara</div><div class="big">{idn(gm['Accuracy'])}%</div>
        <h4>Gemma-2-2B</h4><p>Hanya 2 miliar parameter, namun tidak berbeda signifikan dari Qwen2.5-7B.</p></div>
      <div class="box"><div class="mid">Few-shot tidak selalu lebih baik</div>
        <div class="big">{idn(akurasi(MODEL_NAMES['DeepSeek'], 'Zero-Shot'))}% → {idn(akurasi(MODEL_NAMES['DeepSeek'], '5-Shot'))}%</div>
        <h4>DeepSeek-R1-Distill-7B</h4><p>Akurasi turun dari zero-shot ke 5-shot, dan penurunannya signifikan secara statistik.</p></div>
    </div>

    <div class="sec"><div class="ey">Model</div><h2>Tiga model yang diuji</h2></div>
    <div class="grid3">
      <div class="box"><h4>Qwen2.5-7B-Instruct</h4><p>7 miliar parameter, model instruksi umum. Terbaik: {idn(qw['Accuracy'])}%.</p></div>
      <div class="box"><h4>DeepSeek-R1-Distill-Qwen-7B</h4><p>7 miliar parameter, hasil distilasi model penalaran. Terbaik: {idn(ds_['Accuracy'])}%.</p></div>
      <div class="box"><h4>gemma-2-2b-it</h4><p>2 miliar parameter, model paling ringkas. Terbaik: {idn(gm['Accuracy'])}%.</p></div>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------- 1. cari ulasan (kueri) ----------------------
if page == "Cari ulasan":
    st.markdown('<div class="section-note">Ketik kata kunci untuk mencari ulasan uji. Setiap hasil menampilkan '
                'label sebenarnya dan prediksi 9 konfigurasi (✓ benar, ✗ salah; angka = keyakinan model pada label yang diprediksi).</div>',
                unsafe_allow_html=True)
    CONTOH = ["kecewa", "bagus", "rusak", "cepat", "tidak sesuai", "puas"]
    if "q" not in st.session_state:
        st.session_state["q"] = "kecewa"

    def set_q(v):
        st.session_state["q"] = v

    st.text_input("Kata kunci", key="q", placeholder="mis. kecewa, bagus, rusak ...")
    cols = st.columns(len(CONTOH))
    for c, v in zip(cols, CONTOH):
        c.button(v, key=f"ex_{v}", on_click=set_q, args=(v,), width="stretch")

    f1, f2, f3 = st.columns([1, 1.3, 1])
    kelas = f1.selectbox("Label sebenarnya", ["Semua", "Positive", "Negative"])
    salah = f2.checkbox("Hanya yang salah diprediksi ≥ 1 konfigurasi")
    batas = f3.selectbox("Tampilkan maksimal", [5, 10, 20, 50], index=1)

    q = st.session_state["q"].strip().lower()
    cols_pred = [f"{m}_Pred_{s}" for m in MODEL_NAMES for s in SCEN_NAMES]
    mask = pd.Series(True, index=df.index)
    if q:
        mask &= df["Cleaned_Review"].fillna("").str.lower().str.contains(q, regex=False)
    if kelas != "Semua":
        mask &= df["Sentiment"] == kelas
    if salah:
        mask &= df.apply(lambda r: any(r[c] != r["Sentiment"] for c in cols_pred), axis=1)
    hasil = df[mask]
    ket = f"untuk “{html.escape(q)}”" if q else ""
    st.markdown(f"**{len(hasil)} hasil** {ket}", unsafe_allow_html=True)

    pat = re.compile(re.escape(html.escape(q)), re.I) if q else None
    for _, row in hasil.head(batas).iterrows():
        teks = html.escape(str(row["Customer Review"]))
        if pat:
            teks = pat.sub(lambda m_: f"<mark>{m_.group(0)}</mark>", teks)
        tag = "pos" if row["Sentiment"] == "Positive" else "neg"
        grid = '<div class="h">Model</div>' + "".join(f'<div class="h" style="text-align:center">{sl}</div>'
                                                     for sl in SCEN_NAMES.values())
        for m, ml in MODEL_NAMES.items():
            grid += f"<div>{ml}</div>"
            for s in SCEN_NAMES:
                pred, prob = row[f"{m}_Pred_{s}"], row[f"{m}_Prob_{s}"]
                ok = pred == row["Sentiment"]
                # keyakinan pada label yang diprediksi (Prob_* = P(Positive), jadi Negative = 1 - P)
                if pred == "Unknown":
                    isi = "?"
                else:
                    conf = prob if pred == "Positive" else 1 - prob
                    isi = f"{pred[:3]} {idn(conf, 2)}"
                grid += f'<div class="chip {"ok" if ok else "bad"}">{"✓" if ok else "✗"} {isi}</div>'
        st.markdown(f"""
        <div class="card">
          <div class="meta"><span class="tag {tag}">{row['Sentiment']}</span>
            <span>★ {row['Customer Rating']}</span><span>·</span><span>{html.escape(str(row['Category']))}</span></div>
          <p class="rv">{teks}</p>
          <div class="preds">{grid}</div>
        </div>""", unsafe_allow_html=True)
    if len(hasil) > batas:
        st.caption(f"Menampilkan {batas} dari {len(hasil)} hasil. Perkecil kata kunci atau naikkan batas tampilan.")

# ----------------------------- 1b. skenario --------------------------------
if page == "Skenario":
    st.markdown('<div class="section-note">Tiga skenario prompt diuji pada tiga model. Isi ulasan di bawah untuk melihat '
                'prompt yang dikirim pada tiap skenario; angka di bawahnya adalah hasil pada 500 ulasan uji.</div>',
                unsafe_allow_html=True)
    ulasan = st.text_area("Contoh ulasan", df["Cleaned_Review"].iloc[0], height=80)
    URAIAN = {
        "ZeroShot": ("Zero-Shot", "0 contoh", "Model hanya diberi instruksi, tanpa contoh jawaban."),
        "FewShot_3": ("3-Shot", "3 contoh", "Instruksi + 3 contoh berlabel (Positive, Negative, Positive) yang ditulis manual."),
        "FewShot_5": ("5-Shot", "5 contoh", "Instruksi + 5 contoh berlabel (3 Positive, 2 Negative) yang ditulis manual."),
    }
    for skey, (sl, jml, ket_) in URAIAN.items():
        st.markdown(f'<div class="card"><div class="meta"><span class="tag pos">{sl}</span><span>{jml}</span></div>'
                    f'<p class="rv" style="margin:0">{ket_}</p></div>', unsafe_allow_html=True)
        cm_ = st.columns(3)
        for col, (mkey, ml) in zip(cm_, MODEL_NAMES.items()):
            r = rekap[rekap["Model & Skenario"] == f"{ml} - {sl}"].iloc[0]
            col.markdown(f'<div class="stat" style="margin-bottom:10px"><div class="l">{ml}</div>'
                         f'<div class="n">{idn(r["Accuracy"])}%</div>'
                         f'<div class="l">Accuracy · Macro-F1 {idn(r["F1 (macro)"], 2)}%</div></div>',
                         unsafe_allow_html=True)
        with st.expander(f"Lihat prompt {sl}"):
            st.code(build_prompt(ulasan.strip().lower(), SCENARIOS[skey][1]), language="text", wrap_lines=True)
    st.caption("Few-shot tidak selalu lebih baik: pada DeepSeek, 5-shot justru turun signifikan; pada Qwen dan Gemma "
               "selisihnya kecil dan tidak signifikan.")

# ----------------------------- 2. hasil ------------------------------------
if page == "Hasil":
    tab = rekap.drop(columns=["CM [[TN,FP],[FN,TP]]"]).set_index("Model & Skenario")
    st.dataframe(tab.style.format({"Accuracy": "{:.2f}", "Precision (macro)": "{:.2f}", "Recall (macro)": "{:.2f}",
                                   "F1 (macro)": "{:.2f}", "AUC": "{:.4f}"})
                 .highlight_max(subset=["Accuracy", "F1 (macro)", "AUC"], color=C["SOFT"]), width="stretch")
    st.caption("Accuracy, Precision, Recall, F1 dalam persen. `Unknown` = keluaran yang tidak terbaca sebagai label "
               "(dihitung salah).")
    st.markdown('<div class="card" style="background:@SOFT@;border-color:@SOFT@"><b>Temuan:</b> Qwen2.5-7B terbaik secara numerik; '
                'Gemma-2-2B (jauh lebih kecil) tidak berbeda signifikan dengannya; DeepSeek-R1-Distill turun signifikan '
                'pada 5-shot. Few-shot tidak selalu lebih baik dari zero-shot.</div>'.replace("@SOFT@", C["SOFT"]),
                unsafe_allow_html=True)

    metrik = st.radio("Metrik", ["Accuracy", "MacroF1"], horizontal=True,
                      format_func=lambda k: {"Accuracy": "Accuracy", "MacroF1": "Macro-F1"}[k])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(SCEN_NAMES))
    w = 0.26
    for i, ml in enumerate(MODEL_NAMES.values()):
        sub = viz[viz["Model"] == ml].set_index("Skenario").loc[list(SCEN_NAMES.values())]
        val, lo, hi = sub[metrik].values, sub[metrik + "_lo"].values, sub[metrik + "_hi"].values
        pos = x + (i - 1) * w
        ax.bar(pos, val, w, label=ml, color=PLOT_COLORS[i], yerr=[val - lo, hi - val], capsize=3,
               error_kw={"elinewidth": 1, "ecolor": C["MUTED"]})
        for px, v, h in zip(pos, val, hi):
            ax.text(px, h + 0.012, f"{v:.3f}".replace(".", ","), ha="center", fontsize=8, color=C["INK"])
    ax.set_xticks(x)
    ax.set_xticklabels(list(SCEN_NAMES.values()))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"{'Accuracy' if metrik == 'Accuracy' else 'Macro-F1'} (CI 95% bootstrap)")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.markdown("##### Confusion matrix")
        pilih = st.selectbox("Model & skenario", exp_names, index=2)
        m, s = exp_key[pilih]
        cm = confusion_matrix(y_true, df[f"{m}_Pred_{s}"], labels=LABELS)
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(C["GREEN"], as_cmap=True), cbar=False, ax=ax,
                    xticklabels=LABELS, yticklabels=LABELS, linewidths=2, linecolor=C["SURFACE"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        unk = int((df[f"{m}_Pred_{s}"] == "Unknown").sum())
        if unk:
            st.caption(f"{unk} keluaran `Unknown` tidak muncul di matriks (dihitung salah pada Accuracy).")
    with right:
        st.markdown("##### Kurva ROC")
        model_pilih = st.selectbox("Model", list(MODEL_NAMES.values()))
        mk = [k for k, v in MODEL_NAMES.items() if v == model_pilih][0]
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        for (sk, sl), col in zip(SCEN_NAMES.items(), [C["MUTED"], C["GREEN"], C["LEAF"]]):
            prob = df[f"{mk}_Prob_{sk}"].values
            fpr, tpr, _ = roc_curve(y_bin, prob)
            ax.plot(fpr, tpr, color=col, lw=1.8, label=f"{sl} (AUC = {roc_auc_score(y_bin, prob):.3f})")
        ax.plot([0, 1], [0, 1], "--", color=C["LINE"], lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("##### CI 95% Wilson untuk Accuracy")
    st.dataframe(ci.set_index("Model & Skenario"), width="stretch")

# ----------------------------- 3. uji statistik ----------------------------
if page == "Uji statistik":
    st.markdown(
        "Uji **McNemar exact** membandingkan dua konfigurasi pada ulasan yang sama: yang dihitung hanya ulasan tempat "
        "keduanya **berbeda** (satu benar, satu salah). Dengan 18 perbandingan, ambang signifikansi dikoreksi "
        "Bonferroni menjadi **α = 0,05/18 ≈ 0,0028**.")
    sig_col = [c for c in mc.columns if c.startswith("Signifikan")][0]
    hanya = st.checkbox("Tampilkan hanya yang signifikan")
    shown = mc[mc[sig_col] == "Ya"] if hanya else mc
    st.dataframe(shown.set_index("Perbandingan").style.format({"p-value": "{:.3g}", "p Bonferroni": "{:.3g}"}),
                 width="stretch")
    st.caption("A = konfigurasi pertama, B = kedua pada tiap baris. Selisih akurasi saja belum membuktikan perbedaan "
               "nyata; kesimpulan memakai p-value ini.")

# ----------------------------- 4. contoh penggunaan ------------------------
if page == "Tentang":
    st.markdown(f"""
    <div class="grid2">
      <div class="box"><h4>Tujuan</h4><p>Membandingkan prompt zero-shot, 3-shot, dan 5-shot pada tiga LLM terbuka untuk
        klasifikasi sentimen ulasan produk e-commerce berbahasa Indonesia, tanpa melatih ulang model.</p></div>
      <div class="box"><h4>Data</h4><p>PRDECT-ID: {len(df)} ulasan uji. Prediksi tiap ulasan disimpan sehingga dashboard
        berjalan tanpa GPU.</p></div>
      <div class="box"><h4>Evaluasi</h4><p>Accuracy, precision, recall, F1 macro, AUC, selang kepercayaan Wilson dan bootstrap,
        serta uji McNemar exact dengan koreksi Bonferroni (18 perbandingan).</p></div>
      <div class="box"><h4>Tim</h4><p>Fatimatus Zahroh, Intan Dwi Safrida, dan Agus Eko Minarno (pembimbing),
        Informatika, Universitas Muhammadiyah Malang.
        <a href="{CAPSULE_URL}" target="_blank" style="color:{C['GREEN']}">Capsule Code Ocean</a></p></div>
    </div>
    <div class="sec"><div class="ey">Panduan</div><h2>Cara memakai dan mereproduksi</h2></div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="code-title"><span>1</span>Cari ulasan di dashboard</div>', unsafe_allow_html=True)
    st.markdown("Buka halaman **Cari ulasan**, ketik kata kunci (atau klik contoh kueri), lalu atur filter.")
    st.table(pd.DataFrame({
        "Kueri": ["kecewa", "bagus + filter Negative", "rusak + ✓ hanya yang salah"],
        "Yang ditampilkan": ["Ulasan yang memuat “kecewa” beserta prediksi 9 konfigurasi",
                             "Ulasan bernada positif yang sebenarnya berlabel Negative (kasus sulit)",
                             "Ulasan “rusak” yang salah diprediksi minimal satu model"]}).set_index("Kueri"))

    st.markdown('<div class="code-title"><span>2</span>Reproduksi hasil di Code Ocean (CPU)</div>', unsafe_allow_html=True)
    st.code("bash code/run        # evaluasi dari prediksi tersimpan, hasil di /results", language="bash")

    st.markdown('<div class="code-title"><span>3</span>Jalankan ulang inferensi model (butuh GPU)</div>', unsafe_allow_html=True)
    st.code("export HF_TOKEN=hf_xxx\npython code/main.py --mode inference --models Gemma --limit 20\n"
            "python code/main.py --mode all        # 3 model x 3 skenario x 500 ulasan", language="bash")

    st.markdown('<div class="code-title"><span>4</span>Baca prediksi dengan Python</div>', unsafe_allow_html=True)
    st.code('''import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("data/hasil_prediksi_eksperimen_prdect_3model.csv")

# kueri: ulasan yang mengandung kata "kecewa"
print(df[df.Cleaned_Review.str.contains("kecewa")][["Sentiment", "Qwen_Pred_FewShot_5"]].head())

# akurasi dan macro-F1 tiap konfigurasi
for m in ["Qwen", "DeepSeek", "Gemma"]:
    for s in ["ZeroShot", "FewShot_3", "FewShot_5"]:
        pred = df[f"{m}_Pred_{s}"]
        acc = accuracy_score(df.Sentiment, pred) * 100
        f1 = f1_score(df.Sentiment, pred, labels=["Negative", "Positive"], average="macro") * 100
        print(f"{m:9s} {s:10s} acc={acc:.1f}  macroF1={f1:.2f}")''', language="python")

    st.markdown('<div class="code-title"><span>5</span>Lihat prompt tiap skenario</div>', unsafe_allow_html=True)
    st.markdown("Buka halaman **Skenario** untuk melihat prompt zero-shot, 3-shot, dan 5-shot beserta hasilnya.")
    st.caption("Inferensi langsung membutuhkan GPU untuk memuat model 7B, sehingga tidak dijalankan di dashboard ini. "
               "Hasil di atas berasal dari eksperimen yang sudah selesai.")

st.markdown(f"""<div class="foot">Fatimatus Zahroh · Intan Dwi Safrida · Agus Eko Minarno — Universitas Muhammadiyah Malang ·
<a href="{CAPSULE_URL}" target="_blank" style="color:{C['GREEN']}">Capsule Code Ocean</a></div>""", unsafe_allow_html=True)
