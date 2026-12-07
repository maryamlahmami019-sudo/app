import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from tensorflow import keras

st.set_page_config(page_title="FraudShield · Fraud Analytics", page_icon="🛡️", layout="wide")

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
RED, ORANGE, GREEN, CYAN, PURPLE = "#ff4d6d", "#fbbf24", "#10d99a", "#22d3ee", "#a78bfa"

# ======================= STYLE (dark dashboard) =======================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown { font-family:'Inter',sans-serif; }
.stApp { background:#080b13; color:#e5e7eb; }
.block-container { padding-top:1.4rem; max-width:1400px; }
#MainMenu, footer { visibility:hidden; }
header[data-testid="stHeader"], [data-testid="stHeader"] { background:#080b13 !important; }
[data-testid="stToolbar"] { visibility:hidden; }
[data-testid="stDecoration"] { display:none; }

/* texte sidebar visible */
section[data-testid="stSidebar"] *, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p { color:#cbd5e1 !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color:#fff !important; }
section[data-testid="stSidebar"] hr { border-color:#1b2434; }

/* uploader sombre */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] { background:#0f1420 !important; border:1px dashed #2a3547 !important; border-radius:14px; }
[data-testid="stFileUploader"] * { color:#cbd5e1 !important; }
[data-testid="stFileUploader"] small { color:#8b95a7 !important; }
[data-testid="stFileUploader"] button { background:#1b2434 !important; color:#fff !important; border:1px solid #2a3547 !important; }
[data-testid="stExpander"] { border:1px solid #1b2434 !important; border-radius:14px; background:#0f1420; }
button[data-baseweb="tab"] { color:#94a3b8; }
button[data-baseweb="tab"][aria-selected="true"] { color:#ff4d6d; }

section[data-testid="stSidebar"] { background:#0a0e17; border-right:1px solid #1b2434; }

/* header */
.topbar { display:flex; justify-content:space-between; align-items:center; margin-bottom:18px; }
.logo { width:52px; height:52px; border-radius:16px; background:linear-gradient(135deg,#ff4d6d,#ff8a3d);
  display:flex; align-items:center; justify-content:center; font-size:1.5rem; box-shadow:0 8px 22px rgba(255,77,109,.35); }
.ttl { margin-left:16px; } .ttl h1 { margin:0; font-size:1.5rem; font-weight:800; color:#fff; }
.ttl p { margin:2px 0 0; font-size:.88rem; color:#8b95a7; }
.pill { background:rgba(16,217,154,.1); border:1px solid rgba(16,217,154,.35); color:#10d99a;
  padding:7px 14px; border-radius:10px; font-size:.82rem; font-weight:600; }

/* KPI */
.kpi { background:#0f1420; border:1px solid #1b2434; border-radius:16px; padding:16px 18px; min-height:150px; box-sizing:border-box; }
.kpi.hot { background:linear-gradient(135deg,#2a0f1a,#150c14); border-color:#4a1a2a; }
.kpi-top { display:flex; justify-content:space-between; align-items:flex-start; }
.kl { font-size:.82rem; color:#8b95a7; line-height:1.25; } .kv { font-size:1.55rem; font-weight:800; margin-top:6px; white-space:nowrap; }
.kico { min-width:40px; width:40px; height:40px; border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:1.2rem; }
.ks { font-size:.74rem; color:#8b95a7; margin-top:10px; line-height:1.3; }

/* containers */
div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stContainer"] { background:#0f1420; border:1px solid #1b2434 !important; border-radius:18px !important; }
.st-title { font-size:1.12rem; font-weight:700; color:#fff; } .st-sub { font-size:.84rem; color:#8b95a7; margin-bottom:6px; }

/* rows */
.rrow { display:flex; justify-content:space-between; align-items:center; background:#0b101b; border:1px solid #1b2434;
  border-radius:12px; padding:13px 16px; margin-top:10px; }
.rrow.hot { background:#1c0f18; border-color:#4a1a2a; }
.rt { font-weight:600; color:#f1f5f9; } .rs { font-size:.8rem; color:#8b95a7; } .rp { font-weight:800; font-size:1.05rem; }
.brow { margin-top:14px; } .bhead { display:flex; justify-content:space-between; align-items:center; margin-bottom:7px; }
.bl { display:flex; align-items:center; gap:12px; color:#e5e7eb; }
.bi { width:36px; height:36px; border-radius:10px; display:flex; align-items:center; justify-content:center; }
.bv { font-weight:700; color:#fff; } .btrack { height:7px; background:#1b2434; border-radius:99px; overflow:hidden; }
.btrack > div { height:100%; border-radius:99px; }
.mh { background:#0b101b; border:1px solid #1b2434; border-radius:14px; padding:18px 8px; text-align:center; }
.mh .v { font-size:1.55rem; font-weight:800; } .mh .l { font-size:.78rem; color:#8b95a7; }
.tx { display:flex; justify-content:space-between; align-items:center; background:#0b101b; border-radius:10px; padding:11px 14px; margin-top:8px; }
.tx .id { font-family:monospace; color:#cbd5e1; font-size:.85rem; } .tx .am { font-weight:700; color:#fff; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#ff4d6d; margin-right:10px; }
.badge-ok { background:rgba(16,217,154,.12); color:#10d99a; padding:3px 10px; border-radius:99px; font-size:.74rem; font-weight:700; }

/* résultat */
@keyframes pop { 0%{transform:scale(.93);opacity:0} 100%{transform:scale(1);opacity:1} }
.result { border-radius:18px; padding:24px 18px; text-align:center; color:#fff; animation:pop .4s ease; }
.result.ok  { background:linear-gradient(135deg,#065f46,#10b981); box-shadow:0 10px 26px rgba(16,185,129,.3); }
.result.bad { background:linear-gradient(135deg,#9f1239,#f97316); box-shadow:0 10px 26px rgba(255,77,109,.35); }
.result .tag { font-size:1.3rem; font-weight:800; } .result .sub { opacity:.92; font-size:.88rem; margin-top:4px; }
.step { display:flex; gap:14px; padding:10px 0; align-items:flex-start; }
.step .n { min-width:34px; height:34px; border-radius:50%; background:linear-gradient(135deg,#ff4d6d,#a78bfa); color:#fff;
  display:flex; align-items:center; justify-content:center; font-weight:700; }
.step b { color:#fff; } .step span { color:#8b95a7; font-size:.9rem; }

div.stButton > button { border-radius:12px; font-weight:600; border:1px solid #2a3547; background:#111827; color:#e5e7eb; white-space:nowrap; transition:all .15s; }
div.stButton > button:hover { border-color:#ff4d6d; color:#ff4d6d; transform:translateY(-2px); }
div.stButton > button[kind="primary"] { background:linear-gradient(135deg,#ff4d6d,#ff8a3d); border:none; color:#fff; }
div.stButton > button[kind="primary"]:hover { color:#fff; box-shadow:0 10px 22px rgba(255,77,109,.4); }
button[data-baseweb="tab"] { font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ======================= CHARGEMENT =======================
@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("fraud_detection_model.keras")
    scaler = joblib.load("scaler.pkl")
    try:
        thr = json.load(open("threshold.json"))["threshold"]
    except FileNotFoundError:
        thr = 0.5
    return model, scaler, thr

@st.cache_data
def load_examples():
    try:
        return json.load(open("exemples.json"))
    except FileNotFoundError:
        return None

model, scaler, default_thr = load_artifacts()
examples = load_examples()

def predict(df):
    X = scaler.transform(df[FEATURES])
    return model.predict(X, batch_size=4096, verbose=0).ravel()

# ======================= HELPERS HTML =======================
def kpi(label, value, color="#fff", sub="", ico="", hot=False):
    return (f'<div class="kpi {"hot" if hot else ""}"><div class="kpi-top"><div><div class="kl">{label}</div>'
            f'<div class="kv" style="color:{color}">{value}</div></div>'
            f'<div class="kico" style="background:{color}22;color:{color}">{ico}</div></div>'
            f'<div class="ks">{sub}</div></div>')

def risk_row(title, sub, pct, color, hot=False):
    return (f'<div class="rrow {"hot" if hot else ""}"><div><div class="rt">{title}</div><div class="rs">{sub}</div></div>'
            f'<div class="rp" style="color:{color}">{pct}</div></div>')

def bar_row(ico, label, val, frac, color):
    return (f'<div class="brow"><div class="bhead"><div class="bl"><div class="bi" style="background:{color}22;color:{color}">{ico}</div>'
            f'{label}</div><div class="bv">{val}</div></div><div class="btrack"><div style="width:{max(frac,0.02)*100:.0f}%;background:{color}"></div></div></div>')

def dark_fig(fig, h=300):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#8b95a7"),
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    fig.update_xaxes(gridcolor="#151c2b", zeroline=False)
    fig.update_yaxes(gridcolor="#151c2b", zeroline=False)
    return fig

def gauge(p, thr):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number={"suffix": "%", "font": {"size": 44, "color": "#fff"}, "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#475569"}, "bar": {"color": "#f8fafc", "thickness": 0.25},
               "bgcolor": "#0b101b", "borderwidth": 0,
               "steps": [{"range": [0, thr * 100], "color": "#064e3b"}, {"range": [thr * 100, 100], "color": "#7f1d1d"}],
               "threshold": {"line": {"color": ORANGE, "width": 4}, "thickness": 0.85, "value": thr * 100}}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig

# ======================= SIDEBAR =======================
with st.sidebar:
    st.markdown("## 🛡️ FraudShield")
    st.caption("Deep Learning · Détection de fraude bancaire")
    st.markdown("---")
    st.markdown("### ⚙️ Paramètres")
    threshold = st.slider("Seuil de décision", 0.05, 0.99, float(min(default_thr, 0.99)), 0.01)
    st.caption("Au-dessus du seuil → **fraude bloquée**. Entre 50 % du seuil et le seuil → **zone grise** (à vérifier).")
    st.markdown("---")
    st.caption("Modèle : ANN (Keras) entraîné avec SMOTE sur *Credit Card Fraud Detection*.")

# ======================= HEADER =======================
st.markdown("""
<div class="topbar"><div style="display:flex;align-items:center"><div class="logo">🛡️</div>
<div class="ttl"><h1>Fraud Analytics</h1><p>Détection des transactions frauduleuses & performance du modèle</p></div></div>
<div class="pill">● Modèle actif</div></div>
""", unsafe_allow_html=True)

tab_dash, tab_tx, tab_about = st.tabs(["📊  Dashboard", "🔍  Transaction unique", "ℹ️  À propos"])

# ======================= DASHBOARD =======================
with tab_dash:
    c_up, c_btn = st.columns([3, 1])
    up = c_up.file_uploader("Importer un CSV (Time, V1…V28, Amount, [Class])", type="csv", label_visibility="collapsed")
    use_local = False
    if os.path.exists("creditcard.csv"):
        c_btn.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        use_local = c_btn.button("📁 Charger creditcard.csv", width="stretch")

    def score(name, data):
        miss = [c for c in FEATURES if c not in data.columns]
        if miss:
            st.error(f"Colonnes manquantes : {miss}")
            return
        with st.spinner("Analyse en cours..."):
            st.session_state["scored"] = (name, data, predict(data))

    if up is not None and st.session_state.get("src") != f"{up.name}{up.size}":
        st.session_state["src"] = f"{up.name}{up.size}"
        score(up.name, pd.read_csv(up))
    elif use_local:
        st.session_state["src"] = "local"
        score("creditcard.csv", pd.read_csv("creditcard.csv"))

    if "scored" not in st.session_state:
        st.markdown("""<div style="text-align:center;padding:80px 10px;background:#0f1420;border:1px dashed #2a3547;border-radius:18px;margin-top:10px">
        <div style="font-size:3rem">📊</div><div class="st-title">Aucune donnée analysée</div>
        <div class="st-sub">Importez un fichier CSV (ou chargez creditcard.csv) pour afficher le dashboard.</div></div>""",
                    unsafe_allow_html=True)
    else:
        name, data, proba = st.session_state["scored"]
        n = len(data)
        pred = proba >= threshold
        grey = (proba >= threshold * 0.5) & ~pred
        amt = data["Amount"].values
        has_y = "Class" in data.columns
        y = data["Class"].astype(int).values if has_y else None

        # ---- KPI ----
        n_f = int(pred.sum())
        if has_y:
            rec = recall_score(y, pred, zero_division=0)
            k3 = kpi("Taux de détection (recall)", f"{rec:.1%}", GREEN, f"{int(((y==1)&pred).sum())} / {int(y.sum())} fraudes réelles", "✔")
        else:
            k3 = kpi("Taux de fraude", f"{n_f / n:.2%}", GREEN, "part des transactions bloquées", "✔")
        cols = st.columns(5)
        items = [
            kpi("Montant bloqué", f"€{amt[pred].sum():,.0f}", RED, "somme des transactions bloquées", "🛡", hot=True),
            kpi("Fraudes bloquées", f"{n_f:,}", ORANGE, f"sur {n:,} transactions", "✋"),
            k3,
            kpi("Montant moyen bloqué", f"€{(amt[pred].mean() if n_f else 0):,.0f}", CYAN, "par transaction frauduleuse", "⚡"),
            kpi("Zone grise", f"{int(grey.sum()):,}", PURPLE, "à vérifier manuellement", "🕒"),
        ]
        for c, h in zip(cols, items):
            c.markdown(h, unsafe_allow_html=True)
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        # ---- Timeline + heures à risque ----
        hrs = (data["Time"].values // 3600).astype(int)
        lo, hi = int(hrs.min()), int(hrs.max())
        idx = range(lo, hi + 1)
        b_series = pd.Series(pred.astype(int)).groupby(hrs).sum().reindex(idx, fill_value=0)
        g_series = pd.Series(grey.astype(int)).groupby(hrs).sum().reindex(idx, fill_value=0)

        left, right = st.columns([2.1, 1], gap="medium")
        with left:
            with st.container(border=True):
                st.markdown('<div class="st-title">Chronologie des détections</div>'
                            '<div class="st-sub">Fraudes bloquées vs zone grise, par heure depuis le début du fichier</div>',
                            unsafe_allow_html=True)
                f = go.Figure()
                f.add_trace(go.Scatter(x=list(idx), y=b_series.values, name="Bloquées", mode="lines", line=dict(color=RED, width=3, shape="spline"),
                                       fill="tozeroy", fillcolor="rgba(255,77,109,.14)"))
                f.add_trace(go.Scatter(x=list(idx), y=g_series.values, name="Zone grise", mode="lines", line=dict(color=ORANGE, width=3, shape="spline"),
                                       fill="tozeroy", fillcolor="rgba(251,191,36,.10)"))
                f.update_xaxes(title="Heure")
                st.plotly_chart(dark_fig(f, 330), width="stretch", config={"displayModeBar": False})
        with right:
            with st.container(border=True):
                st.markdown('<div class="st-title">Heures les plus à risque</div>'
                            '<div class="st-sub">Part de transactions bloquées par heure (cycle 24 h)</div>', unsafe_allow_html=True)
                h24 = pd.DataFrame({"h": hrs % 24, "p": pred.astype(int)}).groupby("h")["p"].agg(["mean", "sum", "count"])
                h24 = h24[h24["count"] >= 20].sort_values("mean", ascending=False).head(4)
                html = ""
                for i, (h, r) in enumerate(h24.iterrows()):
                    html += risk_row(f"{int(h):02d}h – {int(h)+1:02d}h", f"{int(r['sum'])} bloquées / {int(r['count']):,} transactions",
                                     f"{r['mean']:.2%}", RED if i < 2 else ORANGE, hot=i < 2)
                st.markdown(html or '<div class="st-sub">Pas assez de données.</div>', unsafe_allow_html=True)

        # ---- Bas : tranches de montant | santé modèle | derniers blocages ----
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns([1.25, 1.05, .8], gap="medium")
        with b1:
            with st.container(border=True):
                st.markdown('<div class="st-title">Fraudes bloquées par tranche de montant</div>', unsafe_allow_html=True)
                bins = [-0.01, 10, 50, 100, 500, np.inf]
                labs = ["< €10", "€10 – 50", "€50 – 100", "€100 – 500", "> €500"]
                cats = pd.cut(amt, bins=bins, labels=labs)
                sums = pd.Series(np.where(pred, amt, 0.0)).groupby(cats, observed=False).sum()
                cnts = pd.Series(pred.astype(int)).groupby(cats, observed=False).sum()
                mx = max(sums.max(), 1)
                cl = [RED, ORANGE, PURPLE, CYAN, GREEN]
                ic = ["💳", "🛒", "👤", "🏦", "💎"]
                html = "".join(bar_row(ic[i], f"{l} <span style='color:#8b95a7;font-size:.8rem'>({int(cnts[l])})</span>",
                                       f"€{sums[l]:,.0f}", sums[l] / mx, cl[i]) for i, l in enumerate(labs))
                st.markdown(html, unsafe_allow_html=True)
        with b2:
            with st.container(border=True):
                head = '<div style="display:flex;justify-content:space-between;align-items:center"><div class="st-title">Santé du modèle</div>'
                if has_y and y.sum() > 0 and y.sum() < n:
                    p_, r_ = precision_score(y, pred, zero_division=0), recall_score(y, pred, zero_division=0)
                    f_, a_ = f1_score(y, pred, zero_division=0), roc_auc_score(y, proba)
                    st.markdown(head + '<span class="badge-ok">calculé sur le fichier</span></div>', unsafe_allow_html=True)
                    box = lambda v, l, c: f'<div class="mh"><div class="v" style="color:{c}">{v}</div><div class="l">{l}</div></div>'
                    m1, m2 = st.columns(2)
                    m1.markdown(box(f"{p_:.1%}", "Precision", GREEN), unsafe_allow_html=True)
                    m2.markdown(box(f"{r_:.1%}", "Recall", CYAN), unsafe_allow_html=True)
                    m3, m4 = st.columns(2)
                    m3.markdown("<div style='height:8px'></div>" + box(f"{f_:.1%}", "F1-score", PURPLE), unsafe_allow_html=True)
                    m4.markdown("<div style='height:8px'></div>" + box(f"{a_:.3f}", "AUC-ROC", ORANGE), unsafe_allow_html=True)
                else:
                    st.markdown(head + '</div>', unsafe_allow_html=True)
                    st.markdown('<div class="st-sub" style="margin-top:14px">Ajoutez la colonne <code>Class</code> au CSV '
                                'pour afficher Precision, Recall, F1 et AUC-ROC.</div>', unsafe_allow_html=True)
        with b3:
            with st.container(border=True):
                st.markdown('<div class="st-title">Derniers blocages</div>', unsafe_allow_html=True)
                top = pd.DataFrame({"i": np.arange(n), "p": proba, "a": amt})[pred].sort_values("p", ascending=False).head(5)
                html = "".join(f'<div class="tx"><div><span class="dot"></span><span class="id">TXN-{int(r.i):06d}</span></div>'
                               f'<div class="am">€{r.a:,.0f}</div></div>' for r in top.itertuples())
                st.markdown(html or '<div class="st-sub">Aucune fraude bloquée.</div>', unsafe_allow_html=True)

        with st.expander("📋 Voir / télécharger les résultats détaillés"):
            res = data.copy()
            res["Probabilité de fraude"] = proba
            res["Décision"] = np.where(pred, "🚨 Fraude", np.where(grey, "🕒 Zone grise", "✅ Normale"))
            st.dataframe(res.sort_values("Probabilité de fraude", ascending=False).head(500), width="stretch", hide_index=True)
            st.download_button("⬇️ Télécharger (CSV)", res.to_csv(index=False).encode(), "resultats_fraude.csv", "text/csv")

# ======================= TRANSACTION UNIQUE =======================
with tab_tx:
    if "vals" not in st.session_state:
        st.session_state.vals = {f: 0.0 for f in FEATURES}
        st.session_state.vals["Amount"] = 100.0
        st.session_state.ver = 0
    l, r = st.columns([1.1, 1], gap="large")
    with l:
        with st.container(border=True):
            st.markdown('<div class="st-title">Données de la transaction</div>'
                        '<div class="st-sub">Chargez un exemple ou saisissez vos valeurs.</div>', unsafe_allow_html=True)
            if examples:
                e1, e2 = st.columns(2)
                if e1.button("✅ Exemple normal", width="stretch"):
                    st.session_state.vals = dict(examples["normal"]); st.session_state.ver += 1; st.rerun()
                if e2.button("🚨 Exemple frauduleux", width="stretch"):
                    st.session_state.vals = dict(examples["fraud"]); st.session_state.ver += 1; st.rerun()
            v = st.session_state.ver
            c1, c2 = st.columns(2)
            t_val = c1.number_input("⏱️ Time (secondes)", value=float(st.session_state.vals["Time"]), key=f"t{v}")
            a_val = c2.number_input("💶 Montant", value=float(st.session_state.vals["Amount"]), min_value=0.0, key=f"a{v}")
            with st.expander("🔧 Composantes PCA (V1 à V28)"):
                cc = st.columns(4)
                vs = {f"V{i}": cc[(i - 1) % 4].number_input(f"V{i}", value=float(st.session_state.vals[f"V{i}"]),
                                                          format="%.4f", key=f"v{i}_{v}") for i in range(1, 29)}
            go_btn = st.button("🔎 Analyser la transaction", type="primary", width="stretch")
    with r:
        with st.container(border=True):
            if go_btn:
                p = float(predict(pd.DataFrame([{"Time": t_val, **vs, "Amount": a_val}]))[0])
                bad = p >= threshold
                st.markdown(f'<div class="result {"bad" if bad else "ok"}"><div class="tag">'
                            f'{"🚨 FRAUDE SUSPECTE" if bad else "✅ TRANSACTION NORMALE"}</div>'
                            f'<div class="sub">Probabilité de fraude : {p:.2%} · Seuil : {threshold:.2f}</div></div>',
                            unsafe_allow_html=True)
                st.plotly_chart(gauge(p, threshold), width="stretch", config={"displayModeBar": False})
                st.caption("vert = zone normale · rouge = zone fraude · trait orange = seuil")
            else:
                st.markdown('<div style="text-align:center;padding:70px 10px"><div style="font-size:3.2rem">🛡️</div>'
                            '<div class="st-title">En attente d\'analyse</div>'
                            '<div class="st-sub">Choisissez un exemple puis cliquez sur Analyser.</div></div>', unsafe_allow_html=True)

# ======================= À PROPOS =======================
with tab_about:
    with st.container(border=True):
        st.markdown('<div class="st-title">Pipeline du projet</div>', unsafe_allow_html=True)
        steps = [("Données", "Dataset Credit Card Fraud (transactions européennes, V1–V28 issues d'une PCA)."),
                 ("Prétraitement", "Séparation train / validation / test, standardisation (StandardScaler)."),
                 ("Déséquilibre", "Les fraudes sont très rares : rééquilibrage avec SMOTE sur l'entraînement."),
                 ("Modèles", "Régression logistique, Random Forest et réseau de neurones (ANN)."),
                 ("Seuil", "Choix du seuil de décision qui maximise le F1-score sur la validation."),
                 ("Déploiement", "Application Streamlit : dashboard d'analyse CSV et analyse d'une transaction.")]
        st.markdown("".join(f'<div class="step"><div class="n">{i}</div><div><b>{t}</b><br><span>{d}</span></div></div>'
                            for i, (t, d) in enumerate(steps, 1)), unsafe_allow_html=True)
