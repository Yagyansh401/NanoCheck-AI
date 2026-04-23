import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from PIL import Image
import os
import tensorflow.lite as tflite
import time
from datetime import datetime

st.set_page_config(
    page_title="NanoCheck AI | PCB QA",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Kill ALL Streamlit default padding/chrome
st.markdown("""
<style>
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
.stDeployButton { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stAppViewBlockContainer"] { padding: 0 !important; }
[data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: 100% !important; }
.appview-container .main .block-container {
    padding-top: 0 !important; padding-left: 0 !important;
    padding-right: 0 !important; padding-bottom: 0 !important;
    max-width: 100% !important;
}
.stApp { margin: 0 !important; }
section.main > div { padding-top: 0 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@400;600;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');

:root {
  --bg: #04060d;
  --surface: #070b14;
  --card: #090e1a;
  --card2: #0b1220;
  --glass: rgba(255,255,255,0.04);
  --glass-border: rgba(255,255,255,0.08);
  --border: #0f1e35;
  --border2: #162840;
  --accent: #00e5ff;
  --accent2: #00ff88;
  --accent3: #7c3aed;
  --danger: #ff2d55;
  --warn: #ffcc00;
  --orange: #ff6b35;
  --text: #d4e8f8;
  --muted: #3d6080;
  --dim: #1e3a55;
  --mono: 'Share Tech Mono', monospace;
  --display: 'Orbitron', monospace;
  --body: 'Rajdhani', sans-serif;
}

* { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--body) !important;
}
[data-testid="stAppViewContainer"] > .main { background-color: var(--bg) !important; padding: 0 !important; }
[data-testid="stHeader"] { display: none !important; height: 0 !important; }
[data-testid="block-container"] { padding: 0 !important; max-width: 100% !important; }
.main .block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"]:first-child { padding-top: 0 !important; }
div[class*="css"] > section > div { padding-top: 0 !important; }
[data-testid="stRadio"] > div { gap: 0 !important; }
[data-testid="stRadio"] label {
  font-family: var(--mono) !important; font-size: 10px !important;
  letter-spacing: .12em !important; color: var(--muted) !important;
  padding: 10px 20px !important; border: 1px solid var(--border2) !important;
  background: var(--card) !important; cursor: pointer !important;
  transition: all .2s !important;
}
[data-testid="stRadio"] label:hover { color: var(--accent) !important; border-color: var(--accent) !important; }
[data-testid="stRadio"] label[data-baseweb] { border-radius: 0 !important; }
[data-testid="stFileUploader"] section {
  background: rgba(0,229,255,0.02) !important;
  border: 1.5px dashed var(--border2) !important;
  border-radius: 10px !important; transition: border-color .2s !important;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--accent) !important; }
[data-testid="stFileUploader"] label { color: var(--muted) !important; font-family: var(--mono) !important; font-size: 10px !important; }
.stMetric { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; padding: 12px 14px !important; }
.stMetric label { font-family: var(--mono) !important; font-size: 8px !important; color: var(--muted) !important; letter-spacing: .15em !important; }
[data-testid="stMetricValue"] { font-family: var(--display) !important; font-size: 20px !important; color: var(--accent) !important; }
[data-testid="stMetricDelta"] { font-family: var(--mono) !important; font-size: 9px !important; }
button[kind="secondary"] {
  background: transparent !important; border: 1px solid var(--border2) !important;
  color: var(--muted) !important; font-family: var(--mono) !important;
  font-size: 9px !important; letter-spacing: .1em !important;
  border-radius: 4px !important; padding: 6px 14px !important;
  transition: all .2s !important;
}
button[kind="secondary"]:hover { border-color: var(--danger) !important; color: var(--danger) !important; }
[data-testid="stExpander"] { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; }
[data-testid="stExpander"] summary { font-family: var(--mono) !important; font-size: 9px !important; color: var(--muted) !important; letter-spacing: .1em !important; }

/* ── Animated grid background ── */
body::before {
  content: ''; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(0,229,255,0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,229,255,0.025) 1px, transparent 1px);
  background-size: 50px 50px;
  animation: gridPulse 8s ease-in-out infinite;
}
@keyframes gridPulse { 0%,100%{opacity:.6} 50%{opacity:1} }

/* ── Scanline CRT effect ── */
body::after {
  content: ''; position: fixed; inset: 0; pointer-events: none; z-index: 9999;
  background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px);
}

/* ── Radial glow behind hero ── */
.hero-glow {
  position: absolute; top: -60px; left: 50%; transform: translateX(-50%);
  width: 600px; height: 300px; pointer-events: none;
  background: radial-gradient(ellipse, rgba(0,229,255,0.06) 0%, transparent 70%);
}

/* ── Topbar ── */
.topbar {
  position: relative; z-index: 100;
  background: linear-gradient(90deg, #04060d 0%, #07101e 50%, #04060d 100%);
  border-bottom: 1px solid var(--border2);
  padding: 0 2rem; display: flex; align-items: center; gap: 16px; height: 64px;
}
.topbar-glow {
  position: absolute; bottom: -1px; left: 0; right: 0; height: 1px;
  background: linear-gradient(90deg, transparent 0%, var(--accent) 30%, rgba(0,229,255,0.3) 60%, transparent 100%);
  opacity: .5;
}
.logo-wrap { display: flex; align-items: center; gap: 12px; }
.logo-hex {
  width: 36px; height: 36px;
  background: linear-gradient(135deg, rgba(0,229,255,0.15), rgba(0,229,255,0.05));
  border: 1px solid rgba(0,229,255,0.3); border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 18px; color: var(--accent);
  box-shadow: 0 0 20px rgba(0,229,255,0.15);
  animation: logoPulse 3s ease-in-out infinite;
}
@keyframes logoPulse { 0%,100%{box-shadow:0 0 20px rgba(0,229,255,.15)} 50%{box-shadow:0 0 35px rgba(0,229,255,.3)} }
.logo-text { font-family: var(--display); font-weight: 900; font-size: 13px; letter-spacing: .2em; color: var(--accent); }
.logo-sub { font-family: var(--mono); font-size: 8px; color: var(--muted); letter-spacing: .1em; margin-top: 2px; }
.topbar-center { flex: 1; display: flex; justify-content: center; gap: 32px; }
.top-stat { text-align: center; }
.top-stat-val { font-family: var(--display); font-size: 14px; color: #fff; letter-spacing: .05em; }
.top-stat-val.green { color: var(--accent2); }
.top-stat-val.red { color: var(--danger); }
.top-stat-val.blue { color: var(--accent); }
.top-stat-label { font-family: var(--mono); font-size: 7px; color: var(--muted); letter-spacing: .15em; margin-top: 2px; }
.topbar-right { display: flex; align-items: center; gap: 12px; }
.status-pill {
  display: flex; align-items: center; gap: 6px;
  background: rgba(0,255,136,0.06); border: 1px solid rgba(0,255,136,0.2);
  border-radius: 20px; padding: 5px 14px;
}
.pulse { width: 6px; height: 6px; border-radius: 50%; background: var(--accent2); animation: pulseDot 2s infinite; }
@keyframes pulseDot { 0%,100%{box-shadow:0 0 0 0 rgba(0,255,136,.6)} 50%{box-shadow:0 0 0 5px rgba(0,255,136,0)} }
.pill-text { font-family: var(--mono); font-size: 8px; color: var(--accent2); letter-spacing: .1em; }

/* ── Hero ── */
.hero {
  position: relative; z-index: 10; overflow: hidden;
  padding: 1.8rem 2.5rem 1.4rem;
  border-bottom: 1px solid var(--border);
  background: linear-gradient(180deg, rgba(0,229,255,0.02) 0%, transparent 100%);
}
.hero-tag {
  font-family: var(--mono); font-size: 9px; color: var(--accent);
  letter-spacing: .25em; text-transform: uppercase; margin-bottom: 8px;
  display: flex; align-items: center; gap: 10px;
}
.hero-tag::before { content: ''; width: 20px; height: 1px; background: var(--accent); }
.hero-title {
  font-family: var(--display); font-size: 30px; font-weight: 900;
  color: #fff; margin-bottom: 4px; letter-spacing: .04em; line-height: 1.1;
}
.hero-title .hl { color: var(--accent); text-shadow: 0 0 40px rgba(0,229,255,0.35); }
.hero-meta { font-family: var(--mono); font-size: 9px; color: var(--muted); letter-spacing: .08em; }
.hero-corner {
  position: absolute; top: 12px; right: 12px;
  font-family: var(--mono); font-size: 8px; color: var(--dim); letter-spacing: .1em;
}
.hero-line {
  position: absolute; bottom: 0; left: 2.5rem; width: 200px; height: 2px;
  background: linear-gradient(90deg, var(--accent), transparent);
}

/* ── Section label ── */
.sec-label {
  font-family: var(--mono); font-size: 7px; color: var(--muted);
  letter-spacing: .2em; text-transform: uppercase;
  display: flex; align-items: center; gap: 8px; margin-bottom: 10px;
}
.sec-label::after { content: ''; flex: 1; height: 1px; background: linear-gradient(90deg, var(--border), transparent); }

/* ── Status cards ── */
.status-card {
  background: var(--glass); backdrop-filter: blur(8px);
  border: 1px solid var(--glass-border);
  border-radius: 8px; padding: 10px 14px; margin-bottom: 8px;
  display: flex; align-items: center; gap: 10px;
  transition: all .25s; position: relative; overflow: hidden;
}
.status-card::before {
  content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
}
.status-card.ok::before { background: linear-gradient(180deg, var(--accent2), rgba(0,255,136,0.3)); }
.status-card.warn::before { background: var(--warn); }
.status-card.err::before { background: var(--danger); }
.status-card:hover { border-color: rgba(0,229,255,0.2); transform: translateX(2px); }
.sc-title { font-family: var(--mono); font-size: 10px; color: var(--text); }
.sc-sub { font-family: var(--mono); font-size: 8px; color: var(--muted); margin-top: 2px; letter-spacing: .04em; }

/* ── Param block ── */
.param-block {
  background: var(--glass); border: 1px solid var(--glass-border);
  border-radius: 8px; padding: 12px 14px;
  font-family: var(--mono); font-size: 9px; line-height: 2.2;
}
.pk { color: var(--accent); margin-right: 8px; }
.pv { color: var(--text); }

/* ── Main panel — 3D glassmorphism ── */
.panel {
  background: linear-gradient(135deg, rgba(255,255,255,0.04) 0%, rgba(255,255,255,0.01) 100%);
  backdrop-filter: blur(20px);
  border: 1px solid var(--glass-border);
  border-radius: 16px; overflow: hidden;
  box-shadow:
    0 0 0 1px rgba(255,255,255,0.03) inset,
    0 20px 60px rgba(0,0,0,0.5),
    0 0 80px rgba(0,229,255,0.04);
}
.panel-hdr {
  background: rgba(255,255,255,0.03);
  border-bottom: 1px solid var(--glass-border);
  padding: 12px 18px; display: flex; align-items: center; gap: 10px;
}
.panel-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); animation: pulseDot 2s infinite; }
.panel-title { font-family: var(--display); font-size: 9px; color: var(--text); letter-spacing: .15em; }
.panel-badge {
  font-family: var(--mono); font-size: 7px;
  background: rgba(0,229,255,0.07); color: var(--accent);
  border: 1px solid rgba(0,229,255,0.18); border-radius: 3px;
  padding: 2px 9px; margin-left: auto; letter-spacing: .1em;
}

/* ── 3-tier verdict cards ── */
.verdict-wrap { position: relative; border-radius: 12px; overflow: hidden; margin-bottom: 16px; }
.verdict-pass {
  background: linear-gradient(135deg, rgba(0,255,136,0.08), rgba(0,229,255,0.05));
  border: 1px solid rgba(0,255,136,0.25);
  box-shadow: 0 0 40px rgba(0,255,136,0.08), 0 0 0 1px rgba(0,255,136,0.05) inset;
}
.verdict-review {
  background: linear-gradient(135deg, rgba(255,204,0,0.08), rgba(255,107,53,0.05));
  border: 1px solid rgba(255,204,0,0.25);
  box-shadow: 0 0 40px rgba(255,204,0,0.08);
}
.verdict-reject {
  background: linear-gradient(135deg, rgba(255,45,85,0.1), rgba(255,107,53,0.06));
  border: 1px solid rgba(255,45,85,0.3);
  box-shadow: 0 0 40px rgba(255,45,85,0.1);
  animation: rejectPulse 2s ease-in-out infinite;
}
@keyframes rejectPulse { 0%,100%{box-shadow:0 0 40px rgba(255,45,85,.1)} 50%{box-shadow:0 0 60px rgba(255,45,85,.2)} }

.verdict-inner { padding: 20px 24px; display: flex; align-items: center; gap: 20px; }
.verdict-icon-wrap {
  width: 64px; height: 64px; border-radius: 50%; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-family: var(--display); font-size: 10px; font-weight: 700;
  letter-spacing: .05em; position: relative;
}
.verdict-icon-wrap::before {
  content: ''; position: absolute; inset: -4px; border-radius: 50%;
  border: 1px solid currentColor; opacity: .2;
}
.verdict-icon-wrap::after {
  content: ''; position: absolute; inset: -8px; border-radius: 50%;
  border: 1px solid currentColor; opacity: .1;
}
.vi-pass { background: rgba(0,255,136,0.12); color: var(--accent2); box-shadow: 0 0 30px rgba(0,255,136,0.2); }
.vi-review { background: rgba(255,204,0,0.12); color: var(--warn); box-shadow: 0 0 30px rgba(255,204,0,0.2); }
.vi-reject { background: rgba(255,45,85,0.12); color: var(--danger); box-shadow: 0 0 30px rgba(255,45,85,0.2); }
.verdict-text { flex: 1; }
.verdict-tier { font-family: var(--mono); font-size: 8px; letter-spacing: .2em; margin-bottom: 4px; opacity: .7; }
.verdict-label { font-family: var(--display); font-size: 15px; font-weight: 700; letter-spacing: .08em; margin-bottom: 6px; }
.verdict-action { font-family: var(--mono); font-size: 9px; color: var(--muted); line-height: 1.6; }
.verdict-conf { font-family: var(--display); font-size: 28px; font-weight: 900; text-align: right; flex-shrink: 0; }
.verdict-conf-label { font-family: var(--mono); font-size: 7px; color: var(--muted); letter-spacing: .12em; text-align: right; margin-top: 2px; }

/* ── Confidence bars ── */
.cbar-wrap { margin-bottom: 10px; }
.cbar-top { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 9px; margin-bottom: 5px; }
.cbar-label { color: var(--muted); }
.cbar-val { font-weight: 700; }
.cbar-track { background: var(--border); border-radius: 3px; height: 5px; overflow: hidden; position: relative; }
.cbar-fill { height: 100%; border-radius: 3px; transition: width .6s cubic-bezier(.4,0,.2,1); }

/* ── Threshold indicator ── */
.threshold-row {
  display: flex; align-items: center; gap: 10px; margin-bottom: 14px;
  background: rgba(255,255,255,0.02); border: 1px solid var(--border);
  border-radius: 6px; padding: 8px 12px;
}
.th-label { font-family: var(--mono); font-size: 8px; color: var(--muted); letter-spacing: .1em; flex: 1; }
.th-val { font-family: var(--display); font-size: 10px; }

/* ── History table ── */
.htable { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 9px; }
.htable th { color: var(--muted); text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); letter-spacing: .12em; font-weight: 400; }
.htable td { padding: 7px 10px; border-bottom: 1px solid rgba(15,30,53,0.5); }
.htable tr:hover td { background: rgba(0,229,255,0.02); }
.badge { display: inline-block; border-radius: 3px; padding: 2px 9px; font-size: 8px; letter-spacing: .08em; font-weight: 700; }
.b-pass { background: rgba(0,255,136,.08); color: var(--accent2); border: 1px solid rgba(0,255,136,.2); }
.b-review { background: rgba(255,204,0,.08); color: var(--warn); border: 1px solid rgba(255,204,0,.2); }
.b-reject { background: rgba(255,45,85,.08); color: var(--danger); border: 1px solid rgba(255,45,85,.2); }

/* ── Log lines ── */
.log-line { font-family: var(--mono); font-size: 8px; padding: 4px 0; border-bottom: 1px solid rgba(15,30,53,0.5); display: flex; gap: 8px; }
.lt { color: var(--dim); }
.lk { }
.lk-ok { color: var(--accent2); }
.lk-info { color: var(--accent); }
.lk-warn { color: var(--warn); }
.lk-err { color: var(--danger); }
.lm { color: var(--muted); }

/* ── Footer ── */
.footer {
  position: relative; z-index: 10;
  background: var(--surface); border-top: 1px solid var(--border);
  padding: 9px 2.5rem; display: flex; align-items: center; gap: 16px;
  font-family: var(--mono); font-size: 7px; color: var(--dim);
}
.footer-sep { color: var(--border2); }
.f-accent { color: var(--muted); }

/* ── Utility ── */
.fadein { animation: fadeUp .35s ease forwards; }
@keyframes fadeUp { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:translateY(0)} }

/* ── 3D Upload zone corners ── */
.upload-zone { position: relative; }
.corner { position: absolute; width: 14px; height: 14px; }
.corner-tl { top: 8px; left: 8px; border-top: 2px solid var(--accent); border-left: 2px solid var(--accent); }
.corner-tr { top: 8px; right: 8px; border-top: 2px solid var(--accent); border-right: 2px solid var(--accent); }
.corner-bl { bottom: 8px; left: 8px; border-bottom: 2px solid var(--accent); border-left: 2px solid var(--accent); }
.corner-br { bottom: 8px; right: 8px; border-bottom: 2px solid var(--accent); border-right: 2px solid var(--accent); }

/* ── Severity meter ── */
.severity-track {
  width: 100%; height: 8px; border-radius: 4px; overflow: hidden;
  background: linear-gradient(90deg, var(--accent2) 0%, var(--warn) 50%, var(--danger) 100%);
  position: relative; margin: 8px 0 4px;
}
.severity-needle {
  position: absolute; top: -4px; width: 3px; height: 16px;
  background: white; border-radius: 2px;
  box-shadow: 0 0 8px rgba(255,255,255,0.8);
  transition: left .6s cubic-bezier(.4,0,.2,1);
}
</style>
""", unsafe_allow_html=True)

# ── Session State ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "total_scans" not in st.session_state:
    st.session_state.total_scans = 0
if "total_reject" not in st.session_state:
    st.session_state.total_reject = 0
if "total_review" not in st.session_state:
    st.session_state.total_review = 0

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_PATH  = "tm_model/model.tflite"
LABELS_PATH = "tm_model/labels.txt"
YOUR_TM_URL = "https://teachablemachine.withgoogle.com/models/mRdeAbzID/"

# ── Confidence thresholds ──────────────────────────────────────────────────────
THRESH_REJECT = 0.88   # defect conf > 88% → CRITICAL REJECT
THRESH_REVIEW = 0.55   # defect conf 55-88% → MANUAL REVIEW
# else → PASS

@st.cache_resource
def load_model_and_labels():
    if not os.path.exists(MODEL_PATH):
        return None, None, "model.tflite not found in tm_model/"
    if not os.path.exists(LABELS_PATH):
        return None, None, "labels.txt not found in tm_model/"
    try:
        interp = tflite.Interpreter(model_path=MODEL_PATH)
        interp.allocate_tensors()
        with open(LABELS_PATH, "r") as f:
            labels = [l.strip().split(" ", 1)[-1] for l in f if l.strip()]
        return interp, labels, None
    except Exception as e:
        return None, None, str(e)

def predict_image(interp, labels, pil_image):
    inp  = interp.get_input_details()
    out  = interp.get_output_details()
    img  = pil_image.convert("RGB").resize((224, 224))
    arr  = (np.array(img, dtype=np.float32) / 127.5) - 1.0
    arr  = np.expand_dims(arr, 0)
    interp.set_tensor(inp[0]['index'], arr)
    interp.invoke()
    preds = interp.get_tensor(out[0]['index'])[0]
    return [(labels[i], float(preds[i])) for i in range(len(labels))]

def get_verdict(results):
    defect_conf = 0.0
    for lbl, conf in results:
        if "defect" in lbl.lower():
            defect_conf = conf
            break
    if defect_conf >= THRESH_REJECT:
        return "REJECT", defect_conf
    elif defect_conf >= THRESH_REVIEW:
        return "REVIEW", defect_conf
    else:
        healthy_conf = 1.0 - defect_conf
        return "PASS", healthy_conf

model, labels, load_error = load_model_and_labels()

# ── Stats ──────────────────────────────────────────────────────────────────────
total   = st.session_state.total_scans
rejects = st.session_state.total_reject
reviews = st.session_state.total_review
passes  = total - rejects - reviews
yield_r = round((passes / total * 100), 1) if total > 0 else 100.0
now_str = datetime.now().strftime("%H:%M:%S")

# ── TOPBAR ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="topbar">
  <div class="logo-wrap">
    <div class="logo-hex">⬡</div>
    <div>
      <div class="logo-text">NANOCHECK AI</div>
      <div class="logo-sub">INDUSTRIAL QA PLATFORM · v3.0</div>
    </div>
  </div>
  <div class="topbar-center">
    <div class="top-stat">
      <div class="top-stat-val blue">{total}</div>
      <div class="top-stat-label">TOTAL SCANS</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-val green">{passes}</div>
      <div class="top-stat-label">PASSED</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-val" style="color:var(--warn);">{reviews}</div>
      <div class="top-stat-label">REVIEW</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-val red">{rejects}</div>
      <div class="top-stat-label">REJECTED</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-val green">{yield_r}%</div>
      <div class="top-stat-label">YIELD RATE</div>
    </div>
  </div>
  <div class="topbar-right">
    <div class="status-pill">
      <span class="pulse"></span>
      <span class="pill-text">ONLINE · {now_str}</span>
    </div>
  </div>
  <div class="topbar-glow"></div>
</div>
""", unsafe_allow_html=True)

# ── HERO ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-glow"></div>
  <div class="hero-tag">unit 04 · mobilenetv2-edge · 3-tier risk classification</div>
  <div class="hero-title">PCB Defect <span class="hl">Detection</span> System</div>
  <div class="hero-meta">CLASSES: HEALTHY · DEFECT &nbsp;·&nbsp; TIERS: PASS / REVIEW / REJECT &nbsp;·&nbsp; INPUT: 224×224 RGB &nbsp;·&nbsp; NORM: ÷127.5−1</div>
  <div class="hero-corner">SYS_ID: NCK-04-2026</div>
  <div class="hero-line"></div>
</div>
""", unsafe_allow_html=True)

# ── LAYOUT ─────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 2.8], gap="small")

with col_left:
    st.markdown('<div style="padding:1.2rem 1rem;position:relative;z-index:10;">', unsafe_allow_html=True)

    st.markdown('<div class="sec-label">System Status</div>', unsafe_allow_html=True)
    engine_ok = model is not None
    for cls, title, sub in [
        ("ok" if engine_ok else "err", "AI Engine", "READY · TFLite Runtime" if engine_ok else "MODEL NOT LOADED"),
        ("ok", "Backend",     "Python 3 · TFLite"),
        ("ok", "Camera",      "WebRTC · JS Bridge"),
        ("ok", "Risk Engine", "3-Tier Threshold Active"),
    ]:
        st.markdown(f"""
        <div class="status-card {cls}">
          <div>
            <div class="sc-title">{title}</div>
            <div class="sc-sub">{sub}</div>
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<br><div class="sec-label">Threshold Config</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="param-block">
      <div><span class="pk">REJECT  </span><span class="pv" style="color:var(--danger);">defect &gt; {int(THRESH_REJECT*100)}%</span></div>
      <div><span class="pk">REVIEW  </span><span class="pv" style="color:var(--warn);">defect {int(THRESH_REVIEW*100)}–{int(THRESH_REJECT*100)}%</span></div>
      <div><span class="pk">PASS    </span><span class="pv" style="color:var(--accent2);">defect &lt; {int(THRESH_REVIEW*100)}%</span></div>
      <div><span class="pk">MODEL   </span><span class="pv">model.tflite</span></div>
      <div><span class="pk">INPUT   </span><span class="pv">224×224×3</span></div>
      <div><span class="pk">DTYPE   </span><span class="pv">Float32</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<br><div class="sec-label">Session Metrics</div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric("Scanned", total)
    m2.metric("Yield", f"{yield_r}%")
    m3, m4 = st.columns(2)
    m3.metric("Rejected", rejects)
    m4.metric("Review", reviews)

    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div style="padding:1.2rem 1.5rem 1.2rem 0.5rem;position:relative;z-index:10;">', unsafe_allow_html=True)

    tab = st.radio("Mode", ["⬆  Upload Image", "📷  Live Camera"], horizontal=True, label_visibility="collapsed")

    st.markdown('<div class="panel" style="margin-top:10px;">', unsafe_allow_html=True)
    mode_badge = "UPLOAD · TFLITE · 3-TIER" if "Upload" in tab else "LIVE · TM.JS · REAL-TIME"
    st.markdown(f"""
    <div class="panel-hdr">
      <span class="panel-dot"></span>
      <span class="panel-title">INSPECTION INTERFACE</span>
      <span class="panel-badge">{mode_badge}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="padding:20px 24px;">', unsafe_allow_html=True)

    # ── UPLOAD TAB ─────────────────────────────────────────────────────────────
    if "Upload" in tab:
        if load_error:
            st.error(f"⚠️ {load_error}")
            st.markdown("""
            **Setup:** Export from Teachable Machine → Tensorflow tab → TFLite Floating point → Download → extract → place `model.tflite` + `labels.txt` in `tm_model/`
            """)
        else:
            uploaded = st.file_uploader("PCB", type=["jpg","jpeg","png","webp"], label_visibility="collapsed")

            if uploaded:
                pil_img = Image.open(uploaded)
                img_col, res_col = st.columns([1, 1], gap="medium")

                with img_col:
                    st.markdown("""
                    <div class="upload-zone">
                      <div class="corner corner-tl"></div>
                      <div class="corner corner-tr"></div>
                      <div class="corner corner-bl"></div>
                      <div class="corner corner-br"></div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.image(pil_img, use_container_width=True)
                    st.markdown(f"""
                    <div style="margin-top:6px;display:flex;justify-content:space-between;
                         font-family:var(--mono);font-size:8px;color:var(--dim);">
                      <span>TARGET: {uploaded.name[:20]}</span>
                      <span>{pil_img.size[0]}×{pil_img.size[1]}px</span>
                    </div>
                    """, unsafe_allow_html=True)

                with res_col:
                    with st.spinner(""):
                        t0 = time.time()
                        results = predict_image(model, labels, pil_img)
                        elapsed = round((time.time() - t0) * 1000, 1)

                    results.sort(key=lambda x: x[1], reverse=True)
                    verdict, conf = get_verdict(results)
                    pct = round(conf * 100, 1)
                    ts  = datetime.now().strftime("%H:%M:%S")

                    # Update session state
                    st.session_state.total_scans += 1
                    if verdict == "REJECT":
                        st.session_state.total_reject += 1
                    elif verdict == "REVIEW":
                        st.session_state.total_review += 1

                    st.session_state.history.insert(0, {
                        "time": ts, "file": uploaded.name[:16],
                        "verdict": verdict, "conf": pct, "ms": elapsed
                    })

                    # Verdict config
                    if verdict == "PASS":
                        vc, vbg, vclass, vi_class = "var(--accent2)", "verdict-pass", "vi-pass", "PASS"
                        icon_char, action = "✓", "Board cleared for assembly. No further action required."
                    elif verdict == "REVIEW":
                        vc, vbg, vclass, vi_class = "var(--warn)", "verdict-review", "vi-review", "REVIEW"
                        icon_char, action = "⚠", "Route to manual inspection station. Human review required before assembly."
                    else:
                        vc, vbg, vclass, vi_class = "var(--danger)", "verdict-reject", "vi-reject", "REJECT"
                        icon_char, action = "✕", "CRITICAL: Remove from line immediately. Do not proceed to assembly."

                    tier_labels = {"PASS": "TIER 1 · CLEARED", "REVIEW": "TIER 2 · FLAGGED", "REJECT": "TIER 3 · CRITICAL"}

                    # ── Severity meter position ──
                    # Find defect confidence
                    defect_pct = 0
                    for lbl, c in results:
                        if "defect" in lbl.lower():
                            defect_pct = round(c * 100, 1)
                    needle_pos = min(defect_pct, 99)

                    st.markdown(f"""
                    <div class="verdict-wrap {vbg} fadein">
                      <div class="verdict-inner">
                        <div class="verdict-icon-wrap {vi_class}">{icon_char}</div>
                        <div class="verdict-text">
                          <div class="verdict-tier" style="color:{vc};">{tier_labels[verdict]}</div>
                          <div class="verdict-label" style="color:{vc};">{verdict}</div>
                          <div class="verdict-action">{action}</div>
                        </div>
                        <div>
                          <div class="verdict-conf" style="color:{vc};">{pct}%</div>
                          <div class="verdict-conf-label">CONFIDENCE</div>
                        </div>
                      </div>
                      <div style="padding:0 20px 14px;">
                        <div style="font-family:var(--mono);font-size:7px;color:var(--muted);letter-spacing:.12em;margin-bottom:4px;">DEFECT SEVERITY METER</div>
                        <div class="severity-track">
                          <div class="severity-needle" style="left:{needle_pos}%;"></div>
                        </div>
                        <div style="display:flex;justify-content:space-between;font-family:var(--mono);font-size:7px;color:var(--dim);">
                          <span>PASS</span><span>REVIEW</span><span>REJECT</span>
                        </div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Inference time + class probs
                    st.markdown(f"""
                    <div style="display:flex;gap:8px;margin-bottom:14px;">
                      <div class="threshold-row" style="flex:1;">
                        <span class="th-label">INFERENCE TIME</span>
                        <span class="th-val" style="color:var(--accent);">{elapsed}ms</span>
                      </div>
                      <div class="threshold-row" style="flex:1;">
                        <span class="th-label">DEFECT SIGNAL</span>
                        <span class="th-val" style="color:{'var(--danger)' if verdict=='REJECT' else 'var(--warn)' if verdict=='REVIEW' else 'var(--accent2)'};">{defect_pct}%</span>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown('<div class="sec-label">Class Probabilities</div>', unsafe_allow_html=True)
                    for lbl, c in results:
                        p = round(c * 100, 1)
                        is_d = "defect" in lbl.lower()
                        bc = "var(--danger)" if is_d else "var(--accent2)"
                        bg = "linear-gradient(90deg,#ff2d55,#ff6b35)" if is_d else "linear-gradient(90deg,#00ff88,#00e5ff)"
                        st.markdown(f"""
                        <div class="cbar-wrap">
                          <div class="cbar-top">
                            <span class="cbar-label">{lbl.upper()}</span>
                            <span class="cbar-val" style="color:{bc};">{p}%</span>
                          </div>
                          <div class="cbar-track">
                            <div class="cbar-fill" style="width:{p}%;background:{bg};"></div>
                          </div>
                        </div>""", unsafe_allow_html=True)

            else:
                st.markdown("""
                <div class="upload-zone" style="border:1.5px dashed var(--border2);border-radius:10px;
                     padding:60px 20px;text-align:center;background:rgba(0,229,255,0.01);position:relative;">
                  <div class="corner corner-tl"></div>
                  <div class="corner corner-tr"></div>
                  <div class="corner corner-bl"></div>
                  <div class="corner corner-br"></div>
                  <div style="font-family:var(--display);font-size:10px;color:var(--muted);
                       letter-spacing:.2em;margin-bottom:10px;">AWAITING TARGET</div>
                  <div style="font-family:var(--mono);font-size:9px;color:var(--dim);line-height:2.2;">
                    Drop PCB image to begin 3-tier inspection<br>
                    <span style="font-size:8px;">JPG · PNG · WEBP</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ── CAMERA TAB ─────────────────────────────────────────────────────────────
    else:
        camera_html = f"""
        <link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@700&display=swap" rel="stylesheet">
        <style>
          *{{box-sizing:border-box;margin:0;padding:0;}}
          body{{background:#04060d;color:#d4e8f8;font-family:'Share Tech Mono',monospace;
               padding:20px;display:flex;flex-direction:column;align-items:center;gap:16px;}}
          canvas{{border-radius:8px;border:1px solid #162840;max-width:100%;
                 box-shadow:0 0 40px rgba(0,229,255,0.08),0 0 0 1px rgba(255,255,255,0.03) inset;}}
          .cam-btn{{
            background:linear-gradient(135deg,rgba(0,229,255,0.15),rgba(0,229,255,0.05));
            color:#00e5ff;border:1px solid rgba(0,229,255,0.3);
            border-radius:6px;padding:10px 28px;font-family:inherit;font-size:10px;
            font-weight:700;letter-spacing:.15em;cursor:pointer;text-transform:uppercase;
            transition:all .2s;backdrop-filter:blur(10px);
          }}
          .cam-btn:hover{{background:rgba(0,229,255,0.2);box-shadow:0 0 25px rgba(0,229,255,0.2);transform:translateY(-1px);}}
          .cam-btn.stop{{background:rgba(255,45,85,0.1);color:#ff2d55;border-color:rgba(255,45,85,0.3);}}
          .cam-btn.stop:hover{{background:rgba(255,45,85,0.2);box-shadow:0 0 25px rgba(255,45,85,0.2);}}
          .btn-row{{display:flex;gap:10px;align-items:center;}}
          .lrow{{
            background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);
            border-radius:6px;padding:12px 16px;margin-bottom:8px;
            display:flex;justify-content:space-between;align-items:center;
            width:100%;max-width:440px;transition:all .2s;
          }}
          .lrow:hover{{border-color:rgba(0,229,255,0.15);}}
          .lname{{font-size:8px;color:#3d6080;letter-spacing:.15em;text-transform:uppercase;}}
          .lval{{font-family:'Orbitron',monospace;font-size:14px;font-weight:700;}}
          .bwrap{{width:100%;background:#0f1e35;border-radius:3px;height:4px;margin-top:6px;overflow:hidden;}}
          .bfill{{height:100%;border-radius:3px;transition:width .25s cubic-bezier(.4,0,.2,1);}}
          .verdict-live{{
            width:100%;max-width:440px;border-radius:8px;padding:12px 16px;
            text-align:center;margin-bottom:8px;transition:all .3s;
            border:1px solid transparent;
          }}
          .vl-pass{{background:rgba(0,255,136,0.07);border-color:rgba(0,255,136,0.2);}}
          .vl-review{{background:rgba(255,204,0,0.07);border-color:rgba(255,204,0,0.2);}}
          .vl-reject{{background:rgba(255,45,85,0.09);border-color:rgba(255,45,85,0.25);animation:rp 2s ease-in-out infinite;}}
          @keyframes rp{{0%,100%{{box-shadow:0 0 0 rgba(255,45,85,0)}}50%{{box-shadow:0 0 20px rgba(255,45,85,0.15)}}}}
          .vl-label{{font-family:'Orbitron',monospace;font-size:13px;font-weight:700;letter-spacing:.08em;}}
          .vl-action{{font-size:8px;color:#3d6080;margin-top:4px;letter-spacing:.05em;}}
          .status{{font-size:8px;color:#3d6080;letter-spacing:.15em;text-align:center;}}
          #results{{width:100%;max-width:440px;}}
        </style>

        <div class="status" id="status">// STANDBY — AWAITING INITIALIZATION</div>
        <div class="btn-row">
          <button class="cam-btn" id="btn-start" onclick="startCam()">▶ INITIALIZE CAMERA</button>
          <button class="cam-btn stop" id="btn-stop" onclick="stopCam()" style="display:none;">■ TERMINATE</button>
        </div>
        <div id="webcam-container"></div>
        <div id="verdict-live" style="display:none;" class="verdict-live"></div>
        <div id="results"></div>

        <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest/dist/tf.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@latest/dist/teachablemachine-image.min.js"></script>
        <script>
          const URL="{YOUR_TM_URL}";
          const THRESH_REJECT={THRESH_REJECT};
          const THRESH_REVIEW={THRESH_REVIEW};
          let model,webcam,timer;

          function getVerdict(preds){{
            let defConf=0;
            preds.forEach(p=>{{ if(p.className.toLowerCase().includes('defect')) defConf=p.probability; }});
            if(defConf>=THRESH_REJECT) return {{v:'REJECT',c:defConf,cls:'vl-reject',col:'#ff2d55',action:'CRITICAL: Remove from line immediately.'}};
            if(defConf>=THRESH_REVIEW) return {{v:'REVIEW',c:defConf,cls:'vl-review',col:'#ffcc00',action:'Route to manual inspection station.'}};
            return {{v:'PASS',c:1-defConf,cls:'vl-pass',col:'#00ff88',action:'Board cleared for assembly.'}};
          }}

          async function startCam(){{
            document.getElementById('status').textContent='// LOADING MODEL...';
            try{{
              model=await tmImage.load(URL+"model.json",URL+"metadata.json");
              webcam=new tmImage.Webcam(440,310,true);
              await webcam.setup(); await webcam.play();
              document.getElementById('webcam-container').appendChild(webcam.canvas);
              document.getElementById('btn-start').style.display='none';
              document.getElementById('btn-stop').style.display='inline-block';
              document.getElementById('verdict-live').style.display='block';
              document.getElementById('status').textContent='// LIVE 3-TIER INSPECTION ACTIVE';
              timer=setInterval(async()=>{{
                webcam.update();
                const preds=await model.predict(webcam.canvas);
                const vd=getVerdict(preds);
                const vEl=document.getElementById('verdict-live');
                vEl.className='verdict-live '+vd.cls;
                vEl.innerHTML=`<div class="vl-label" style="color:${{vd.col}}">${{vd.v}}</div><div class="vl-action">${{vd.action}}</div>`;
                document.getElementById('results').innerHTML=preds.map(p=>{{
                  const pct=Math.round(p.probability*100);
                  const isD=p.className.toLowerCase().includes('defect');
                  const col=isD?'#ff2d55':'#00ff88';
                  const bg=isD?'linear-gradient(90deg,#ff2d55,#ff6b35)':'linear-gradient(90deg,#00ff88,#00e5ff)';
                  return `<div class="lrow">
                    <div style="flex:1">
                      <div class="lname">${{p.className}}</div>
                      <div class="bwrap"><div class="bfill" style="width:${{pct}}%;background:${{bg}}"></div></div>
                    </div>
                    <div class="lval" style="color:${{col}};margin-left:16px;">${{pct}}%</div>
                  </div>`;
                }}).join('');
              }},180);
            }}catch(e){{
              document.getElementById('status').textContent='// ERROR: '+e.message;
            }}
          }}

          function stopCam(){{
            clearInterval(timer); if(webcam) webcam.stop();
            document.getElementById('webcam-container').innerHTML='';
            document.getElementById('results').innerHTML='';
            document.getElementById('verdict-live').style.display='none';
            document.getElementById('btn-start').style.display='inline-block';
            document.getElementById('btn-stop').style.display='none';
            document.getElementById('status').textContent='// STANDBY — AWAITING INITIALIZATION';
          }}
        </script>
        """
        components.html(camera_html, height=580, scrolling=False)

    st.markdown('</div></div>', unsafe_allow_html=True)

    # ── Inspection History ──────────────────────────────────────────────────────
    if st.session_state.history:
        st.markdown('<div style="margin-top:16px;position:relative;z-index:10;">', unsafe_allow_html=True)
        st.markdown('<div class="sec-label">Inspection History</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel"><div style="overflow:hidden;">', unsafe_allow_html=True)
        st.markdown("""
        <table class="htable">
          <tr><th>TIME</th><th>FILE</th><th>VERDICT</th><th>CONFIDENCE</th><th>LATENCY</th></tr>
        """, unsafe_allow_html=True)

        for h in st.session_state.history[:12]:
            v = h['verdict']
            badge_cls = "b-pass" if v=="PASS" else "b-review" if v=="REVIEW" else "b-reject"
            conf_col = "var(--accent2)" if v=="PASS" else "var(--warn)" if v=="REVIEW" else "var(--danger)"
            st.markdown(f"""
            <tr>
              <td style="color:var(--dim);">{h['time']}</td>
              <td style="color:var(--muted);">{h['file']}</td>
              <td><span class="badge {badge_cls}">{v}</span></td>
              <td style="color:{conf_col};font-family:var(--display);font-size:10px;">{h['conf']}%</td>
              <td style="color:var(--accent);font-family:var(--mono);">{h['ms']}ms</td>
            </tr>""", unsafe_allow_html=True)

        st.markdown('</table></div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("⬡ Clear Session", type="secondary"):
            st.session_state.history = []
            st.session_state.total_scans = 0
            st.session_state.total_reject = 0
            st.session_state.total_review = 0
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

# ── System Logs ────────────────────────────────────────────────────────────────
with st.expander("⬡  SYSTEM LOGS"):
    logs = [
        ("lk-info",  "BOOT",    f"NanoCheck AI v3.0 initialized · {now_str}"),
        ("lk-ok",    "ENGINE",  f"TFLite interpreter allocated · labels: {', '.join(labels) if labels else 'N/A'}"),
        ("lk-info",  "THRESH",  f"3-tier thresholds loaded · REJECT>{int(THRESH_REJECT*100)}% · REVIEW>{int(THRESH_REVIEW*100)}%"),
        ("lk-ok",    "SESSION", f"Scans: {total} · Rejected: {rejects} · Review: {reviews} · Yield: {yield_r}%"),
        ("lk-ok",    "CAMERA",  "WebRTC bridge active · TM.JS inference ready"),
        ("lk-ok",    "STATUS",  "All subsystems nominal · awaiting inspection input"),
    ]
    for cls, tag, msg in logs:
        st.markdown(f"""
        <div class="log-line">
          <span class="lt">[{now_str}]</span>
          <span class="{cls}"> [{tag}]</span>
          <span class="lm"> {msg}</span>
        </div>""", unsafe_allow_html=True)

# ── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="footer">
  <span class="f-accent">NANOCHECK AI v3.0</span>
  <span class="footer-sep">·</span>
  <span>MobileNetV2-Edge · TFLite Runtime</span>
  <span class="footer-sep">·</span>
  <span>3-Tier Risk Classification Engine</span>
  <span class="footer-sep">·</span>
  <span>YIELD: {yield_r}%</span>
  <span class="footer-sep">·</span>
  <span>SYS_ID: NCK-04-2026</span>
  <span class="footer-sep">·</span>
  <span>{now_str}</span>
</div>
""", unsafe_allow_html=True)