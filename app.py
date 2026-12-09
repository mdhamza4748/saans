"""
Saans - AI Chest X-ray Triage (Urdu-first)
Run:  streamlit run app.py
Env:  GEMINI_API_KEY (optional but needed for Urdu explanation / chatbot)
"""
import os
import json
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from PIL import Image

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DISCLAIMER = "⚠️ Yeh screening hai, diagnosis nahi. Doctor se confirm karein."

# ---------------------------------------------------------------- CONFIG
# Thresholds ko apni images par tune karo (evaluation script se). Yeh STARTING POINT hain.
QUALITY = {"min_size": 256, "blur_reject": 40.0, "blur_warn": 90.0,
           "dark": 40.0, "bright": 220.0}

# Chest triage ke liye kaam ki nahi
IGNORE = {"Fracture", "Hernia", "Enlarged Cardiomediastinum"}

# evaluate.py ke base rules, shift 0.00 (Kaggle test par: 71% normal GREEN, 20/100 pneumonia galat GREEN)
RED_RULES = {"Pneumothorax": 0.75, "Mass": 0.75, "Effusion": 0.80, "Nodule": 0.75}
YELLOW_RULES = {"Pneumonia": 0.60, "Consolidation": 0.65, "Edema": 0.65,
                "Cardiomegaly": 0.70, "Lung Opacity": 0.70, "Infiltration": 0.70,
                "Atelectasis": 0.75, "Fibrosis": 0.75, "Emphysema": 0.75,
                "Pleural_Thickening": 0.75}
# "AI ko yaqeen nahi" zone: RED classes ke liye is score se RED threshold tak
UNCERTAIN_LOW = 0.60

# Fixed, predefined care guide (koi dawai/dose nahi). Gemini isme kuch add nahi karta.
CARE_GUIDE = [
    "Aaram karein aur bhaari kaam se bachein.",
    "Paani aur ma'ayaat (liquids) zyada lein.",
    "Sigarette, hukka aur dhuan se door rahein.",
    "Sote waqt sar aur seena thora uncha rakhein.",
    "Agar khansi 2 hafte se zyada ki hai: mask pehnein aur ghar walon se thora faasla rakhein.",
]
RED_FLAGS = [
    "Saans phoolna ya saans lene mein shadeed mushkil",
    "Seene mein tez dard",
    "Hoth ya nakhun neele hona",
    "Khoon ki khansi",
    "Behoshi ya chakkar",
]

TRIAGE_TEXT = {
    "RED": ("🔴", "FORAN doctor / emergency", "#c0392b"),
    "YELLOW": ("🟡", "24-48 ghante mein doctor se milein", "#d4a017"),
    "GREEN": ("🟢", "X-ray normal lagta hai. AI ko koi bimari ke nishan nazar nahi aaye.", "#27ae60"),
}


# ---------------------------------------------------------------- IMAGE
def load_gray(file) -> np.ndarray:
    return np.array(Image.open(file).convert("L"))


def check_quality(gray):
    h, w = gray.shape
    if h < QUALITY["min_size"] or w < QUALITY["min_size"]:
        return "reject", "Image bohat chhoti hai. Dobara saaf X-ray upload karein.", {}
    small = cv2.resize(gray, (512, 512))
    blur = float(cv2.Laplacian(small, cv2.CV_64F).var())
    bright = float(small.mean())
    stats = {"blur_score": round(blur, 1), "brightness": round(bright, 1)}
    if blur < QUALITY["blur_reject"]:
        return "reject", "Image dhundli hai. Dobara saaf X-ray upload karein.", stats
    if bright < QUALITY["dark"] or bright > QUALITY["bright"]:
        return "warn", "Roshni theek nahi, nateeja kam bharosemand ho sakta hai.", stats
    if blur < QUALITY["blur_warn"]:
        return "warn", "Image quality kam hai, nateeja kam bharosemand ho sakta hai.", stats
    return "ok", "", stats


def preprocess(gray):
    """Returns (raw224, enhanced224). Safe enhancement only. NO super-resolution."""
    h, w = gray.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    raw = cv2.resize(gray[y0:y0 + s, x0:x0 + s], (224, 224), interpolation=cv2.INTER_AREA)
    enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(raw)
    return raw, enh


# ---------------------------------------------------------------- MODEL
@st.cache_resource
def load_model():
    m = xrv.models.DenseNet(weights="densenet121-res224-all")
    m.eval()
    return m


class TBNet(torch.nn.Module):
    """Wahi architecture jo Colab notebook mein train hui (tb_model.pt)."""
    def __init__(self):
        super().__init__()
        base = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.features = base.features
        self.classifier = torch.nn.Linear(1024, 1)

    def forward(self, x):
        f = F.relu(self.features(x))
        return self.classifier(F.adaptive_avg_pool2d(f, (1, 1)).flatten(1))


@st.cache_resource
def load_tb_model():
    """tb_model.pt aur tb_config.json app.py ke saath rakhein. Na hon to TB skip hota hai."""
    if not (os.path.exists("tb_model.pt") and os.path.exists("tb_config.json")):
        return None, None
    net = TBNet()
    net.load_state_dict(torch.load("tb_model.pt", map_location="cpu"))
    net.eval()
    with open("tb_config.json") as f:
        cfg = json.load(f)
    return net, cfg


def gradcam(features, classifier, x, idx):
    """Manual Grad-CAM (hooks ke baghair)."""
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        feats = F.relu(features(x))
        feats.retain_grad()
        logits = classifier(F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1))
        logits[0, idx].backward()
        w = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * feats).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (224, 224))
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def predict_with_cam(model, img224, tb_net=None, tb_thr=0.5):
    norm = xrv.datasets.normalize(img224.astype(np.float32), 255)  # [-1024, 1024]
    x = torch.from_numpy(norm[None, None, ...]).float()
    with torch.no_grad():
        out = model(x)[0].numpy()
    scores = {p: float(s) for p, s in zip(model.pathologies, out) if p and p not in IGNORE}

    top_name = max(scores, key=scores.get)
    use_tb = False
    if tb_net is not None:
        with torch.no_grad():
            scores["Tuberculosis"] = float(torch.sigmoid(tb_net(x))[0, 0])
        use_tb = scores["Tuberculosis"] >= tb_thr
    if use_tb:
        top_name = "Tuberculosis"
        cam = gradcam(tb_net.features, tb_net.classifier, x, 0)
    else:
        idx = list(model.pathologies).index(top_name)
        cam = gradcam(model.features, model.classifier, x, idx)
    return scores, top_name, cam


def draw_focus(img224, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(img224, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(base, 0.6, heat, 0.4, 0)
    circled = base.copy()
    mask = (cam >= 0.7).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        cv2.circle(circled, (int(cx), int(cy)), int(r) + 6, (0, 0, 255), 2)
    to_rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    return to_rgb(circled), to_rgb(overlay)


# ---------------------------------------------------------------- TRIAGE (rules in code)
def triage(scores, tb_thr=None):
    reasons = []
    for p, t in RED_RULES.items():
        if scores.get(p, 0) >= t:
            reasons.append(f"{p}: {scores[p]:.0%}")
    if reasons:
        return "RED", reasons
    for p, t in RED_RULES.items():
        if UNCERTAIN_LOW <= scores.get(p, 0) < t:
            reasons.append(f"{p}: {scores[p]:.0%} (AI ko yaqeen nahi, doctor dekhein)")
    yellow = dict(YELLOW_RULES)
    if tb_thr is not None:
        yellow["Tuberculosis"] = tb_thr
    for p, t in yellow.items():
        if scores.get(p, 0) >= t:
            reasons.append(f"{p}: {scores[p]:.0%}")
    if reasons:
        return "YELLOW", reasons
    return "GREEN", []


# ---------------------------------------------------------------- GEMINI
def gemini_client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    from google import genai
    return genai.Client(api_key=key)


def gemini_explain(findings, level):
    client = gemini_client()
    if client is None:
        return None
    from google.genai import types
    prompt = f"""Tum ek medical screening tool ke liye mareez-dost Urdu (Roman Urdu nahi, Urdu script mein) explainer ho.
AI model ki findings: {json.dumps(findings, ensure_ascii=False)}
Triage level (code ne tay kiya, tum badal nahi sakte): {level}

Sirf JSON do is shape mein:
{{"explanation_ur": "aasan Urdu mein 3-4 jumlon mein batao ke yeh findings kya hoti hain",
 "general_info_ur": "bimari ke general ilaaj ka tareeqa (jaise doctor kya dekhta hai). KOI dawai ka naam, dose ya nuskha NAHI",
 "referral_note_en": "short English note for a doctor: findings with scores, triage level, and that this is AI screening needing confirmation"}}
Agar triage GREEN hai: batao ke X-ray normal lagta hai aur AI ko koi bimari ke nishan nahi mile, lekin symptoms hon to doctor se milna chahiye.
Rules: kabhi mat kaho 'aap bilkul theek hain' ya 'koi bimari nahi'. Diagnosis mat do. Har baar doctor se confirm karne ko kaho."""
    try:
        r = client.models.generate_content(
            model=GEMINI_MODEL, contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"))
        return json.loads(r.text)
    except Exception as e:  # noqa
        return {"error": str(e)}


def gemini_chat(question, findings, level, history):
    client = gemini_client()
    if client is None:
        return "GEMINI_API_KEY set nahi hai."
    system = ("Tum 'Saans' ke Urdu chatbot ho. Mareez ke sawalon ka aasan Urdu mein jawab do. "
              "Rules: koi dawai ka naam, dose ya nuskha nahi. Diagnosis nahi. Serious symptoms (saans phoolna, "
              "seene mein dard, khoon ki khansi) par foran emergency kaho. Aakhir mein doctor se confirm karne ko kaho. "
              f"Is mareez ki AI screening: {json.dumps(findings, ensure_ascii=False)}, triage: {level}. "
              "Triage level tum badal nahi sakte.")
    convo = "\n".join(f"{r}: {t}" for r, t in history[-6:])
    try:
        r = client.models.generate_content(
            model=GEMINI_MODEL, contents=f"{system}\n\n{convo}\nuser: {question}\nassistant:")
        return r.text
    except Exception as e:  # noqa
        return f"Error: {e}"


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="Saans", page_icon="🫁", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Nastaliq+Urdu&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero { background: linear-gradient(135deg,#0f3d5e,#1b7f8c); color:#fff; padding:26px 30px;
        border-radius:18px; margin-bottom:18px; }
.hero h1 { margin:0; font-size:34px; font-weight:800; color:#fff; }
.hero p { margin:6px 0 0; opacity:.92; font-size:16px; }
.badge { display:inline-block; background:rgba(255,255,255,.18); padding:4px 14px;
         border-radius:99px; font-size:13px; margin-top:12px; }
.tri { padding:22px 26px; border-radius:16px; color:#fff; font-size:22px; font-weight:700;
       margin:10px 0 6px; box-shadow:0 4px 14px rgba(0,0,0,.15); }
.card { background:var(--secondary-background-color); border-radius:14px; padding:16px 22px;
        margin:12px 0; border:1px solid rgba(128,128,128,.2); }
.card h4 { margin:0 0 8px; }
.urdu { direction:rtl; text-align:right; font-family:'Noto Nastaliq Urdu',serif;
        font-size:19px; line-height:2.3; }
.flag { background:#fdecea; color:#7b1d14; border-left:6px solid #c0392b;
        padding:14px 18px; border-radius:10px; margin:12px 0; }
.care li { margin:6px 0; }
@keyframes fadeUp { from {opacity:0; transform:translateY(18px)} to {opacity:1; transform:none} }
@keyframes shift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes float { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)} }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(192,57,43,.65)} 70%{box-shadow:0 0 0 24px rgba(192,57,43,0)} 100%{box-shadow:0 0 0 0 rgba(192,57,43,0)} }
@keyframes scan { 0%{top:0} 50%{top:calc(100% - 3px)} 100%{top:0} }
@keyframes ecg { from{stroke-dashoffset:600} to{stroke-dashoffset:0} }
.hero { background-size:200% 200%; animation:shift 8s ease infinite; position:relative; overflow:hidden; }
.hero .lung { display:inline-block; animation:float 3s ease-in-out infinite; }
.ecg { position:absolute; right:24px; bottom:12px; width:260px; opacity:.55; }
.ecg path { stroke-dasharray:600; animation:ecg 3s linear infinite; }
.tri, .card, .flag { animation:fadeUp .6s ease both; }
.tri.red { animation:fadeUp .6s ease both, pulse 1.8s ease-out infinite; }
[data-testid="stImage"] { position:relative; overflow:hidden; border-radius:12px; }
[data-testid="stImage"]::after { content:""; position:absolute; left:0; right:0; top:0; height:3px;
    background:linear-gradient(90deg,transparent,#2ee6c5,transparent); box-shadow:0 0 14px #2ee6c5;
    animation:scan 2.6s ease-in-out 2; }
.steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin:18px 0; }
.step { background:var(--secondary-background-color); border:1px solid rgba(128,128,128,.2);
        border-radius:16px; padding:20px; animation:fadeUp .7s ease both; transition:transform .25s, box-shadow .25s; }
.step:hover { transform:translateY(-6px); box-shadow:0 10px 24px rgba(0,0,0,.15); }
.step:nth-child(2){animation-delay:.15s} .step:nth-child(3){animation-delay:.3s} .step:nth-child(4){animation-delay:.45s}
.step .n { font-size:30px; } .step b { display:block; margin:6px 0 2px; }
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
</style>
""", unsafe_allow_html=True)

# Sidebar switches. TB model abhi BAND hai (value=False): sirf TorchXRayVision chalega.
use_clahe = st.sidebar.checkbox("Model input par CLAHE lagayein", value=False)
use_tb = st.sidebar.checkbox("TB model use karein (abhi band rakhein)", value=False)

st.markdown(f"""
<div class="hero">
  <svg class="ecg" viewBox="0 0 260 60" fill="none" stroke="#fff" stroke-width="2.5">
    <path d="M0 30 H60 L72 30 L82 8 L96 52 L108 30 H150 L160 30 L170 14 L182 44 L192 30 H260"/></svg>
  <h1><span class="lung">🫁</span> Saans</h1>
  <p>AI Chest X-ray Triage &nbsp;·&nbsp; <b>Har saans ki hifazat.</b></p>
  <span class="badge">{DISCLAIMER}</span>
</div>
""", unsafe_allow_html=True)

tab_patient, tab_doctor = st.tabs(["🧑 Mareez / BHU", "👨‍⚕️ Doctor Dashboard"])

with tab_patient:
    up = st.file_uploader("Chest X-ray upload karein (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if up:
        gray = load_gray(up)
        status, msg, qstats = check_quality(gray)
        st.caption(f"Quality stats: {qstats}")
        if status == "reject":
            st.error("❌ " + msg)
            st.session_state.pop("result", None)
            st.session_state.pop("sig", None)
        else:
            if status == "warn":
                st.warning("⚠️ " + msg)
            # Sirf nayi file ya naye toggle par dobara compute karo (chat/approve rerun se na ho)
            sig = (up.name, up.size, use_clahe, use_tb)
            if st.session_state.get("sig") != sig:
                with st.spinner("AI X-ray dekh raha hai..."):
                    model = load_model()
                    tb_net, tb_cfg = load_tb_model()
                    if not use_tb:                      # <-- TB model yahan band hota hai
                        tb_net, tb_cfg = None, None
                    tb_thr = tb_cfg["threshold"] if tb_cfg else None
                    raw224, enh224 = preprocess(gray)
                    img224 = enh224 if use_clahe else raw224
                    scores, top, cam = predict_with_cam(model, img224, tb_net, tb_thr or 0.5)
                    circled, overlay = draw_focus(img224, cam)
                    level, reasons = triage(scores, tb_thr)
                    top3 = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
                    findings = [{"finding": k, "score": round(v, 2)} for k, v in top3]
                    ai = gemini_explain(findings, level)
                st.session_state["result"] = dict(
                    level=level, reasons=reasons, findings=findings, ai=ai, scores=scores,
                    circled=circled, overlay=overlay, img=img224, approved=False, edited_note=None)
                st.session_state["chat"] = []
                st.session_state["sig"] = sig

    if not st.session_state.get("result"):
        st.markdown("""
        <div class="steps">
          <div class="step"><div class="n">📤</div><b>1. Upload</b>Chest X-ray upload karein</div>
          <div class="step"><div class="n">🔍</div><b>2. Quality check</b>Dhundli image reject hoti hai</div>
          <div class="step"><div class="n">🧠</div><b>3. AI triage</b>Hara, peela ya laal, rules code mein</div>
          <div class="step"><div class="n">👨‍⚕️</div><b>4. Doctor approve</b>Final faisla doctor ka</div>
        </div>""", unsafe_allow_html=True)

    res = st.session_state.get("result")
    if res:
        icon, text, color = TRIAGE_TEXT[res["level"]]
        st.markdown(f"<div class='tri {res['level'].lower()}' style='background:{color}'>{icon} {text}</div>",
                    unsafe_allow_html=True)
        if res["reasons"]:
            st.write("Wajah:", ", ".join(res["reasons"]))
        if res["level"] == "GREEN":
            st.success("Agar aap ko khansi, bukhar, saans ki takleef ya seene mein dard hai, "
                       "to phir bhi doctor se milein. Yeh screening hai, diagnosis nahi.")

        c1, c2, c3 = st.columns(3)
        c1.image(res["img"], caption="Processed X-ray", clamp=True)
        c2.image(res["circled"], caption="AI focus area (exact jagah nahi)")
        c3.image(res["overlay"], caption="Heatmap")

        if res["level"] == "GREEN":
            st.caption("Koi finding alert level se upar nahi gayi.")
        else:
            st.subheader("Top findings (model confidence, accuracy nahi)")
            for f in res["findings"]:
                st.progress(min(f["score"], 1.0), text=f"{f['finding']}: {f['score']:.0%}")

        with st.expander("🔧 Debug: saare scores"):
            st.json({k: round(v, 3) for k, v in sorted(res["scores"].items(), key=lambda kv: -kv[1])})

        ai = res["ai"]
        if ai and "error" not in ai:
            st.subheader("Urdu wazahat")
            st.markdown(f"<div class='card urdu'>{ai.get('explanation_ur','')}"
                        f"<br><br>{ai.get('general_info_ur','')}</div>", unsafe_allow_html=True)
        elif ai:
            st.info("Gemini error: " + ai["error"])
        else:
            st.info("GEMINI_API_KEY set karein to Urdu wazahat aur chatbot chalenge.")

        st.subheader("Doctor milne tak (Interim Care Guide, koi dawai nahi)")
        if res["approved"]:
            st.success("✅ Doctor ne approve kar diya.")
        else:
            st.caption("Doctor approval ka intezaar. Yeh sirf aam ehtiyati hidayaat hain.")
        items = "".join(f"<li>{c}</li>" for c in CARE_GUIDE)
        st.markdown(f"<div class='card care'><ul style='margin:0;padding-left:20px'>{items}</ul></div>",
                    unsafe_allow_html=True)
        flags = "".join(f"<li>{c}</li>" for c in RED_FLAGS)
        st.markdown(f"<div class='flag'><b>🚨 Khatre ki nishaniyan, foran emergency jayein:</b>"
                    f"<ul style='margin:6px 0 0;padding-left:20px'>{flags}</ul></div>",
                    unsafe_allow_html=True)

        st.subheader("💬 Sawal poochhein")
        for role, t in st.session_state.get("chat", []):
            st.chat_message(role).write(t)
        q = st.chat_input("Apna sawal likhein...")
        if q:
            st.session_state["chat"].append(("user", q))
            a = gemini_chat(q, res["findings"], res["level"], st.session_state["chat"])
            st.session_state["chat"].append(("assistant", a))
            st.rerun()
        st.caption(DISCLAIMER)

with tab_doctor:
    res = st.session_state.get("result")
    if not res:
        st.info("Pehle Mareez tab mein X-ray upload karein.")
    else:
        icon, text, _ = TRIAGE_TEXT[res["level"]]
        st.subheader(f"Triage: {icon} {text}")
        if res["approved"]:
            st.success("✅ Approved. Mareez ko final hidayaat 'confirmed' dikh rahi hain.")
        d1, d2 = st.columns(2)
        d1.image(res["circled"], caption="AI focus area")
        d2.image(res["overlay"], caption="Heatmap")
        st.write("Findings:", res["findings"])
        default_note = (res["ai"] or {}).get("referral_note_en", "") if res["ai"] and "error" not in res["ai"] else ""
        note = st.text_area("Referral note (edit kar sakte hain)", value=res["edited_note"] or default_note, height=160)
        b1, b2 = st.columns(2)
        if b1.button("✅ Approve"):
            res["approved"], res["edited_note"] = True, note
            st.rerun()
        if b2.button("✏️ Save edit"):
            res["edited_note"] = note
            st.info("Note save ho gaya.")
        st.caption(DISCLAIMER)
