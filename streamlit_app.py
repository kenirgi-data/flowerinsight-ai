
from pathlib import Path
from io import BytesIO

import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from huggingface_hub import hf_hub_download


# =====================================================
# KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="FlowerInsight AI",
    page_icon="🌸",
    layout="wide"
)



st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

:root {
  --forest:#073b2c; --leaf:#3f9b68; --mint:#dff4e5; --cream:#f5f8ef; --ink:#173d2d;
}
.stApp {
  color:var(--ink); font-family:'DM Sans',sans-serif;
  background:linear-gradient(125deg,#073b2c 0%,#0d563d 28%,#176b49 52%,#0a4935 76%,#062f26 100%) !important;
  background-size:350% 350%;
  animation:ambientFlow 12s ease-in-out infinite !important;
  position:relative;
}
.stApp:before,.stApp:after {
  content:"";position:fixed;z-index:0;pointer-events:none;border-radius:50%;
  filter:blur(1px);mix-blend-mode:multiply;
}
.stApp:before {
  width:390px;height:390px;left:-130px;top:18%;
  background:
    radial-gradient(ellipse at 50% 10%,rgba(255,255,255,.72) 0 8%,transparent 9%),
    radial-gradient(ellipse at 50% 90%,rgba(255,255,255,.62) 0 8%,transparent 9%),
    radial-gradient(ellipse at 10% 50%,rgba(255,255,255,.65) 0 8%,transparent 9%),
    radial-gradient(ellipse at 90% 50%,rgba(255,255,255,.65) 0 8%,transparent 9%),
    radial-gradient(circle,rgba(112,176,128,.20) 0 13%,transparent 14%);
  animation:floatBloom 19s ease-in-out infinite;
}
.stApp:after {
  width:470px;height:470px;right:-160px;bottom:2%;
  background:
    radial-gradient(ellipse at 50% 8%,rgba(255,255,255,.58) 0 7%,transparent 8%),
    radial-gradient(ellipse at 50% 92%,rgba(255,255,255,.58) 0 7%,transparent 8%),
    radial-gradient(ellipse at 8% 50%,rgba(255,255,255,.58) 0 7%,transparent 8%),
    radial-gradient(ellipse at 92% 50%,rgba(255,255,255,.58) 0 7%,transparent 8%),
    radial-gradient(circle,rgba(228,194,125,.18) 0 13%,transparent 14%);
  animation:floatBloom 24s ease-in-out infinite reverse;
}
[data-testid="stAppViewContainer"]{position:relative;z-index:1;}
[data-testid="stMain"]{position:relative;z-index:1;}
[data-testid="stHeader"] {background:rgba(248,250,245,.60);backdrop-filter:blur(14px);}
[data-testid="stMainBlockContainer"] {max-width:1180px;padding-top:2.2rem;padding-bottom:4rem;}
h1,h2,h3,p,label,[data-testid="stMetricValue"]{font-family:'DM Sans',sans-serif;}
h1,h2,h3{color:#244b3d;letter-spacing:-.6px;}
.hero {
  position:relative;isolation:isolate;overflow:hidden;padding:3.6rem 3.4rem;
  min-height:300px;border-radius:34px;color:#f7fff8;
  background:linear-gradient(115deg,#052f25 0%,#07543a 42%,#14744b 72%,#0c4934 100%);
  background-size:200% 200%;animation:heroGradient 12s ease infinite,heroEnter .9s cubic-bezier(.2,.8,.2,1) both;
  box-shadow:0 28px 70px rgba(19,70,48,.23),inset 0 1px rgba(255,255,255,.18);
}
.hero:before {
  content:"";position:absolute;z-index:-1;width:430px;height:430px;right:-100px;top:-250px;border-radius:50%;
  border:1px solid rgba(255,255,255,.22);background:radial-gradient(circle,rgba(220,255,223,.17),rgba(255,255,255,.015) 65%,transparent 68%);
  box-shadow:0 0 0 34px rgba(255,255,255,.035),0 0 0 70px rgba(255,255,255,.025);
  animation:orbit 22s linear infinite;
}
.hero:after {
  content:"✿";position:absolute;right:9%;bottom:-65px;font-size:220px;line-height:1;color:rgba(228,255,227,.10);
  transform-origin:center;animation:flowerSway 8s ease-in-out infinite;
}
.hero-kicker{color:#c5e7cf;font-size:.78rem;font-weight:800;letter-spacing:2.7px;text-transform:uppercase;animation:fadeUp .8s .15s both;}
.hero-title{position:relative;color:white;font-family:'Playfair Display',Georgia,serif;font-size:clamp(2.5rem,6vw,4.3rem);font-weight:700;line-height:1.06;letter-spacing:-2px;margin:.7rem 0 .9rem;text-shadow:0 8px 28px rgba(0,0,0,.17);animation:fadeUp .85s .28s both;}
.hero-copy{color:rgba(246,255,247,.88);font-size:1.04rem;max-width:720px;line-height:1.75;animation:fadeUp .85s .4s both;}
.hero-pill{display:inline-block;margin-top:1.35rem;padding:.55rem 1rem;border:1px solid rgba(255,255,255,.27);border-radius:999px;color:#e8f6e9;background:rgba(255,255,255,.10);backdrop-filter:blur(8px);font-size:.8rem;animation:fadeUp .85s .52s both;transition:all .3s ease;}
.hero-pill:hover{background:rgba(255,255,255,.2);transform:translateY(-4px) scale(1.03);}
.section-heading{margin:2.35rem 0 .85rem;color:#234b3c;font-weight:800;font-size:1.42rem;letter-spacing:-.5px;animation:fadeUp .7s both;}
div[data-testid="stMetric"]{
  position:relative;overflow:hidden;background:rgba(255,255,255,.82);border:1px solid rgba(55,105,78,.14);
  border-radius:22px;padding:1.25rem 1.4rem;box-shadow:0 10px 30px rgba(31,70,49,.07);
  transition:transform .35s cubic-bezier(.2,.8,.2,1),box-shadow .35s,border-color .35s;
  animation:cardFloat 6s ease-in-out infinite;
}
div[data-testid="stMetric"]:nth-child(2){animation-delay:-3s;}
div[data-testid="stMetric"]:after{content:"";position:absolute;inset:-80% auto -80% -40%;width:35%;transform:rotate(25deg);background:linear-gradient(90deg,transparent,rgba(255,255,255,.6),transparent);animation:shine 7s ease-in-out infinite;}
div[data-testid="stMetric"]:hover{transform:translateY(-9px) scale(1.015);box-shadow:0 22px 42px rgba(31,70,49,.14);border-color:#83b895;}
div[data-testid="stMetricLabel"]{color:#648071;font-weight:700;}
div[data-testid="stMetricValue"]{color:var(--forest);font-weight:800;}
[data-testid="stFileUploader"]{
  position:relative;background:rgba(255,255,255,.78);border:2px dashed #8eb59a;border-radius:22px;padding:1.15rem;
  transition:border-color .3s,background .3s,transform .3s,box-shadow .3s;animation:fadeUp .8s both;
}
[data-testid="stFileUploader"]:hover{border-color:#34765a;background:#f4fff5;transform:translateY(-4px);box-shadow:0 14px 30px rgba(31,91,63,.09);}
.stButton>button{
  position:relative;overflow:hidden;border:0;border-radius:16px;padding:.82rem 1.35rem;
  background:linear-gradient(105deg,#174b39,#39845d,#62a875);background-size:200% 100%;color:white;
  font-weight:800;letter-spacing:.25px;box-shadow:0 10px 24px rgba(31,91,63,.24);
  transition:transform .22s ease,box-shadow .22s ease,filter .22s ease;animation:buttonGlow 4s ease-in-out infinite;
}
.stButton>button:hover{transform:translateY(-4px) scale(1.025);box-shadow:0 17px 32px rgba(31,91,63,.34);filter:brightness(1.08);color:white;background-position:100% 0;}
.stButton>button:active{transform:translateY(1px) scale(.97);box-shadow:0 4px 10px rgba(31,91,63,.2);}
div[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,#2d765d,#8ebf82,#d0e99e);background-size:200% 100%;border-radius:99px;animation:progressFlow 3s linear infinite;}
div[data-testid="stProgress"]>div{background:#e4eee4;border-radius:99px;}
div[data-testid="stAlert"]{border-radius:16px;animation:fadeUp .45s ease both;}
hr{border-color:rgba(47,91,65,.13);margin:1.9rem 0;}
[data-testid="stImage"] img{border-radius:20px;box-shadow:0 14px 36px rgba(27,59,42,.15);transition:transform .4s ease,box-shadow .4s ease;animation:imageReveal .7s ease both;}
[data-testid="stImage"] img:hover{transform:scale(1.015) rotate(-.3deg);box-shadow:0 22px 48px rgba(27,59,42,.2);}
.footer-note{text-align:center;color:#718679;font-size:.82rem;padding:1.7rem 0 .3rem;line-height:1.9;}
@keyframes ambientFlow{0%,100%{background-position:0% 35%;}50%{background-position:100% 70%;}}
@keyframes floatBloom{0%,100%{transform:translate3d(0,0,0) rotate(0deg) scale(.92);opacity:.48;}25%{transform:translate3d(35px,-45px,0) rotate(35deg) scale(1.05);opacity:.78;}50%{transform:translate3d(5px,-90px,0) rotate(90deg) scale(1.12);opacity:.62;}75%{transform:translate3d(-30px,-40px,0) rotate(145deg) scale(1.02);opacity:.82;}}
@keyframes heroGradient{0%,100%{background-position:0% 50%;}50%{background-position:100% 50%;}}
@keyframes orbit{to{transform:rotate(360deg);}}
@keyframes flowerSway{0%,100%{transform:rotate(-9deg) translateY(0);}50%{transform:rotate(8deg) translateY(-13px);}}
@keyframes heroEnter{from{opacity:0;transform:translateY(28px) scale(.985);filter:blur(5px);}to{opacity:1;transform:translateY(0) scale(1);filter:blur(0);}}
@keyframes fadeUp{from{opacity:0;transform:translateY(18px);}to{opacity:1;transform:translateY(0);}}
@keyframes cardFloat{0%,100%{transform:translateY(0);}50%{transform:translateY(-5px);}}
@keyframes shine{0%,65%,100%{left:-45%;}80%{left:125%;}}
@keyframes buttonGlow{0%,100%{box-shadow:0 10px 24px rgba(31,91,63,.22);}50%{box-shadow:0 12px 30px rgba(68,145,91,.36);}}
@keyframes progressFlow{to{background-position:200% 0;}}
@keyframes imageReveal{from{opacity:0;transform:scale(.97);}to{opacity:1;transform:scale(1);}}
@media(max-width:700px){[data-testid="stMainBlockContainer"]{padding:1rem 1rem 2rem;}.hero{padding:2.2rem 1.45rem;min-height:260px;border-radius:25px;}.hero:after{font-size:150px;}.hero-copy{font-size:.94rem;}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;scroll-behavior:auto!important;}}

.ambient-scene {
  position:fixed; inset:0; width:100vw; height:100vh; overflow:hidden;
  pointer-events:none; z-index:0; isolation:isolate;
}
.ambient-orb {
  position:absolute; display:block; border-radius:50%; filter:blur(2px);
  will-change:transform; opacity:.72;
}
.ambient-orb.one {
  width:42vw;height:42vw;min-width:320px;min-height:320px;left:-12vw;top:12vh;
  background:radial-gradient(circle at 38% 38%,rgba(115,190,132,.34),rgba(164,218,166,.18) 42%,transparent 70%);
  animation:orbDriftOne 13s ease-in-out infinite alternate;
}
.ambient-orb.two {
  width:46vw;height:46vw;min-width:350px;min-height:350px;right:-14vw;top:25vh;
  background:radial-gradient(circle at 55% 45%,rgba(244,203,127,.32),rgba(255,226,170,.17) 45%,transparent 70%);
  animation:orbDriftTwo 17s ease-in-out infinite alternate;
}
.ambient-orb.three {
  width:38vw;height:38vw;min-width:300px;min-height:300px;left:34vw;bottom:-23vh;
  background:radial-gradient(circle at 50% 50%,rgba(100,174,137,.27),rgba(173,220,180,.13) 48%,transparent 72%);
  animation:orbDriftThree 15s ease-in-out infinite alternate;
}
.ambient-flower {
  position:absolute;display:block;width:150px;height:150px;opacity:.34;
  background:
    radial-gradient(ellipse at 50% 19%,#b7e8bd 0 15%,transparent 16%),
    radial-gradient(ellipse at 81% 43%,#7fc995 0 15%,transparent 16%),
    radial-gradient(ellipse at 68% 78%,#b7e8bd 0 15%,transparent 16%),
    radial-gradient(ellipse at 32% 78%,#7fc995 0 15%,transparent 16%),
    radial-gradient(ellipse at 19% 43%,#b7e8bd 0 15%,transparent 16%),
    radial-gradient(circle at 50% 50%,#f0d58b 0 11%,transparent 12%);
  filter:drop-shadow(0 8px 14px rgba(60,110,70,.10));
  will-change:transform;
}
.ambient-flower.a{left:8%;top:65%;animation:flowerDriftA 21s ease-in-out infinite;}
.ambient-flower.b{right:9%;top:18%;width:170px;height:170px;opacity:.18;animation:flowerDriftB 26s ease-in-out infinite;}
.ambient-flower.c{right:30%;bottom:4%;width:95px;height:95px;opacity:.16;animation:flowerDriftC 18s ease-in-out infinite;}
[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"]{position:relative;z-index:1;background:transparent !important;}
[data-testid="stHeader"]{z-index:5;}
@keyframes orbDriftOne{0%{transform:translate3d(-2vw,-3vh,0) scale(.82);}50%{transform:translate3d(13vw,8vh,0) scale(1.15);}100%{transform:translate3d(5vw,18vh,0) scale(.95);}}
@keyframes orbDriftTwo{0%{transform:translate3d(3vw,-8vh,0) scale(1.08);}50%{transform:translate3d(-13vw,12vh,0) scale(.82);}100%{transform:translate3d(-5vw,-5vh,0) scale(1.2);}}
@keyframes orbDriftThree{0%{transform:translate3d(-8vw,4vh,0) scale(.9);}50%{transform:translate3d(8vw,-10vh,0) scale(1.18);}100%{transform:translate3d(2vw,2vh,0) scale(.84);}}
@keyframes flowerDriftA{0%,100%{transform:translate3d(0,0,0) rotate(0) scale(.85);}50%{transform:translate3d(90px,-85px,0) rotate(150deg) scale(1.25);}}
@keyframes flowerDriftB{0%,100%{transform:translate3d(0,0,0) rotate(0) scale(1);}50%{transform:translate3d(-110px,100px,0) rotate(-170deg) scale(.8);}}
@keyframes flowerDriftC{0%,100%{transform:translate3d(0,0,0) rotate(0);}50%{transform:translate3d(60px,-110px,0) rotate(190deg);}}
/* Botanical premium layer */
.stApp:before,.stApp:after{opacity:.38;}
[data-testid="stMainBlockContainer"]{background:rgba(239,250,239,.91);border:1px solid rgba(220,255,225,.45);border-radius:30px;padding:2.2rem 2.5rem 3rem;box-shadow:0 25px 90px rgba(0,20,12,.22);margin-top:1.4rem;margin-bottom:2rem;backdrop-filter:blur(15px);}
.section-heading{color:#0b5639;text-shadow:0 2px 12px rgba(68,145,91,.12);}
.info-card{border:1px solid rgba(120,183,133,.38);border-radius:20px;padding:1.2rem 1.35rem;background:linear-gradient(135deg,rgba(255,255,255,.96),rgba(229,248,231,.96));box-shadow:0 12px 32px rgba(12,75,44,.10);animation:fadeUp .45s ease both;margin:.6rem 0 1.3rem;}
.info-card h3{color:#0a5739;margin:.1rem 0 .45rem;}
.info-card p{color:#385c49;line-height:1.7;margin:0;}
.model-menu{color:#eaffed;background:linear-gradient(120deg,#0b4c35,#16734b);padding:1.05rem 1.2rem;border-radius:18px;margin:.4rem 0 .7rem;box-shadow:0 12px 28px rgba(5,55,32,.18);}
.model-menu strong{color:#fff;}
.success-wave{position:relative;overflow:hidden;border-radius:22px;padding:1.1rem 1.3rem;margin:.8rem 0 1.3rem;color:#f3fff5;background:linear-gradient(110deg,#075438,#168653,#0d6745);box-shadow:0 14px 34px rgba(5,83,49,.25);animation:successPop .65s cubic-bezier(.2,.8,.2,1) both;}
.success-wave:before,.success-wave:after{content:"";position:absolute;left:50%;top:50%;width:30px;height:30px;border:2px solid rgba(255,255,255,.55);border-radius:50%;transform:translate(-50%,-50%);animation:ripple 2.2s ease-out infinite;}
.success-wave:after{animation-delay:1.1s;}
.success-wave span{position:relative;z-index:1;font-weight:800;letter-spacing:.3px;}
.petals{position:relative;height:0;pointer-events:none;z-index:3;}
.petals i{position:absolute;top:-20px;font-style:normal;font-size:25px;animation:petalFall 3.5s ease-in forwards;}
.petals i:nth-child(1){left:12%;animation-delay:0s}.petals i:nth-child(2){left:29%;animation-delay:.35s}.petals i:nth-child(3){left:48%;animation-delay:.1s}.petals i:nth-child(4){left:69%;animation-delay:.55s}.petals i:nth-child(5){left:87%;animation-delay:.2s}
.stButton>button{border:1px solid rgba(57,125,79,.18);}
@keyframes ripple{0%{width:20px;height:20px;opacity:.85;}100%{width:650px;height:650px;opacity:0;}}
@keyframes successPop{0%{opacity:0;transform:translateY(14px) scale(.97);}100%{opacity:1;transform:translateY(0) scale(1);}}
@keyframes petalFall{0%{opacity:0;transform:translateY(-5px) rotate(0deg);}15%{opacity:1;}100%{opacity:0;transform:translateY(240px) rotate(280deg);}}

/* FINAL LOOK — lush emerald garden with a soft botanical glass panel */
.stApp{
 background:linear-gradient(125deg,#087443 0%,#16a05d 24%,#b8e8b9 48%,#f4f4d8 68%,#087443 100%) !important;
 background-size:300% 300% !important;
 animation:ambientFlow 18s ease-in-out infinite !important;
}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent !important;}
[data-testid="stMainBlockContainer"]{
 max-width:1260px !important;margin:1.6rem auto 2.6rem !important;
 padding:2.3rem 2.7rem 3.2rem !important;border-radius:34px !important;
 background:linear-gradient(135deg,rgba(244,255,241,.94),rgba(226,250,229,.88)) !important;
 border:1px solid rgba(255,255,255,.72) !important;
 box-shadow:0 28px 85px rgba(0,54,31,.24),inset 0 1px 0 rgba(255,255,255,.85) !important;
 backdrop-filter:blur(22px) saturate(1.25) !important;
}
[data-testid="stHeader"]{background:rgba(229,255,235,.76) !important;backdrop-filter:blur(18px) !important;}
.hero{
 background:linear-gradient(115deg,#064b32 0%,#087b48 38%,#19a65d 72%,#087346 100%) !important;
 box-shadow:0 25px 65px rgba(0,76,43,.28),inset 0 1px 0 rgba(255,255,255,.24) !important;
}
.hero:after{content:"✿  ❀" !important;right:4% !important;bottom:-48px !important;color:rgba(255,236,246,.22) !important;text-shadow:0 0 35px rgba(255,255,255,.16);}
.section-heading{color:#075b39 !important;}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(255,255,255,.97),rgba(222,249,226,.94)) !important;border:1px solid rgba(81,160,100,.22) !important;box-shadow:0 14px 35px rgba(20,91,49,.10) !important;}
div[data-testid="stMetricValue"]{color:#087342 !important;}
[data-testid="stFileUploader"]{background:rgba(255,255,255,.88) !important;}
.stButton>button{background:linear-gradient(110deg,#087044,#13a45b,#79c96e) !important;color:#fff !important;border:1px solid rgba(255,255,255,.28) !important;box-shadow:0 10px 26px rgba(5,105,55,.24) !important;}
.stButton>button:hover{background:linear-gradient(110deg,#075d3a,#16a45c,#a0d979) !important;box-shadow:0 17px 34px rgba(5,105,55,.32) !important;}
.ambient-orb.one{background:radial-gradient(circle at 38% 38%,rgba(255,255,255,.46),rgba(170,255,185,.24) 42%,transparent 72%) !important;}
.ambient-orb.two{background:radial-gradient(circle at 55% 45%,rgba(255,225,158,.42),rgba(255,245,196,.20) 45%,transparent 72%) !important;}
.ambient-flower{
 opacity:.62 !important;
 background:
  radial-gradient(ellipse at 50% 19%,#fff0f5 0 15%,transparent 16%),
  radial-gradient(ellipse at 81% 43%,#ffb8d0 0 15%,transparent 16%),
  radial-gradient(ellipse at 68% 78%,#fff0f5 0 15%,transparent 16%),
  radial-gradient(ellipse at 32% 78%,#ffb8d0 0 15%,transparent 16%),
  radial-gradient(ellipse at 19% 43%,#fff0f5 0 15%,transparent 16%),
  radial-gradient(circle at 50% 50%,#f6ce62 0 11%,transparent 12%) !important;
 filter:drop-shadow(0 10px 18px rgba(62,104,50,.16)) !important;
}
.ambient-flower.b{opacity:.42 !important;}.ambient-flower.c{opacity:.48 !important;}
.info-card{background:linear-gradient(135deg,rgba(255,255,255,.98),rgba(224,250,228,.96)) !important;border:1px solid rgba(80,160,98,.30) !important;box-shadow:0 15px 34px rgba(17,100,54,.13) !important;}
.model-menu{background:linear-gradient(110deg,#075b38,#0e9a55,#54b96c) !important;box-shadow:0 15px 35px rgba(5,100,53,.20) !important;}
.success-wave{background:linear-gradient(110deg,#087344,#18a65d,#75c96e) !important;}
.footer-note{color:#527a60 !important;}
@media(max-width:700px){[data-testid="stMainBlockContainer"]{margin:.5rem .4rem 1rem !important;padding:1.2rem !important;border-radius:22px !important;}}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="ambient-scene" aria-hidden="true">
  <span class="ambient-orb one"></span>
  <span class="ambient-orb two"></span>
  <span class="ambient-orb three"></span>
  <span class="ambient-flower a"></span>
  <span class="ambient-flower b"></span>
  <span class="ambient-flower c"></span>
</div>
""", unsafe_allow_html=True)


HF_MODEL_REPO = "Kenirgi/flowerinsight-models"
IMG_SIZE = (224, 224)


# =====================================================
# MEMUAT MODEL DARI HUGGING FACE
# =====================================================

@st.cache_resource
def load_models():

    models = {}

    for filename, model_name in [
        ("resnet50.keras", "ResNet50"),
        ("mobilenetv2.keras", "MobileNetV2")
    ]:
        try:
            model_path = hf_hub_download(
                repo_id=HF_MODEL_REPO,
                filename=filename,
                repo_type="model"
            )

            models[model_name] = tf.keras.models.load_model(
                model_path,
                compile=False
            )

        except Exception as e:
            st.error(f"Gagal memuat {model_name}: {e}")
            models[model_name] = None

    return models


# =====================================================
# PREPROCESSING GAMBAR
# =====================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB").resize(IMG_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if model_name == "ResNet50":
        image_array = (
            tf.keras.applications.resnet50.preprocess_input(
                image_array.copy()
            )
        )

    else:
        image_array = (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array.copy()
            )
        )

    return np.expand_dims(image_array, axis=0)


# =====================================================
# PREDIKSI
# =====================================================

def predict_image(image, model, model_name):

    input_array = preprocess_image(
        image,
        model_name
    )

    probabilities = model.predict(
        input_array,
        verbose=0
    )[0]

    top_indices = np.argsort(
        probabilities
    )[-3:][::-1]

    results = []

    for index in top_indices:

        results.append({
            "category": int(index) + 1,
            "confidence": float(probabilities[index] * 100)
        })

    return results


# =====================================================
# GRAD-CAM RESNET50
# =====================================================

def generate_gradcam(image, model):

    base = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    conv_layer = next(
        layer for layer in reversed(base.layers)
        if isinstance(layer, tf.keras.layers.Conv2D)
    )

    feature_model = tf.keras.Model(
        inputs=base.input,
        outputs=[conv_layer.output, base.output]
    )

    img = image.convert("RGB").resize(IMG_SIZE)

    original = np.asarray(
        img,
        dtype=np.float32
    )

    x = tf.keras.applications.resnet50.preprocess_input(
        original.copy()
    )

    x = tf.convert_to_tensor(x[None, ...])

    with tf.GradientTape() as tape:

        conv_output, base_output = feature_model(
            x,
            training=False
        )

        predictions = base_output

        base_index = model.layers.index(base)

        for layer in model.layers[base_index + 1:]:
            predictions = layer(
                predictions,
                training=False
            )

        class_id = tf.argmax(predictions[0])
        class_score = predictions[:, class_id]

    gradients = tape.gradient(
        class_score,
        conv_output
    )

    if gradients is None:
        raise RuntimeError("Gradien Grad-CAM tidak ditemukan.")

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    cam = tf.reduce_sum(
        conv_output[0] * weights,
        axis=-1
    )

    cam = tf.maximum(cam, 0)

    cam = cam / (
        tf.reduce_max(cam) + 1e-8
    )

    cam = tf.image.resize(
        cam[..., tf.newaxis],
        IMG_SIZE
    ).numpy().squeeze()

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.imshow(original.astype(np.uint8))
    ax.imshow(cam, cmap="jet", alpha=0.4)
    ax.set_title(
        f"Grad-CAM - Kategori {int(class_id.numpy()) + 1}"
    )
    ax.axis("off")

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)
    buffer.seek(0)

    return buffer


# =====================================================
# TAMPILAN UTAMA
# =====================================================

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Botanical intelligence · Deep learning</div>
  <div class="hero-title">FlowerInsight AI</div>
  <div class="hero-copy">
    Kenali keindahan 102 kategori bunga dengan kecerdasan buatan.
    Bandingkan prediksi ResNet50 dan MobileNetV2, lalu jelajahi
    area perhatian model melalui visualisasi Grad-CAM.
  </div>
  <div class="hero-pill">✿ Oxford Flowers 102 &nbsp;·&nbsp; 2 AI Models &nbsp;·&nbsp; Explainable AI</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="model-menu">
  <strong>✿ JELAJAHI TEKNOLOGI FLOWERINSIGHT</strong><br>
  <span style="color:#d5f2dc;font-size:.9rem">Pilih salah satu teknologi untuk membaca fungsi dan perannya dalam aplikasi.</span>
</div>
""", unsafe_allow_html=True)

if "active_technology" not in st.session_state:
    st.session_state.active_technology = ""

menu1, menu2, menu3 = st.columns(3)
with menu1:
    if st.button("🌿 ResNet50", use_container_width=True):
        st.session_state.active_technology = "ResNet50"
with menu2:
    if st.button("🍃 MobileNetV2", use_container_width=True):
        st.session_state.active_technology = "MobileNetV2"
with menu3:
    if st.button("✨ Grad-CAM", use_container_width=True):
        st.session_state.active_technology = "Grad-CAM"

technology_info = {
    "ResNet50": ("ResNet50 — Model klasifikasi utama", "ResNet50 adalah arsitektur Convolutional Neural Network (CNN) dengan 50 lapisan. Residual connections membantu aliran informasi dan gradien selama pelatihan. Dalam FlowerInsight AI, model ini digunakan untuk memprediksi kategori bunga dari gambar."),
    "MobileNetV2": ("MobileNetV2 — Model ringan pembanding", "MobileNetV2 adalah arsitektur CNN yang dirancang lebih efisien dan ringan. Model ini menggunakan depthwise separable convolution dan inverted residual blocks sehingga cocok sebagai pembanding ResNet50 dari sisi performa klasifikasi dan efisiensi."),
    "Grad-CAM": ("Grad-CAM — Explainable AI", "Grad-CAM (Gradient-weighted Class Activation Mapping) membuat heatmap untuk menunjukkan area gambar yang paling berpengaruh terhadap prediksi model. Warna yang lebih menonjol menunjukkan area yang mendapat perhatian lebih besar, bukan penanda bahwa seluruh objek telah dipahami model.")
}

if st.session_state.active_technology:
    title, description = technology_info[st.session_state.active_technology]
    st.markdown(f'<div class="info-card"><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)

st.markdown('<div class="section-heading">✦ Ringkasan sistem</div>', unsafe_allow_html=True)

models = load_models()

col1, col2 = st.columns(2)

with col1:
    st.metric("Jumlah Kategori", "102")

with col2:
    st.metric("Model Deep Learning", "2")

st.markdown('<div class="section-heading">✦ Mulai analisis bunga</div>', unsafe_allow_html=True)
st.caption("Unggah foto bunga yang jelas untuk mendapatkan hasil klasifikasi dari kedua model.")

uploaded_file = st.file_uploader(
    "Pilih gambar bunga",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown('<div class="section-heading">✦ Pratinjau gambar</div>', unsafe_allow_html=True)

        st.image(
            image,
            caption="Gambar input",
            width=350
        )

        if st.button(
            "🔍 Analisis Gambar",
            type="primary",
            use_container_width=True
        ):

            available_models = {
                name: model
                for name, model in models.items()
                if model is not None
            }

            if not available_models:
                st.error("Tidak ada model yang berhasil dimuat.")

            else:

                results = {}

                with st.spinner("Sedang menganalisis gambar..."):

                    for model_name, model in available_models.items():

                        results[model_name] = predict_image(
                            image,
                            model,
                            model_name
                        )

                st.markdown("""
<div class="success-wave">
  <div class="petals"><i>🌸</i><i>✿</i><i>🌼</i><i>❀</i><i>🌸</i></div>
  <span>✦ ANALISIS BERHASIL! Hasil prediksi AI sudah siap ditampilkan.</span>
</div>
""", unsafe_allow_html=True)
                st.balloons()

                st.divider()
                st.markdown('<div class="section-heading">✦ Hasil prediksi AI</div>', unsafe_allow_html=True)

                columns = st.columns(len(results))

                for column, (model_name, predictions) in zip(
                    columns,
                    results.items()
                ):

                    with column:

                        st.subheader(model_name)

                        for i, prediction in enumerate(predictions):

                            st.markdown(
                                f"**Top {i + 1}: Kategori "
                                f"{prediction['category']}**"
                            )

                            st.progress(
                                min(
                                    prediction["confidence"] / 100,
                                    1.0
                                )
                            )

                            st.write(
                                f"Confidence: "
                                f"{prediction['confidence']:.2f}%"
                            )

                st.divider()
                st.markdown('<div class="section-heading">✦ Explainable AI · Grad-CAM</div>', unsafe_allow_html=True)

                resnet_model = models.get("ResNet50")

                if resnet_model is not None:

                    try:

                        with st.spinner("Membuat visualisasi Grad-CAM..."):

                            gradcam_image = generate_gradcam(
                                image,
                                resnet_model
                            )

                        st.image(
                            gradcam_image,
                            caption="Visualisasi Grad-CAM ResNet50",
                            width=500
                        )

                    except Exception as e:
                        st.warning(
                            f"Grad-CAM gagal dibuat: {e}"
                        )

                else:
                    st.info(
                        "Grad-CAM membutuhkan model ResNet50."
                    )

    except Exception as e:
        st.error(f"Gambar gagal diproses: {e}")


st.divider()

st.markdown('<div class="footer-note">FLOWERINSIGHT AI &nbsp;·&nbsp; Oxford Flowers 102 &nbsp;·&nbsp; ResNet50 &nbsp;·&nbsp; MobileNetV2 &nbsp;·&nbsp; Grad-CAM<br>Made for learning and exploration</div>', unsafe_allow_html=True)
