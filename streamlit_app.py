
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

/* Welcome-first dark platform polish */
.stApp{background:radial-gradient(ellipse at 75% 0%,#123d2b 0%,#071a13 43%,#04100c 100%) !important;}
[data-testid="stMainBlockContainer"]{background:transparent !important;border:0 !important;box-shadow:none !important;backdrop-filter:none !important;max-width:1450px !important;}
.page-hero .headline{color:#f1fff5 !important;}
.page-hero .subline{color:#9ab4a4 !important;}
.welcome-wrap{padding:2.6rem 0 1.4rem;animation:fadeIn .8s both;}
.welcome-eyebrow{color:#43e5a0;font-size:.74rem;font-weight:900;letter-spacing:2.5px;}
.welcome-title{font-family:'Playfair Display',Georgia,serif;font-size:clamp(2.4rem,5vw,4.4rem);line-height:1.12;font-weight:700;color:#f0fff5;margin:.8rem 0;}
.welcome-title span{color:#48e6a2;}
.welcome-copy{color:#9bb6a5;font-size:1rem;line-height:1.8;max-width:760px;}
.welcome-note{display:inline-block;margin-top:1rem;padding:.55rem .9rem;border-radius:30px;background:rgba(37,186,121,.10);border:1px solid rgba(66,230,160,.22);color:#aee9ca;font-size:.82rem;}
.choice-card{height:100%;min-height:185px;padding:1.25rem;border-radius:18px;background:linear-gradient(145deg,#102b20,#091b14);border:1px solid rgba(89,190,135,.18);box-shadow:0 14px 35px rgba(0,0,0,.18);transition:.28s;}
.choice-card:hover{transform:translateY(-5px);border-color:rgba(66,230,160,.55);box-shadow:0 18px 42px rgba(0,0,0,.28);}
.choice-icon{font-size:1.8rem;margin-bottom:.8rem;}
.choice-title{color:#edfff3;font-weight:800;font-size:1.05rem;margin-bottom:.45rem;}
.choice-copy{color:#8da999;font-size:.8rem;line-height:1.65;min-height:48px;}
.welcome-section{color:#eafff1;font-size:1.1rem;font-weight:800;margin:2rem 0 1rem;}
.welcome-button .stButton>button{min-height:46px;}

/* Smooth motion system: GPU-friendly transform/opacity only */
.stApp{background:radial-gradient(ellipse at 70% 0%,#123b2b 0%,#071a13 48%,#04100c 100%) !important;background-size:auto !important;animation:none !important;}
.stApp:before,.stApp:after{animation:petalFloat 28s ease-in-out infinite alternate !important;filter:none !important;opacity:.20 !important;will-change:transform,opacity;}
.stApp:after{animation-duration:36s !important;animation-direction:alternate-reverse !important;}
.ambient-scene,.ambient-orb,.ambient-flower{filter:none !important;will-change:transform,opacity;}
.ambient-orb.one{animation:orbFloatA 24s ease-in-out infinite alternate !important;}
.ambient-orb.two{animation:orbFloatB 29s ease-in-out infinite alternate !important;}
.ambient-orb.three{animation:orbFloatA 32s ease-in-out infinite alternate-reverse !important;}
.ambient-flower.a{animation:flowerFloatA 25s ease-in-out infinite !important;}
.ambient-flower.b{animation:flowerFloatB 31s ease-in-out infinite !important;}
.ambient-flower.c{animation:flowerFloatA 27s ease-in-out infinite reverse !important;}
.hero{animation:heroEnter .65s ease-out both !important;}
.hero:before{animation:orbit 48s linear infinite !important;}
.hero:after{animation:flowerSway 12s ease-in-out infinite !important;}
.page-hero,.welcome-wrap{animation:fadeUp .5s ease-out both !important;}
/* Informational cards stay static; only real buttons respond to clicks */
.choice-card,.panel,.info-card{animation:cardAppear .35s ease-out both !important;transition:none !important;transform:none !important;}
.choice-card:hover,.panel:hover,.info-card:hover{transform:none !important;box-shadow:inherit !important;}
div[data-testid="stMetric"]{animation:none !important;transition:none !important;transform:none !important;}
div[data-testid="stMetric"]:after{animation:none !important;}
.stButton>button{animation:none !important;transition:transform .14s ease-out,background-color .14s ease-out,border-color .14s ease-out !important;}
.stButton>button:hover{transform:translateY(-1px) !important;}
.stButton>button:active{transform:scale(.99) !important;}
[data-testid="stFileUploader"]{animation:fadeUp .45s ease-out both !important;transition:border-color .18s ease-out,background-color .18s ease-out !important;}
[data-testid="stImage"] img{animation:imageReveal .45s ease-out both !important;transition:transform .18s ease-out !important;}
[data-testid="stImage"] img:hover{transform:scale(1.008) !important;}
div[data-testid="stProgress"]>div>div{animation:none !important;}
@keyframes orbFloatA{0%,100%{transform:translate3d(0,0,0) scale(1);}50%{transform:translate3d(16px,-18px,0) scale(1.025);}}
@keyframes orbFloatB{0%,100%{transform:translate3d(0,0,0) scale(1);}50%{transform:translate3d(-18px,14px,0) scale(1.02);}}
@keyframes flowerFloatA{0%,100%{transform:translate3d(0,0,0) rotate(-4deg);}50%{transform:translate3d(10px,-15px,0) rotate(5deg);}}
@keyframes flowerFloatB{0%,100%{transform:translate3d(0,0,0) rotate(5deg);}50%{transform:translate3d(-12px,12px,0) rotate(-6deg);}}
@keyframes petalFloat{0%{transform:translate3d(0,0,0) rotate(0deg);}100%{transform:translate3d(12px,-18px,0) rotate(8deg);}}
@keyframes cardAppear{from{opacity:0;transform:translateY(8px);}to{opacity:1;transform:translateY(0);}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important;scroll-behavior:auto!important;}}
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
@st.cache_resource(show_spinner="Memuat model AI...", max_entries=1)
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

        category = int(index) + 1
        results.append({
            "category": category,
            "flower_name": flower_label(category),
            "confidence": float(probabilities[index] * 100)
        })

    return results


# Oxford Flowers 102 class names, ordered exactly as the dataset labels (1-based display).
FLOWER_NAMES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise",
    "monkshood", "globe thistle", "snapdragon", "colt's foot", "king protea",
    "spear thistle", "yellow iris", "globe-flower", "purple coneflower",
    "peruvian lily", "balloon flower", "giant white arum lily", "fire lily",
    "pincushion flower", "fritillary", "red ginger", "grape hyacinth",
    "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke",
    "sweet william", "carnation", "garden phlox", "love in the mist",
    "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower",
    "great masterwort", "siam tulip", "lenten rose", "barbeton daisy",
    "daffodil", "sword lily", "poinsettia", "bolero deep blue", "wallflower",
    "marigold", "buttercup", "oxeye daisy", "common dandelion", "petunia",
    "wild pansy", "primula", "sunflower", "pelargonium", "bishop of llandaff",
    "gaura", "geranium", "orange dahlia", "pink-yellow dahlia?",
    "cautleya spicata", "japanese anemone", "black-eyed susan", "silverbush",
    "californian poppy", "osteospermum", "spring crocus", "bearded iris",
    "windflower", "tree poppy", "gazania", "azalea", "water lily", "rose",
    "thorn apple", "morning glory", "passion flower", "lotus", "toad lily",
    "anthurium", "frangipani", "clematis", "hibiscus", "columbine",
    "desert-rose", "tree mallow", "magnolia", "cyclamen", "watercress",
    "canna lily", "hippeastrum", "bee balm", "ball moss", "foxglove",
    "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia",
    "blanket flower", "trumpet creeper", "blackberry lily"
]

# Common Indonesian names where a reliable everyday equivalent is available.
FLOWER_NAMES_ID = {
    1: "Primula merah muda", 4: "Kacang kapri manis", 5: "Marigold Inggris",
    6: "Lili harimau", 8: "Cendrawasih", 15: "Iris kuning",
    18: "Echinacea ungu", 24: "Jahe merah", 26: "Poppy",
    29: "Artichoke", 31: "Anyelir", 42: "Bakung",
    44: "Poinsettia", 47: "Marigold", 50: "Dandelion",
    51: "Petunia", 54: "Bunga matahari", 59: "Geranium",
    64: "Susan bermata hitam", 65: "Poppy California",
    73: "Azalea", 74: "Teratai air", 75: "Mawar",
    77: "Bunga markisa", 78: "Teratai", 82: "Anthurium",
    84: "Kembang sepatu", 88: "Magnolia", 89: "Cyclamen",
    92: "Kana", 97: "Bugenvil", 99: "Kembang sepatu kapas"
}

def flower_label(category):
    """Return the dataset class name and an Indonesian common name when available."""
    idx = int(category) - 1
    if idx < 0 or idx >= len(FLOWER_NAMES):
        return f"Unknown class {category}"
    english = FLOWER_NAMES[idx].title()
    indonesia = FLOWER_NAMES_ID.get(int(category))
    return f"{english} ({indonesia})" if indonesia else english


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
# SIDEBAR + NAVIGASI
# =====================================================

st.markdown("""
<style>
/* Dark intelligence-platform visual system */
:root{--bg:#06140f;--panel:#0b2119;--panel2:#102b20;--line:rgba(125,190,153,.15);--neon:#42e6a0;--muted:#8ba99a;}
.stApp{background:radial-gradient(ellipse at 72% 0%,#123e2b 0%,#071b13 42%,#04100c 100%) !important;color:#e8f5ed !important;font-family:'DM Sans',sans-serif;}
[data-testid="stHeader"]{background:rgba(4,17,12,.88)!important;backdrop-filter:blur(16px);}
[data-testid="stMainBlockContainer"]{max-width:1500px;padding:1.7rem 3rem 3rem;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#06140f,#081c14 65%,#06140f)!important;border-right:1px solid rgba(91,183,132,.16);}
[data-testid="stSidebar"] *{color:#dcefe3;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#8ba99a;}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.65rem .8rem;border-radius:11px;margin:.12rem 0;background:transparent;transition:.25s;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(49,196,128,.13);}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-weight:600;font-size:.9rem;}
h1,h2,h3{color:#effff4!important;letter-spacing:-.4px;}
p,span,label,.stCaption{color:#b3c9bc;}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(15,43,31,.96),rgba(8,29,21,.96));border:1px solid var(--line);border-radius:18px;padding:1.2rem 1.35rem;box-shadow:0 14px 35px rgba(0,0,0,.18);transition:.3s;animation:cardIn .6s both;}
[data-testid="stMetric"]:hover{transform:translateY(-5px);border-color:rgba(66,230,160,.45);box-shadow:0 16px 38px rgba(0,0,0,.28);}
[data-testid="stMetricLabel"]{color:#8ba99a!important;font-size:.76rem;text-transform:uppercase;letter-spacing:.8px;}
[data-testid="stMetricValue"]{color:#effff4!important;font-size:2rem;font-weight:800;}
.stButton>button{background:linear-gradient(110deg,#087a50,#16b879)!important;color:#effff4!important;border:1px solid rgba(86,237,167,.25)!important;border-radius:12px!important;font-weight:700;transition:.25s;box-shadow:0 8px 22px rgba(0,160,97,.13);}
.stButton>button:hover{transform:translateY(-3px);box-shadow:0 12px 28px rgba(0,200,120,.25);border-color:#42e6a0!important;}
[data-testid="stFileUploader"]{background:rgba(10,34,24,.8);border:1px dashed rgba(66,230,160,.42);border-radius:16px;padding:1rem;}
[data-testid="stFileUploader"] section{background:transparent;}
[data-testid="stImage"] img{border-radius:15px;border:1px solid rgba(100,200,145,.18);}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,#0e9b67,#42e6a0)!important;}
[data-testid="stProgress"]>div{background:#183a2a!important;}
[data-testid="stAlert"]{background:#10291e;border:1px solid var(--line);border-radius:13px;}
hr{border-color:rgba(125,190,153,.13)!important;}
.brand-lockup{display:flex;align-items:center;gap:10px;font-size:1.05rem;font-weight:800;color:#f1fff6;padding:.5rem 0 1.6rem;}
.brand-mark{display:grid;place-items:center;width:38px;height:38px;border-radius:12px;background:linear-gradient(145deg,#16d18a,#087b50);box-shadow:0 0 24px rgba(36,226,145,.2);font-size:1.25rem;}
.side-label{font-size:.67rem;letter-spacing:2px;font-weight:800;color:#688878!important;margin:1.2rem 0 .4rem;}
.side-foot{font-size:.72rem;color:#6f8d7d;line-height:1.8;border-top:1px solid var(--line);padding-top:1rem;margin-top:2rem;}
.topline{display:flex;justify-content:space-between;align-items:center;color:#8ba99a;font-size:.78rem;margin:.1rem 0 2.4rem;}
.online{border:1px solid rgba(66,230,160,.25);background:rgba(22,184,121,.09);color:#53e9a5;padding:.45rem .8rem;border-radius:30px;font-size:.7rem;font-weight:800;letter-spacing:.6px;}
.page-hero{padding:1.1rem 0 1.5rem;animation:fadeIn .7s both;}
.kicker{color:#45e4a0!important;font-size:.72rem;font-weight:800;letter-spacing:2.4px;text-transform:uppercase;}
.headline{font-family:'Playfair Display',Georgia,serif;font-size:clamp(2.3rem,4.6vw,3.65rem);font-weight:700;line-height:1.1;color:#f0fff5;margin:.7rem 0;}
.headline span{color:#43e7a1;}
.subline{color:#91aa9b;font-size:.94rem;line-height:1.7;max-width:720px;}
.panel{height:100%;background:linear-gradient(145deg,rgba(14,39,28,.96),rgba(8,25,18,.97));border:1px solid var(--line);border-radius:18px;padding:1.25rem 1.35rem;box-shadow:0 14px 35px rgba(0,0,0,.16);animation:cardIn .65s both;}
.panel-title{color:#eaf8ef;font-weight:800;font-size:.98rem;margin-bottom:.9rem;}
.panel-muted{color:#7f9b8b;font-size:.75rem;line-height:1.7;}
.panel-value{font-size:1.75rem;color:#effff4;font-weight:800;margin:.35rem 0;}
.green{color:#48e4a1!important;}
.status{float:right;color:#4ce6a2;font-size:.72rem;font-weight:800;}
.feature-row{display:flex;justify-content:space-between;gap:12px;padding:.9rem 0;border-bottom:1px solid rgba(125,190,153,.1);}
.feature-row:last-child{border:0;}
.feature-name{color:#d9eee1;font-weight:700;font-size:.85rem;}
.feature-detail{color:#7e9c8b;font-size:.72rem;margin-top:.3rem;}
.upload-panel{background:linear-gradient(145deg,rgba(11,43,29,.95),rgba(8,27,20,.98));border:1px solid rgba(66,230,160,.2);border-radius:20px;padding:1.2rem;}
.result-banner{padding:1rem 1.2rem;border:1px solid rgba(66,230,160,.28);background:linear-gradient(100deg,rgba(8,119,76,.24),rgba(19,177,112,.12));border-radius:14px;color:#eafff1;font-weight:800;animation:successIn .6s both;}
@keyframes fadeIn{from{opacity:0;transform:translateY(15px)}to{opacity:1;transform:translateY(0)}}
@keyframes cardIn{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
@keyframes successIn{0%{opacity:0;transform:scale(.96)}70%{transform:scale(1.015)}100%{opacity:1;transform:scale(1)}}
@media(max-width:800px){[data-testid="stMainBlockContainer"]{padding:1rem 1rem 2rem}.headline{font-size:2.2rem}}
</style>
""", unsafe_allow_html=True)

def navigate_to(target):
    # Callback runs before the next script rerun, so the radio state is safe to update here.
    st.session_state["nav_choice"] = target

with st.sidebar:
    st.markdown('<div class="brand-lockup"><span class="brand-mark">✿</span> FlowerInsight AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">Choose a destination</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Welcome", "Dashboard", "Flower Recognition", "Model Analysis", "ResNet50", "MobileNetV2", "Explainable AI"],
        index=0,
        key="nav_choice",
        label_visibility="collapsed"
    )
    tech_page = page
    st.markdown("""
    <div class="side-foot">
      <b style="color:#b9e8cf">FLOWERINSIGHT AI</b><br>
      Oxford Flowers 102 Dataset<br>
      Deep Learning Intelligence Platform<br><br>
      © 2026 FlowerInsight AI
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="topline"><span>Workspace / <b style="color:#dff8e8"> ' + page + ' </b></span><span class="online">● &nbsp; AI SYSTEM ONLINE</span></div>', unsafe_allow_html=True)

if page != "Welcome":
    st.button("← Kembali ke pilihan utama", key="global_back_welcome",
              on_click=navigate_to, args=("Welcome",))


def render_welcome():
    st.markdown("""
    <div class="welcome-wrap">
      <div class="welcome-eyebrow">✦ DEEP LEARNING · COMPUTER VISION · EXPLAINABLE AI</div>
      <div class="welcome-title">Selamat Datang di<br><span>FlowerInsight AI</span> 🌸</div>
      <div class="welcome-copy">Halo! Senang melihatmu di sini 😊<br>
      Yuk, jelajahi dunia bunga bersama Artificial Intelligence. Kamu bisa mencoba klasifikasi gambar bunga,
      mengenal dua model Deep Learning, melihat perbandingan performa, dan memahami cara kerja Grad-CAM.</div>
      <div class="welcome-note">✿ Oxford Flowers 102 &nbsp; · &nbsp; 8.189 images &nbsp; · &nbsp; 102 flower categories</div>
    </div>
    <div class="welcome-section">Mau mulai dari mana hari ini? ✨</div>
    """,unsafe_allow_html=True)

    choices=[
      ("🌼","Dashboard","Lihat ringkasan platform, dataset, dan status sistem.","Dashboard"),
      ("📷","Tes Identifikasi Bunga","Unggah foto bunga dan lihat hasil prediksi dua model AI.","Flower Recognition"),
      ("🧠","ResNet50","Kenali arsitektur ResNet50 dan hasil evaluasi model.","ResNet50"),
      ("🍃","MobileNetV2","Pelajari model CNN ringan dan hasil perbandingannya.","MobileNetV2"),
      ("🔍","Explainable AI · Grad-CAM","Pahami heatmap yang menjelaskan area perhatian model.","Explainable AI"),
      ("📊","Analisis Model","Bandingkan Accuracy, Precision, Recall, dan Macro-F1.","Model Analysis")
    ]
    for row_start in range(0,len(choices),3):
        cols=st.columns(3)
        for col,(icon,title,desc,target) in zip(cols,choices[row_start:row_start+3]):
            with col:
                st.markdown(f'<div class="choice-card"><div class="choice-icon">{icon}</div><div class="choice-title">{title}</div><div class="choice-copy">{desc}</div></div>',unsafe_allow_html=True)
                st.button(
                    "Mulai jelajahi →",
                    key="welcome_"+target,
                    use_container_width=True,
                    on_click=navigate_to,
                    args=(target,)
                )

def render_dashboard():
    st.markdown("""
    <div class="page-hero">
      <div class="kicker">✦ DEEP LEARNING · COMPUTER VISION · XAI</div>
      <div class="headline">Discover the<br><span>Intelligence of Flowers.</span></div>
      <div class="subline">Platform klasifikasi bunga berbasis Artificial Intelligence. Analisis gambar menggunakan ResNet50 dan MobileNetV2 dengan pendekatan Explainable AI.</div>
    </div>
    """, unsafe_allow_html=True)

    m1,m2,m3 = st.columns(3)
    with m1:
        st.markdown('<div class="panel"><div class="panel-muted">DATASET COLLECTION</div><div class="panel-value">8,189</div><div class="green" style="font-size:.75rem">● Image Samples</div></div>',unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="panel"><div class="panel-muted">FLOWER CATEGORIES</div><div class="panel-value">102</div><div class="green" style="font-size:.75rem">● Classification Classes</div></div>',unsafe_allow_html=True)
    with m3:
        st.markdown('<div class="panel"><div class="panel-muted">DEEP LEARNING MODELS</div><div class="panel-value">02</div><div class="green" style="font-size:.75rem">● ResNet50 + MobileNetV2</div></div>',unsafe_allow_html=True)

    st.write("")
    left,right = st.columns([1.25,1])
    with left:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">✿ Flower Recognition <span class="status">IMAGE ANALYSIS</span></div>
          <div class="panel-muted">Unggah gambar bunga pada menu Flower Recognition untuk memulai klasifikasi menggunakan dua model AI.</div>
          <div style="height:18px"></div>
          <div style="border:1px dashed rgba(66,230,160,.32);border-radius:14px;padding:2rem;text-align:center;background:rgba(24,110,72,.08)">
            <div style="font-size:2.4rem">🌸</div>
            <div style="color:#dff8e8;font-weight:800;margin:.5rem">Ready to recognize</div>
            <div class="panel-muted">102 flower classes · JPG / PNG</div>
          </div>
        </div>
        """,unsafe_allow_html=True)
        if st.button("Open Flower Recognition →",use_container_width=True):
            st.session_state["flower_nav"]="Flower Recognition"
            st.rerun()
    with right:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">System Overview <span class="status">LIVE STATUS</span></div>
          <div class="feature-row"><div><div class="feature-name">ResNet50 Architecture</div><div class="feature-detail">Deep residual learning architecture</div></div><b class="green">READY ●</b></div>
          <div class="feature-row"><div><div class="feature-name">MobileNetV2 Architecture</div><div class="feature-detail">Efficient lightweight CNN architecture</div></div><b class="green">READY ●</b></div>
          <div class="feature-row"><div><div class="feature-name">Grad-CAM Explainability</div><div class="feature-detail">Visual model attention heatmap</div></div><b class="green">READY ●</b></div>
        </div>
        """,unsafe_allow_html=True)

def render_recognition():
    models = load_models()
    st.markdown('<div class="kicker">✦ COMPUTER VISION · IMAGE CLASSIFICATION</div><h1>Flower Recognition</h1><p class="subline">Unggah gambar bunga untuk membandingkan prediksi ResNet50 dan MobileNetV2 serta melihat interpretasi Grad-CAM.</p>',unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload flower image",type=["jpg","jpeg","png"])
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            left,right = st.columns([.9,1.1])
            with left:
                st.image(image,caption="Input image",use_container_width=True)
            with right:
                st.markdown('<div class="panel"><div class="panel-title">Image details</div><div class="feature-row"><span class="feature-name">Format</span><span class="panel-muted">JPG / PNG</span></div><div class="feature-row"><span class="feature-name">Image size</span><span class="panel-muted">'+str(image.size[0])+' × '+str(image.size[1])+'</span></div><div class="feature-row"><span class="feature-name">Input size</span><span class="panel-muted">224 × 224</span></div><div class="feature-row"><span class="feature-name">Target classes</span><span class="panel-muted">102 categories</span></div></div>',unsafe_allow_html=True)
            if st.button("✦ Analyze Flower Image",use_container_width=True):
                available_models={n:m for n,m in models.items() if m is not None}
                if not available_models:
                    st.error("Model belum berhasil dimuat.")
                else:
                    results={}
                    with st.spinner("AI sedang menganalisis gambar..."):
                        for name,model in available_models.items():
                            results[name]=predict_image(image,model,name)
                    st.markdown('<div class="result-banner">✦ ANALYSIS COMPLETE — Prediksi berhasil dihasilkan.</div>',unsafe_allow_html=True)
                    st.balloons()
                    st.write("")
                    cols=st.columns(len(results))
                    for col,(name,preds) in zip(cols,results.items()):
                        with col:
                            st.markdown(f'<div class="panel"><div class="panel-title">{name} · TOP 3 PREDICTIONS</div>',unsafe_allow_html=True)
                            for idx,pred in enumerate(preds):
                                st.markdown(f"**Top {idx+1}: {pred['flower_name']}**")
                                st.caption(f"Kategori dataset: {pred['category']}")
                                st.progress(min(pred["confidence"]/100,1.0))
                                st.caption(f"Confidence: {pred['confidence']:.2f}%")
                            st.markdown("</div>",unsafe_allow_html=True)
                    st.write("")
                    st.markdown('<div class="panel-title">Explainable AI · Grad-CAM (ResNet50)</div>',unsafe_allow_html=True)
                    resnet=models.get("ResNet50")
                    if resnet is not None:
                        try:
                            with st.spinner("Generating Grad-CAM heatmap..."):
                                cam=generate_gradcam(image,resnet)
                            st.image(cam,caption="Grad-CAM overlay — area perhatian model ResNet50",width=520)
                        except Exception as e:
                            st.warning(f"Grad-CAM gagal dibuat: {e}")
        except Exception as e:
            st.error(f"Gambar gagal diproses: {e}")

def render_model_analysis():
    st.markdown('<div class="kicker">✦ MODEL PERFORMANCE · EVALUATION</div><h1>Model Analysis</h1><p class="subline">Perbandingan performa model berdasarkan hasil evaluasi pada dataset pengujian.</p>',unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="panel"><div class="panel-title">ResNet50</div><div class="panel-value">73.95%</div><div class="green">Test Accuracy</div><p class="panel-muted">Macro Precision 72.11% · Macro Recall 75.60% · Macro F1 72.19%</p></div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="panel-title">MobileNetV2</div><div class="panel-value">63.44%</div><div class="green">Test Accuracy</div><p class="panel-muted">Macro Precision 62.39% · Macro Recall 64.76% · Macro F1 61.09%</p></div>',unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="panel-title">Performance comparison</div>',unsafe_allow_html=True)
    st.dataframe({
        "Metric":["Accuracy","Macro Precision","Macro Recall","Macro F1"],
        "ResNet50":[73.95,72.11,75.60,72.19],
        "MobileNetV2":[63.44,62.39,64.76,61.09]
    },use_container_width=True,hide_index=True)

def render_technology(name):
    info={
      "ResNet50":("RESIDUAL NETWORK · 50 LAYERS","ResNet50","ResNet50 merupakan arsitektur Convolutional Neural Network dengan 50 lapisan. Residual connections membantu aliran informasi dan gradien selama proses pembelajaran. Pada FlowerInsight AI, ResNet50 digunakan untuk klasifikasi gambar bunga."),
      "MobileNetV2":("LIGHTWEIGHT CNN · EFFICIENT INFERENCE","MobileNetV2","MobileNetV2 adalah arsitektur CNN yang dirancang efisien untuk komputasi lebih ringan. Arsitektur ini menggunakan depthwise separable convolution dan inverted residual blocks. Dalam proyek ini, MobileNetV2 menjadi model pembanding ResNet50."),
      "Explainable AI":("MODEL INTERPRETABILITY · VISUAL EXPLANATION","Grad-CAM","Gradient-weighted Class Activation Mapping menghasilkan heatmap yang membantu menunjukkan area gambar yang paling berpengaruh terhadap prediksi model. Pada proyek ini, Grad-CAM diterapkan pada ResNet50 untuk membantu interpretasi hasil klasifikasi.")
    }
    kicker,title,desc=info[name]
    st.markdown(f'<div class="kicker">✦ {kicker}</div><h1>{title}</h1><p class="subline">{desc}</p>',unsafe_allow_html=True)
    if name in ("ResNet50","MobileNetV2"):
        metrics = {
            "ResNet50": {"Accuracy":73.95,"Macro Precision":72.11,"Macro Recall":75.60,"Macro F1":72.19},
            "MobileNetV2": {"Accuracy":63.44,"Macro Precision":62.39,"Macro Recall":64.76,"Macro F1":61.09}
        }
        selected = metrics[name]
        st.markdown('<div class="welcome-section">Hasil evaluasi pada data test 📈</div>',unsafe_allow_html=True)
        k1,k2,k3,k4=st.columns(4)
        for col,(label,value) in zip((k1,k2,k3,k4),selected.items()):
            with col:
                st.metric(label,value=f"{value:.2f}%")
        st.write("")
        st.markdown('<div class="panel-title">Ringkasan performa model</div>',unsafe_allow_html=True)
        st.bar_chart({"Skor (%)":selected},y="Skor (%)",x_label="Metrik evaluasi",y_label="Persentase",height=300)
        st.markdown(
            '<div class="panel"><div class="panel-title">Interpretasi hasil</div>'
            + ( '<p class="panel-muted">ResNet50 memperoleh accuracy 73.95% dan Macro-F1 72.19%. Pada pengujian ini, ResNet50 memiliki skor lebih tinggi dibanding MobileNetV2 pada keempat metrik yang ditampilkan.</p>' if name=="ResNet50" else '<p class="panel-muted">MobileNetV2 memperoleh accuracy 63.44% dan Macro-F1 61.09%. Model ini menjadi pembanding yang lebih ringan, tetapi skor evaluasinya pada pengujian ini berada di bawah ResNet50.</p>' )
            + '<p class="panel-muted">Angka merupakan hasil evaluasi test yang dicatat untuk proyek FlowerInsight AI; bukan confidence dari satu gambar yang diunggah.</p></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown('<div class="panel"><div class="panel-title">How to read Grad-CAM</div><div class="feature-row"><span class="feature-name">Heatmap colors</span><span class="panel-muted">Show relative attention intensity</span></div><div class="feature-row"><span class="feature-name">Overlay</span><span class="panel-muted">Combines heatmap with original image</span></div><div class="panel-muted">Grad-CAM is an interpretation aid, not proof that every highlighted region is causally responsible for the prediction.</div></div>',unsafe_allow_html=True)

if page=="Welcome":
    render_welcome()
elif page=="Dashboard":
    render_dashboard()
elif page=="Flower Recognition":
    render_recognition()
elif page=="Model Analysis":
    render_model_analysis()
else:
    render_technology(tech_page)

st.markdown('<div class="side-foot" style="text-align:center;margin-top:3rem">FLOWERINSIGHT AI · OXFORD FLOWERS 102 · RESNET50 · MOBILENETV2 · GRAD-CAM</div>',unsafe_allow_html=True)
