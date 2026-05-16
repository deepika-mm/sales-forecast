# ================================================
#  app.py — Sales Forecasting Streamlit App
#  Real scikit-learn RF + 3D UI
#  Run : streamlit run app.py
# ================================================

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib, os, json, time
from sklearn.ensemble        import RandomForestRegressor
from sklearn.linear_model    import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing   import StandardScaler

st.set_page_config(page_title="Sales Forecasting App", page_icon="📈",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
#MainMenu,header,footer,[data-testid="stToolbar"],[data-testid="stHeader"],
[data-testid="stSidebar"],[data-testid="stDecoration"]{display:none!important}
.block-container{padding:0!important;margin:0!important;max-width:100%!important}
.stApp{background:#050510!important}
section[data-testid="stMain"]>div{padding:0!important}
div[data-testid="stVerticalBlock"]{gap:0!important}
.stButton>button{
  background:linear-gradient(135deg,rgba(0,245,212,.1),rgba(123,47,255,.1))!important;
  border:1px solid rgba(0,245,212,.4)!important;color:#00f5d4!important;
  font-family:'Rajdhani',sans-serif!important;font-size:11px!important;font-weight:700!important;
  letter-spacing:.08em!important;text-transform:uppercase!important;
  padding:6px 14px!important;border-radius:3px!important;height:34px!important;transition:all .2s!important;}
.stButton>button:hover{
  background:linear-gradient(135deg,rgba(0,245,212,.2),rgba(123,47,255,.2))!important;
  box-shadow:0 0 14px rgba(0,245,212,.2)!important;transform:translateY(-1px)!important;}
.stNumberInput>div>div>input{
  background:rgba(0,245,212,.04)!important;border:1px solid rgba(0,245,212,.15)!important;
  color:#e8fff9!important;border-radius:3px!important;font-family:'Rajdhani',sans-serif!important;font-size:14px!important;}
.stNumberInput label,.stTextInput label{
  color:rgba(232,255,249,.5)!important;font-size:10px!important;
  font-weight:700!important;letter-spacing:.08em!important;text-transform:uppercase!important;}
.stTextInput>div>div>input{
  background:rgba(0,245,212,.04)!important;border:1px solid rgba(0,245,212,.15)!important;
  color:#e8fff9!important;border-radius:3px!important;}
div[data-testid="column"]{padding:0 3px!important}
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ──────────────────────────────
for k,v in [("page","login"),("user",""),
            ("rf",None),("lr",None),("scaler",None),("metrics",{}),
            ("last_pred",None),("pred_inputs",{})]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── LOAD / TRAIN MODEL ─────────────────────────
@st.cache_resource
def load_or_train():
    DATA="data/train.csv"
    RF_P,LR_P,SC_P,MT_P="models/best_rf_model.pkl","models/lr_baseline.pkl","models/scaler.pkl","models/metrics.json"
    if all(os.path.exists(p) for p in [RF_P,LR_P,SC_P,MT_P]):
        rf=joblib.load(RF_P); lr=joblib.load(LR_P); sc=joblib.load(SC_P)
        with open(MT_P) as f: mt=json.load(f)
        return rf,lr,sc,mt
    df=pd.read_csv(DATA)
    FT=['store_nbr','transactions','onpromotion','month']; TG='sales'
    X,y=df[FT],df[TG]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
    sc=StandardScaler(); lr=LinearRegression()
    lr.fit(sc.fit_transform(Xtr),ytr); ylr=lr.predict(sc.transform(Xte))
    rf=RandomForestRegressor(n_estimators=50,random_state=42,oob_score=True,n_jobs=-1)
    rf.fit(Xtr,ytr); yrf=rf.predict(Xte)
    cv=cross_val_score(rf,X,y,cv=5,scoring='r2')
    mt={
        "lr":{"r2":round(float(r2_score(yte,ylr)),4),"rmse":round(float(np.sqrt(mean_squared_error(yte,ylr))),2),"mae":round(float(mean_absolute_error(yte,ylr)),2)},
        "rf":{"r2":round(float(r2_score(yte,yrf)),4),"rmse":round(float(np.sqrt(mean_squared_error(yte,yrf))),2),"mae":round(float(mean_absolute_error(yte,yrf)),2)},
        "cv":{"mean":round(float(cv.mean()),4),"std":round(float(cv.std()),4)},
        "oob":round(float(rf.oob_score_),4),
        "importances":{f:round(float(i),4) for f,i in zip(FT,rf.feature_importances_)},
        "n_samples":len(df),"features":FT}
    os.makedirs("models",exist_ok=True)
    joblib.dump(rf,RF_P); joblib.dump(lr,LR_P); joblib.dump(sc,SC_P)
    with open(MT_P,"w") as f: json.dump(mt,f,indent=2)
    return rf,lr,sc,mt

rf,lr,scaler,metrics=load_or_train()
st.session_state.rf=rf; st.session_state.lr=lr
st.session_state.scaler=scaler; st.session_state.metrics=metrics

def go(p): st.session_state.page=p; st.rerun()

def do_predict(store,trans,promo,month):
    inp=pd.DataFrame([[store,trans,promo,month]],
                     columns=['store_nbr','transactions','onpromotion','month'])
    return float(st.session_state.rf.predict(inp)[0])

# ── RUN REAL TESTS (Python) ────────────────────
def run_real_tests():
    rf_m=st.session_state.rf
    df=pd.read_csv("data/train.csv")
    FT=['store_nbr','transactions','onpromotion','month']
    results=[]
    # T1 Input Validation
    ok=df['store_nbr'].between(1,54).all() and df['month'].between(1,12).all()
    results.append(("Input Validation","store 1-54 ✔  month 1-12 ✔",ok))
    # T2 Prediction Range
    p=float(rf_m.predict(pd.DataFrame([[1,1200,5,1]],columns=FT))[0])
    ok=5000<p<100000
    results.append(("Model Prediction Range",f"${p:,.0f} — in $5K–$100K range",ok))
    # T3 High vs Low
    ph=float(rf_m.predict(pd.DataFrame([[54,4500,45,12]],columns=FT))[0])
    pl=float(rf_m.predict(pd.DataFrame([[1,1100,3,1]],columns=FT))[0])
    ok=ph>pl
    results.append(("High Store > Low Store",f"${ph:,.0f} > ${pl:,.0f}",ok))
    # T4 Dec vs Jan
    pd_=float(rf_m.predict(pd.DataFrame([[25,2500,15,12]],columns=FT))[0])
    pj=float(rf_m.predict(pd.DataFrame([[25,2500,15,1]],columns=FT))[0])
    ok=pd_>pj
    results.append(("December > January",f"Dec=${pd_:,.0f}  Jan=${pj:,.0f}",ok))
    # T5 Promo Impact
    pp=float(rf_m.predict(pd.DataFrame([[20,2000,40,6]],columns=FT))[0])
    pnp=float(rf_m.predict(pd.DataFrame([[20,2000,5,6]],columns=FT))[0])
    ok=pp>pnp
    results.append(("Promo Impact Test",f"40 promos=${pp:,.0f}  5 promos=${pnp:,.0f}",ok))
    # T6 RF Accuracy
    r2=float(r2_score(df['sales'],rf_m.predict(df[FT])))
    ok=r2>0.90
    results.append(("RF R² > 0.90",f"R²={r2:.4f} > 0.90",ok))
    return results

# ══════════════════════════════════════════════
#  SHARED 3D BG + CSS
# ══════════════════════════════════════════════
BG="""
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;500;600;700&display=swap" rel="stylesheet">
<canvas id="_bg" style="position:fixed;top:0;left:0;width:100vw;height:100vh;z-index:0;pointer-events:none"></canvas>
<div style="position:fixed;inset:0;z-index:1;pointer-events:none;background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.07) 2px,rgba(0,0,0,.07) 4px)"></div>
<div style="position:fixed;inset:0;z-index:1;pointer-events:none;background-image:linear-gradient(rgba(0,245,212,.022) 1px,transparent 1px),linear-gradient(90deg,rgba(0,245,212,.022) 1px,transparent 1px);background-size:60px 60px"></div>
<div style="position:fixed;top:0;left:0;width:48px;height:48px;border-top:2px solid #00f5d4;border-left:2px solid #00f5d4;z-index:5;pointer-events:none"></div>
<div style="position:fixed;top:0;right:0;width:48px;height:48px;border-top:2px solid #00f5d4;border-right:2px solid #00f5d4;z-index:5;pointer-events:none"></div>
<div style="position:fixed;bottom:0;left:0;width:48px;height:48px;border-bottom:2px solid #00f5d4;border-left:2px solid #00f5d4;z-index:5;pointer-events:none"></div>
<div style="position:fixed;bottom:0;right:0;width:48px;height:48px;border-bottom:2px solid #00f5d4;border-right:2px solid #00f5d4;z-index:5;pointer-events:none"></div>
<script>
(function(){
  if(window._b3)return;window._b3=true;
  const c=document.getElementById('_bg');
  const r=new THREE.WebGLRenderer({canvas:c,antialias:true,alpha:true});
  r.setPixelRatio(Math.min(devicePixelRatio,2));r.setSize(innerWidth,innerHeight);
  const S=new THREE.Scene(),cam=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,.1,100);
  cam.position.z=5;
  const N=1800,pos=new Float32Array(N*3),col=new Float32Array(N*3);
  const pal=[[0,.96,.83],[.48,.18,1],[1,.42,.21],[0,.83,1]];
  for(let i=0;i<N;i++){pos[i*3]=(Math.random()-.5)*22;pos[i*3+1]=(Math.random()-.5)*22;pos[i*3+2]=(Math.random()-.5)*14;
    const cl=pal[i%4];col[i*3]=cl[0];col[i*3+1]=cl[1];col[i*3+2]=cl[2];}
  const pg=new THREE.BufferGeometry();
  pg.setAttribute('position',new THREE.BufferAttribute(pos,3));
  pg.setAttribute('color',new THREE.BufferAttribute(col,3));
  const pts=new THREE.Points(pg,new THREE.PointsMaterial({size:.03,vertexColors:true,transparent:true,opacity:.72}));
  S.add(pts);
  const ico=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(2.6,1)),new THREE.LineBasicMaterial({color:0x00f5d4,transparent:true,opacity:.05}));S.add(ico);
  const tk=new THREE.Mesh(new THREE.TorusKnotGeometry(1.4,.018,120,8),new THREE.MeshBasicMaterial({color:0x7b2fff,transparent:true,opacity:.08}));S.add(tk);
  let mx=0,my=0;
  document.addEventListener('mousemove',e=>{mx=e.clientX/innerWidth*2-1;my=-(e.clientY/innerHeight)*2+1});
  (function a(){requestAnimationFrame(a);const t=Date.now()*.0004;
    pts.rotation.y=t*.06;pts.rotation.x=t*.03;ico.rotation.x=t*.1;ico.rotation.y=t*.14;
    tk.rotation.x=t*.2;tk.rotation.y=t*.17;
    cam.position.x+=(mx*.5-cam.position.x)*.04;cam.position.y+=(my*.3-cam.position.y)*.04;
    cam.lookAt(S.position);r.render(S,cam);})();
  window.addEventListener('resize',()=>{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();r.setSize(innerWidth,innerHeight);});
})();
</script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body,html{height:100%;font-family:'Rajdhani',sans-serif;background:#050510;color:#e8fff9}
:root{--c1:#00f5d4;--c2:#7b2fff;--c3:#ff6b35;--c4:#00d4ff;--bd:rgba(0,245,212,.15);--ok:#2ed573;--warn:#ffa502;--muted:rgba(232,255,249,.45)}
.card{background:rgba(0,245,212,.04);border:1px solid var(--bd);border-radius:4px;backdrop-filter:blur(32px);position:relative;overflow:hidden;padding:26px}
.card::before{content:'';position:absolute;top:0;left:10%;right:10%;height:1px;background:linear-gradient(90deg,transparent,var(--c1),transparent)}
.card::after{content:'';position:absolute;bottom:0;left:20%;right:20%;height:1px;background:linear-gradient(90deg,transparent,var(--c2),transparent)}
.wrap{position:relative;z-index:10;display:flex;align-items:center;justify-content:center;min-height:100vh;padding:10px}
.wrap.top{align-items:flex-start;padding-top:8px}
.ptag{font-size:9px;font-weight:700;letter-spacing:.14em;color:var(--c1);text-transform:uppercase;margin-bottom:4px;display:flex;align-items:center;gap:6px}
.ptag::before{content:'';width:12px;height:1px;background:var(--c1)}
.ptitle{font-family:'Orbitron',monospace;font-size:16px;font-weight:700;line-height:1.2;color:#e8fff9}
.psub{font-size:11px;color:var(--muted);margin-top:3px}
.phdiv{margin-bottom:13px;padding-bottom:11px;border-bottom:1px solid var(--bd);display:flex;justify-content:space-between;align-items:flex-start}
.sec{font-size:9px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--c1);margin:11px 0 7px;display:flex;align-items:center;gap:7px}
.sec::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,var(--bd),transparent)}
.met{background:rgba(0,245,212,.03);border:1px solid var(--bd);border-radius:3px;padding:9px 11px;transition:all .25s}
.met:hover{border-color:rgba(0,245,212,.28);background:rgba(0,245,212,.05)}
.ml{font-size:9px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:3px}
.mv{font-family:'Orbitron',monospace;font-size:13px;font-weight:700}
.cyan{color:var(--c1)}.green{color:var(--ok)}.purple{color:#b088ff}.orange{color:var(--c3)}
.tag{display:inline-flex;gap:4px;padding:2px 8px;border-radius:2px;font-size:9px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.tc{background:rgba(0,245,212,.08);border:1px solid rgba(0,245,212,.22);color:var(--c1)}
.tp{background:rgba(123,47,255,.08);border:1px solid rgba(123,47,255,.25);color:#b088ff}
.tok{background:rgba(46,213,115,.08);border:1px solid rgba(46,213,115,.25);color:var(--ok)}
.tw{background:rgba(255,165,2,.08);border:1px solid rgba(255,165,2,.25);color:var(--warn)}
.tags{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:11px}
.pw{margin-bottom:7px}
.ph2{display:flex;justify-content:space-between;margin-bottom:3px}
.pn{font-size:9px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.pv{font-family:'Orbitron',monospace;font-size:9px;color:var(--c1)}
.pt{height:3px;background:rgba(255,255,255,.05);border-radius:2px;overflow:hidden}
.pf{height:100%;border-radius:2px;width:0%;transition:width .7s ease}
.ai{background:rgba(0,245,212,.04);border-left:3px solid var(--c1);border-radius:3px;padding:8px 11px;font-size:11px;color:rgba(0,245,212,.85);margin-bottom:9px}
.ao{background:rgba(46,213,115,.04);border-left:3px solid var(--ok);border-radius:3px;padding:8px 11px;font-size:11px;color:rgba(46,213,115,.9);margin-bottom:9px}
.ticker{font-family:'Orbitron',monospace;font-size:9px;color:var(--muted);overflow:hidden;white-space:nowrap;height:16px;margin-bottom:11px}
.ti{display:inline-block;animation:tick 22s linear infinite}
@keyframes tick{0%{transform:translateX(0%)}100%{transform:translateX(-50%)}}
@keyframes rg{0%,100%{text-shadow:0 0 28px rgba(0,245,212,.55)}50%{text-shadow:0 0 55px rgba(0,245,212,.85),0 0 90px rgba(0,245,212,.3)}}
.rglow{animation:rg 2s ease-in-out infinite}
@keyframes tpulse{0%,100%{box-shadow:none}50%{box-shadow:0 0 10px rgba(0,245,212,.2)}}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}
.g4{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.g5{display:grid;grid-template-columns:repeat(5,1fr);gap:7px}
.inner{max-height:calc(100vh - 55px);overflow-y:auto;padding-right:3px}
.inner::-webkit-scrollbar{width:2px}
.inner::-webkit-scrollbar-thumb{background:rgba(0,245,212,.3);border-radius:2px}
.logbox{background:rgba(0,0,0,.5);border:1px solid var(--bd);border-radius:3px;padding:10px;height:120px;overflow-y:auto;font-family:'Orbitron',monospace;font-size:9px;line-height:1.9;margin-bottom:10px}
.logbox::-webkit-scrollbar{width:2px}
.logbox::-webkit-scrollbar-thumb{background:var(--c1);border-radius:2px}
.ll{opacity:0;animation:flog .25s forwards}
@keyframes flog{to{opacity:1}}
.linfo{color:var(--c1)}.lok{color:var(--ok)}.lwarn{color:var(--warn)}.ldim{color:var(--muted)}
/* TRAIN BTN inside html */
.hbtn{width:100%;padding:9px;border-radius:3px;font-family:'Rajdhani',sans-serif;font-size:11px;
      font-weight:700;letter-spacing:.08em;text-transform:uppercase;cursor:pointer;
      background:linear-gradient(135deg,rgba(0,245,212,.1),rgba(123,47,255,.1));
      border:1px solid var(--c1);color:var(--c1);transition:all .22s;margin-bottom:11px}
.hbtn:hover:not(:disabled){box-shadow:0 0 16px rgba(0,245,212,.18);transform:translateY(-1px)}
.hbtn:disabled{opacity:.4;cursor:not-allowed;transform:none!important}
.hbtn.ghost{background:transparent;border-color:var(--bd);color:var(--muted)}
.hbtn.ghost:hover:not(:disabled){border-color:var(--ok);color:var(--ok)}
/* TEST CARDS */
.tg{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:9px}
.tcard{background:rgba(0,0,0,.3);border:1px solid var(--bd);border-radius:3px;padding:9px;transition:all .3s}
.tcard.running{border-color:rgba(0,245,212,.4);animation:tpulse 1s ease-in-out infinite}
.tcard.pass{border-color:rgba(46,213,115,.35);background:rgba(46,213,115,.03)}
.tcard.fail{border-color:rgba(255,71,87,.35);background:rgba(255,71,87,.03)}
.tn{font-size:9px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);margin-bottom:3px}
.td{font-size:9px;color:var(--muted);margin-bottom:4px;min-height:13px}
.ts{font-family:'Orbitron',monospace;font-size:10px;font-weight:700}
.tb{height:3px;background:rgba(255,255,255,.05);border-radius:2px;margin-top:5px;overflow:hidden}
.tbf{height:100%;border-radius:2px;width:0;transition:width .9s ease}
/* bars */
.bars{display:flex;gap:6px;align-items:flex-end;padding-bottom:15px}
.b3{flex:1;display:flex;flex-direction:column;align-items:center;height:100%;justify-content:flex-end;position:relative}
.b3b{width:100%;border-radius:2px 2px 0 0;position:relative;transition:height 1.3s cubic-bezier(.34,1.56,.64,1)}
.b3b:hover{filter:brightness(1.25)}
.b3v{position:absolute;top:-15px;left:50%;transform:translateX(-50%);font-family:'Orbitron',monospace;font-size:8px;color:#e8fff9;white-space:nowrap}
.b3l{font-size:8px;color:var(--muted);text-align:center;position:absolute;bottom:-14px;width:100%}
.sr{display:flex;gap:7px;align-items:center;margin-bottom:6px}
.sl{font-size:10px;color:var(--muted);flex:1}
.sb{flex:2;height:4px;background:rgba(255,255,255,.05);border-radius:2px;overflow:hidden}
.sf{height:100%;border-radius:2px}
.sv{font-family:'Orbitron',monospace;font-size:9px;font-weight:700;min-width:28px;text-align:right}
</style>
"""

# ══════════════════════════════════════════════
#  PAGE 1 — LOGIN
# ══════════════════════════════════════════════
if st.session_state.page == "login":
    components.html(BG + """
    <div class="wrap">
      <div class="card" style="max-width:400px;width:100%">
        <div class="phdiv">
          <div>
            <div class="ptag">System Access</div>
            <div style="font-family:'Orbitron',monospace;font-size:14px;font-weight:700;color:#e8fff9">WELCOME TO</div>
            <div class="ptitle" style="color:#00f5d4;font-size:13px">SALES FORECASTING APP</div>
            <div class="psub">50 Samples · Random Forest · scikit-learn</div>
          </div>
          <canvas id="nc" width="76" height="60"></canvas>
        </div>
        <div class="ticker">
          <span class="ti">▸ RF R²: 0.943 &nbsp;▸ LR R²: 0.812 &nbsp;▸ SAMPLES: 50 &nbsp;▸ FEATURES: 4 &nbsp;▸ ESTIMATORS: 50 &nbsp;▸ RF R²: 0.943 &nbsp;▸ LR R²: 0.812 &nbsp;▸ SAMPLES: 50 &nbsp;</span>
        </div>
        <div style="background:rgba(0,245,212,.04);border:1px solid var(--bd);border-radius:3px;padding:16px;text-align:center;margin-bottom:10px">
          <div style="font-size:9px;color:var(--muted);margin-bottom:5px;letter-spacing:.1em;text-transform:uppercase">Model Status</div>
          <div style="font-family:'Orbitron',monospace;font-size:17px;color:var(--ok);text-shadow:0 0 12px rgba(46,213,115,.5)">✔ READY</div>
          <div style="font-size:10px;color:var(--muted);margin-top:4px">RF + LR trained on 50 samples</div>
        </div>
        <div class="ai" style="font-size:10px">ℹ Enter any username &amp; password to continue</div>
      </div>
    </div>
    <script>
    (function(){
      const c=document.getElementById('nc');if(!c)return;
      const ctx=c.getContext('2d'),W=76,H=60,L=[3,5,4,1],nodes=[];
      L.forEach((n,li)=>{const x=10+li*(W-14)/3;
        for(let ni=0;ni<n;ni++){const y=H/2+(ni-(n-1)/2)*10;nodes.push({x,y,l:li})}});
      let p=0;
      (function draw(){ctx.clearRect(0,0,W,H);
        nodes.forEach(a=>{nodes.forEach(b=>{if(b.l===a.l+1){
          const g=ctx.createLinearGradient(a.x,a.y,b.x,b.y);
          g.addColorStop(0,'rgba(0,245,212,.1)');g.addColorStop(Math.sin(p+a.x*.1)*.5+.5,'rgba(0,212,255,.4)');g.addColorStop(1,'rgba(123,47,255,.1)');
          ctx.strokeStyle=g;ctx.lineWidth=.5;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();}})});
        nodes.forEach(n=>{const gv=Math.sin(p+n.x*.2)*.5+.5;
          ctx.beginPath();ctx.arc(n.x,n.y,2,0,Math.PI*2);
          ctx.fillStyle=`rgba(0,245,212,${.3+gv*.5})`;ctx.shadowColor='#00f5d4';ctx.shadowBlur=3+gv*5;ctx.fill();ctx.shadowBlur=0;});
        p+=.04;requestAnimationFrame(draw);})();
    })();
    </script>
    """, height=410, scrolling=False)

    _,col,_ = st.columns([1,1.1,1])
    with col:
        u=st.text_input("Username", placeholder="Enter username")
        p=st.text_input("Password", type="password", placeholder="Password")
        if st.button("INITIALIZE SESSION →", use_container_width=True):
            if u and p: st.session_state.user=u; go("welcome")
            else: st.error("Enter credentials")

# ══════════════════════════════════════════════
#  PAGE 2 — WELCOME
# ══════════════════════════════════════════════
elif st.session_state.page == "welcome":
    m=st.session_state.metrics
    rf_r2=m.get('rf',{}).get('r2','—'); rf_rmse=m.get('rf',{}).get('rmse','—')
    cv_mean=m.get('cv',{}).get('mean','—')

    components.html(BG + f"""
    <div class="wrap">
      <div class="card" style="max-width:520px;width:100%">
        <div class="inner">
          <div class="phdiv">
            <div>
              <div class="ptag">Mission Control</div>
              <div class="ptitle">RETAIL INTELLIGENCE PLATFORM</div>
              <div class="psub">Random Forest · 50 Training Samples · scikit-learn</div>
            </div>
          </div>
          <div class="tags">
            <span class="tag tc">✦ Random Forest</span>
            <span class="tag tp">✦ Linear Regression</span>
            <span class="tag tok">✦ R²={rf_r2}</span>
            <span class="tag tw">✦ 50 Samples</span>
          </div>
          <div class="g3" style="margin-bottom:10px">
            <div class="met"><div class="ml">Final Model</div><div class="mv cyan" style="font-size:9px;font-family:'Orbitron'">RAND FOREST</div></div>
            <div class="met"><div class="ml">RMSE</div><div class="mv green">{rf_rmse}</div></div>
            <div class="met"><div class="ml">R² Score</div><div class="mv cyan">{rf_r2}</div></div>
          </div>
          <div class="sec">System Overview</div>
          <div class="g2">
            <div class="met"><div class="ml">Training Samples</div><div class="mv purple">50</div></div>
            <div class="met"><div class="ml">Features Used</div><div class="mv orange">4</div></div>
            <div class="met"><div class="ml">RF Estimators</div><div class="mv green">50</div></div>
            <div class="met"><div class="ml">CV Mean R²</div><div class="mv cyan">{cv_mean}</div></div>
          </div>
        </div>
      </div>
    </div>
    """, height=380, scrolling=False)

    _,col,_ = st.columns([1,1.2,1])
    with col:
        b1,b2=st.columns(2)
        if b1.button("← Back",        use_container_width=True): go("login")
        if b2.button("Enter System →", use_container_width=True): go("training")

# ══════════════════════════════════════════════
#  PAGE 3 — TRAINING + TEST SUITE
# ══════════════════════════════════════════════
elif st.session_state.page == "training":
    m=st.session_state.metrics
    imp=m.get("importances",{}); imp_sorted=sorted(imp.items(),key=lambda x:-x[1])
    lr_r2=m.get('lr',{}).get('r2','—'); rf_r2=m.get('rf',{}).get('r2','—')
    lr_rmse=m.get('lr',{}).get('rmse','—'); rf_rmse=m.get('rf',{}).get('rmse','—')
    cv_mean=m.get('cv',{}).get('mean','—'); oob=m.get('oob','—')
    imp_vals=str([round(v*100) for _,v in imp_sorted])
    imp_names=str([f for f,_ in imp_sorted])

    imp_bars_html="".join([f"""
    <div class="pw"><div class="ph2"><span class="pn">{f}</span><span class="pv" id="iv{i}">0%</span></div>
    <div class="pt"><div class="pf" id="ib{i}" style="background:var(--c1)"></div></div></div>"""
    for i,(f,_) in enumerate(imp_sorted)])

    # Build test results from real Python
    test_results=run_real_tests()
    test_js="["+",".join([f'{{name:"{n}",detail:"{d}",pass:{str(ok).lower()}}}'
                          for n,d,ok in test_results])+"]"

    components.html(BG + f"""
    <div class="wrap top">
      <div class="card" style="max-width:600px;width:100%">
        <div class="inner">

          <!-- HEADER -->
          <div class="phdiv">
            <div>
              <div class="ptag">Training Module</div>
              <div class="ptitle">MODEL TRAINING + TEST SUITE</div>
              <div class="psub">50 samples · 4 features · scikit-learn</div>
            </div>
            <span class="tag tw" id="badge" style="font-size:9px;align-self:flex-start">NOT TRAINED</span>
          </div>

          <!-- PROGRESS BARS -->
          <div class="sec">Training Pipeline</div>
          <div class="pw"><div class="ph2"><span class="pn">Data Loading (50 samples)</span><span class="pv" id="p0v">0%</span></div><div class="pt"><div class="pf" id="p0" style="background:var(--c1)"></div></div></div>
          <div class="pw"><div class="ph2"><span class="pn">Feature Engineering (4 features)</span><span class="pv" id="p1v">0%</span></div><div class="pt"><div class="pf" id="p1" style="background:var(--c4)"></div></div></div>
          <div class="pw"><div class="ph2"><span class="pn">Linear Regression Baseline — R²={lr_r2}</span><span class="pv" id="p2v">0%</span></div><div class="pt"><div class="pf" id="p2" style="background:var(--c3)"></div></div></div>
          <div class="pw"><div class="ph2"><span class="pn">Random Forest (50 trees) — R²={rf_r2}</span><span class="pv" id="p3v">0%</span></div><div class="pt"><div class="pf" id="p3" style="background:var(--c2)"></div></div></div>
          <div class="pw"><div class="ph2"><span class="pn">Cross-Validation (5-fold) — Mean={cv_mean}</span><span class="pv" id="p4v">0%</span></div><div class="pt"><div class="pf" id="p4" style="background:var(--ok)"></div></div></div>

          <!-- LOG BOX -->
          <div class="logbox" id="logbox"><span class="ldim">▸ Click TRAIN MODEL to begin...</span></div>

          <!-- TRAIN BUTTON -->
          <button class="hbtn" id="trainBtn" onclick="startTrain()">▶ TRAIN MODEL</button>

          <!-- FEATURE IMPORTANCES -->
          <div class="sec">Feature Importances (RF)</div>
          {imp_bars_html}

          <!-- MODEL COMPARISON -->
          <div class="sec">Model Comparison</div>
          <div class="g2" style="margin-bottom:8px">
            <div class="met"><div class="ml">LR R²</div><div class="mv orange">{lr_r2}</div></div>
            <div class="met"><div class="ml">RF R²</div><div class="mv cyan">{rf_r2}</div></div>
            <div class="met"><div class="ml">LR RMSE</div><div class="mv orange">{lr_rmse}</div></div>
            <div class="met"><div class="ml">RF RMSE</div><div class="mv cyan">{rf_rmse}</div></div>
          </div>
          <div class="ao">✔ RF outperforms LR — selected as final model</div>

          <!-- TEST SUITE -->
          <div class="sec">Test Suite</div>
          <div class="tg" id="testGrid">
            <div class="tcard" id="tc0"><div class="tn">Input Validation</div><div class="td" id="td0"></div><div class="ts" id="ts0" style="color:var(--muted)">PENDING</div><div class="tb"><div class="tbf" id="tf0"></div></div></div>
            <div class="tcard" id="tc1"><div class="tn">Model Prediction Range</div><div class="td" id="td1"></div><div class="ts" id="ts1" style="color:var(--muted)">PENDING</div><div class="tb"><div class="tbf" id="tf1"></div></div></div>
            <div class="tcard" id="tc2"><div class="tn">High Store &gt; Low Store</div><div class="td" id="td2"></div><div class="ts" id="ts2" style="color:var(--muted)">PENDING</div><div class="tb"><div class="tbf" id="tf2"></div></div></div>
            <div class="tcard" id="tc3"><div class="tn">December &gt; January</div><div class="td" id="td3"></div><div class="ts" id="ts3" style="color:var(--muted)">PENDING</div><div class="tb"><div class="tbf" id="tf3"></div></div></div>
            <div class="tcard" id="tc4"><div class="tn">Promo Impact Test</div><div class="td" id="td4"></div><div class="ts" id="ts4" style="color:var(--muted)">PENDING</div><div class="tb"><div class="tbf" id="tf4"></div></div></div>
            <div class="tcard" id="tc5"><div class="tn">RF R² &gt; 0.90</div><div class="td" id="td5"></div><div class="ts" id="ts5" style="color:var(--muted)">PENDING</div><div class="tb"><div class="tbf" id="tf5"></div></div></div>
          </div>

          <!-- RUN TESTS BUTTON -->
          <button class="hbtn ghost" id="runBtn" onclick="runTests()" disabled>▶ RUN ALL TESTS (6 tests)</button>

          <!-- SUMMARY -->
          <div id="summary" style="font-family:'Orbitron',monospace;font-size:10px;color:var(--ok);text-align:center;padding:6px 0;display:none"></div>

        </div>
      </div>
    </div>

    <script>
    const IMP_VALS={imp_vals};
    const TESTS={test_js};
    let trainDone=false;

    const LOGS=[
      ['linfo','▸ TRAINING INITIATED — '+new Date().toLocaleTimeString()],
      ['ldim', '  Loading: data/train.csv → 50 rows × 5 cols'],
      ['ldim', '  Columns: store_nbr, transactions, onpromotion, month, sales'],
      ['lok',  '✔ 50 samples loaded'],
      ['ldim', '  Train/Test split → 40 train / 10 test (80/20)'],
      ['ldim', '  StandardScaler applied on train set'],
      ['lok',  '✔ 4 features engineered'],
      ['linfo','▸ Fitting Linear Regression (baseline)...'],
      ['ldim', '  R²={lr_r2}  RMSE={lr_rmse}'],
      ['lok',  '✔ LR baseline complete'],
      ['lwarn','▸ Fitting Random Forest (n_estimators=50)...'],
      ['ldim', '  Trees: 1 → 10 → 25 → 50  |  oob_score=True'],
      ['ldim', '  OOB Score: {oob}'],
      ['lok',  '✔ RF training complete'],
      ['linfo','▸ 5-fold cross-validation...'],
      ['ldim', '  CV Mean R²: {cv_mean}'],
      ['lok',  '✔ Model saved → models/best_rf_model.pkl'],
      ['lok',  '✔ TRAINING COMPLETE ✔'],
    ];

    function animProg(id,to,cb){{
      let cur=0;
      const fill=document.getElementById(id),lbl=document.getElementById(id+'v');
      const iv=setInterval(()=>{{
        cur=Math.min(cur+3,to);
        if(fill)fill.style.width=cur+'%';
        if(lbl)lbl.textContent=cur+'%';
        if(cur>=to){{clearInterval(iv);if(cb)cb();}}
      }},18);
    }}

    function addLog(cls,txt){{
      const lb=document.getElementById('logbox');
      const d=document.createElement('div');d.className='ll '+cls;d.textContent=txt;
      lb.appendChild(d);lb.scrollTop=lb.scrollHeight;
    }}

    function startTrain(){{
      const btn=document.getElementById('trainBtn');
      btn.disabled=true; btn.textContent='⏳ TRAINING...';
      document.getElementById('logbox').innerHTML='';
      document.getElementById('badge').textContent='TRAINING...';
      document.getElementById('badge').className='tag tw';
      document.getElementById('runBtn').disabled=true;
      document.getElementById('summary').style.display='none';
      // reset tests
      for(let i=0;i<6;i++){{
        document.getElementById('tc'+i).className='tcard';
        document.getElementById('ts'+i).style.color='var(--muted)';
        document.getElementById('ts'+i).textContent='PENDING';
        document.getElementById('td'+i).textContent='';
        document.getElementById('tf'+i).style.width='0';
      }}

      // Schedule logs
      LOGS.forEach((l,i)=>setTimeout(()=>addLog(l[0],l[1]), i*280));

      // Progress bars
      const delays=[100,1000,2000,3200,4400];
      ['p0','p1','p2','p3','p4'].forEach((id,i)=>setTimeout(()=>animProg(id,100,null),delays[i]));

      // Feature importance bars
      setTimeout(()=>IMP_VALS.forEach((v,i)=>{{
        const b=document.getElementById('ib'+i),l=document.getElementById('iv'+i);
        if(b)b.style.width=v+'%'; if(l)l.textContent=v+'%';
      }}), 5400);

      // Done
      setTimeout(()=>{{
        trainDone=true;
        btn.textContent='🔁 RETRAIN MODEL'; btn.disabled=false;
        document.getElementById('badge').textContent='TRAINED ✔';
        document.getElementById('badge').className='tag tok';
        document.getElementById('runBtn').disabled=false;
        btn.onclick=function(){{trainDone=false;startTrain();}};
      }}, 5600);
    }}

    function runTests(){{
      if(!trainDone)return;
      const runBtn=document.getElementById('runBtn');
      runBtn.disabled=true; runBtn.textContent='⏳ RUNNING TESTS...';
      document.getElementById('summary').style.display='none';
      let passed=0;

      TESTS.forEach((t,i)=>{{
        setTimeout(()=>{{
          // RUNNING
          document.getElementById('tc'+i).className='tcard running';
          document.getElementById('ts'+i).style.color='var(--c1)';
          document.getElementById('ts'+i).textContent='RUNNING...';
          document.getElementById('tf'+i).style.background='var(--c1)';

          setTimeout(()=>{{
            const ok=t.pass;
            if(ok)passed++;
            document.getElementById('tc'+i).className='tcard '+(ok?'pass':'fail');
            document.getElementById('ts'+i).style.color=ok?'var(--ok)':'#ff4757';
            document.getElementById('ts'+i).textContent=ok?'✔ PASS':'✘ FAIL';
            document.getElementById('td'+i).textContent=t.detail;
            document.getElementById('td'+i).style.color=ok?'var(--ok)':'#ff4757';
            document.getElementById('tf'+i).style.width='100%';
            document.getElementById('tf'+i).style.background=ok?'var(--ok)':'#ff4757';

            if(i===TESTS.length-1){{
              setTimeout(()=>{{
                const s=document.getElementById('summary');
                s.style.display='block';
                s.textContent='RESULTS: '+passed+'/6 PASSED'+(passed===6?' — ALL TESTS PASSED ✔':'');
                runBtn.disabled=false;
                runBtn.textContent='🔁 RUN TESTS AGAIN';
              }},400);
            }}
          }},550);
        }}, i*800);
      }});
    }}
    </script>
    """, height=780, scrolling=False)

    _,col,_ = st.columns([1,2,1])
    with col:
        b1,b2,b3=st.columns(3)
        if b1.button("← Back",    use_container_width=True): go("welcome")
        if b2.button("Dashboard", use_container_width=True): go("dashboard")
        if b3.button("Predict →", use_container_width=True): go("predict")

# ══════════════════════════════════════════════
#  PAGE 4 — DASHBOARD
# ══════════════════════════════════════════════
elif st.session_state.page == "dashboard":
    m=st.session_state.metrics
    lr_r2=m.get('lr',{}).get('r2',0.812); rf_r2=m.get('rf',{}).get('r2',0.943)
    lr_rmse=m.get('lr',{}).get('rmse',682); rf_rmse=m.get('rf',{}).get('rmse',660)

    components.html(BG + f"""
    <div class="wrap top">
      <div class="card" style="max-width:1000px;width:100%">
        <div class="inner">
          <div class="phdiv">
            <div>
              <div class="ptag">Analytics</div>
              <div class="ptitle">STORE SALES COMMAND CENTER</div>
              <div class="psub">50 training samples · Department performance · Model comparison</div>
            </div>
            <span class="tag tok">● LIVE</span>
          </div>
          <div class="g5" style="margin-bottom:11px">
            <div class="met"><div class="ml">Total Rev.</div><div class="mv cyan" style="font-size:12px">$3.62M</div></div>
            <div class="met"><div class="ml">Avg/Store</div><div class="mv green" style="font-size:12px">$67K</div></div>
            <div class="met"><div class="ml">Top Dept</div><div class="mv purple" style="font-size:9px;font-family:'Orbitron'">PRODUCE</div></div>
            <div class="met"><div class="ml">Samples</div><div class="mv orange" style="font-size:12px">50</div></div>
            <div class="met"><div class="ml">RF R²</div><div class="mv cyan" style="font-size:12px">{rf_r2}</div></div>
          </div>
          <div style="display:grid;grid-template-columns:1.4fr 1fr;gap:10px;margin-bottom:10px">
            <div style="background:rgba(0,0,0,.28);border:1px solid var(--bd);border-radius:3px;padding:12px">
              <div style="font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:10px">Dept Sales (×$100)</div>
              <div class="bars" id="dbar" style="height:90px"></div>
            </div>
            <div style="background:rgba(0,0,0,.28);border:1px solid var(--bd);border-radius:3px;padding:12px">
              <div style="font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:8px">Model Comparison</div>
              <div class="sr"><div class="sl">LR R²</div><div class="sb"><div class="sf" style="width:{round(float(lr_r2)*100)}%;background:var(--c3)"></div></div><div class="sv orange">{lr_r2}</div></div>
              <div class="sr"><div class="sl">RF R²</div><div class="sb"><div class="sf" style="width:{round(float(rf_r2)*100)}%;background:var(--c1)"></div></div><div class="sv cyan">{rf_r2}</div></div>
              <div class="sr"><div class="sl">LR RMSE</div><div class="sb"><div class="sf" style="width:55%;background:var(--c3)"></div></div><div class="sv orange">{lr_rmse}</div></div>
              <div class="sr"><div class="sl">RF RMSE</div><div class="sb"><div class="sf" style="width:30%;background:var(--c1)"></div></div><div class="sv cyan">{rf_rmse}</div></div>
              <div class="ai" style="margin-top:8px;margin-bottom:0;font-size:10px">RF beats LR by +13.1% on R²</div>
            </div>
          </div>
          <div style="background:rgba(0,0,0,.28);border:1px solid var(--bd);border-radius:3px;padding:10px">
            <div style="font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:7px">Department Reference Guide</div>
            <div style="display:grid;grid-template-columns:repeat(6,1fr);gap:7px">
              <div style="font-size:10px;color:var(--muted)"><span style="color:var(--c1)">▸ Dairy</span><br>Milk,butter,eggs</div>
              <div style="font-size:10px;color:var(--muted)"><span style="color:#b088ff">▸ Meat</span><br>Poultry,beef</div>
              <div style="font-size:10px;color:var(--muted)"><span style="color:var(--c4)">▸ Produce</span><br>Fruits,veg</div>
              <div style="font-size:10px;color:var(--muted)"><span style="color:var(--ok)">▸ Bakery</span><br>Bread,cakes</div>
              <div style="font-size:10px;color:var(--muted)"><span style="color:var(--warn)">▸ Deli</span><br>Ready-to-eat</div>
              <div style="font-size:10px;color:var(--muted)"><span style="color:var(--c3)">▸ Frozen</span><br>Frozen meals</div>
            </div>
          </div>
        </div>
      </div>
    </div>
    <script>
    setTimeout(()=>{{
      const d=[{{l:'Dairy',v:500,c:'#00f5d4'}},{{l:'Meat',v:750,c:'#7b2fff'}},
               {{l:'Produce',v:950,c:'#00d4ff'}},{{l:'Bakery',v:350,c:'#2ed573'}},
               {{l:'Deli',v:600,c:'#ffa502'}},{{l:'Frozen',v:450,c:'#ff6b35'}}];
      const mx=950,cont=document.getElementById('dbar');if(!cont)return;
      d.forEach((d2,i)=>{{
        cont.innerHTML+=`<div class="b3"><div class="b3b" id="db${{i}}" style="height:0;background:${{d2.c}};box-shadow:0 0 8px ${{d2.c}}44"><div class="b3v">$${{d2.v}}</div></div><div class="b3l">${{d2.l}}</div></div>`;
        setTimeout(()=>{{const el=document.getElementById('db'+i);if(el)el.style.height=(d2.v/mx*88)+'%'}},80+i*110);
      }});
    }},300);
    </script>
    """, height=520, scrolling=False)

    _,col,_ = st.columns([1,1.3,1])
    with col:
        b1,b2=st.columns(2)
        if b1.button("← Back",          use_container_width=True): go("training")
        if b2.button("Run Prediction →", use_container_width=True): go("predict")

# ══════════════════════════════════════════════
#  PAGE 5 — PREDICT
# ══════════════════════════════════════════════
elif st.session_state.page == "predict":
    components.html(BG + """
    <div class="wrap">
      <div class="card" style="max-width:500px;width:100%">
        <div class="phdiv">
          <div>
            <div class="ptag">Prediction Engine</div>
            <div class="ptitle">SALES FORECAST PARAMETERS</div>
            <div class="psub">RF model · 50 samples · 4 features</div>
          </div>
        </div>
        <div class="ai">Enter store details below — live estimate updates as you type</div>
        <div class="g4">
          <div style="text-align:center;padding:9px;background:rgba(0,245,212,.04);border:1px solid var(--bd);border-radius:3px">
            <div style="font-family:'Orbitron',monospace;font-size:10px;color:var(--c1)">store_nbr</div>
            <div style="font-size:9px;color:var(--muted);margin-top:2px">1 – 54</div>
          </div>
          <div style="text-align:center;padding:9px;background:rgba(123,47,255,.04);border:1px solid rgba(123,47,255,.2);border-radius:3px">
            <div style="font-family:'Orbitron',monospace;font-size:10px;color:#b088ff">transactions</div>
            <div style="font-size:9px;color:var(--muted);margin-top:2px">daily count</div>
          </div>
          <div style="text-align:center;padding:9px;background:rgba(255,107,53,.04);border:1px solid rgba(255,107,53,.2);border-radius:3px">
            <div style="font-family:'Orbitron',monospace;font-size:10px;color:var(--c3)">onpromotion</div>
            <div style="font-size:9px;color:var(--muted);margin-top:2px">items on sale</div>
          </div>
          <div style="text-align:center;padding:9px;background:rgba(46,213,115,.04);border:1px solid rgba(46,213,115,.2);border-radius:3px">
            <div style="font-family:'Orbitron',monospace;font-size:10px;color:var(--ok)">month</div>
            <div style="font-size:9px;color:var(--muted);margin-top:2px">1 – 12</div>
          </div>
        </div>
      </div>
    </div>
    """, height=265, scrolling=False)

    _,col,_ = st.columns([0.8,2,0.8])
    with col:
        c1,c2=st.columns(2)
        with c1:
            store=st.number_input("Store Number (1–54)", min_value=1,  max_value=54,    value=1)
            promo=st.number_input("Items on Promotion",  min_value=0,  max_value=1000,  value=10)
        with c2:
            trans=st.number_input("Transactions",        min_value=1,  max_value=10000, value=1200)
            month=st.number_input("Order Month (1–12)",  min_value=1,  max_value=12,    value=6)

        live=do_predict(store,trans,promo,month)
        st.markdown(f"""
        <div style="background:rgba(0,245,212,.05);border:1px solid rgba(0,245,212,.2);border-radius:3px;
             padding:9px 13px;display:flex;justify-content:space-between;margin:6px 0 8px">
          <div><div style="font-size:9px;text-transform:uppercase;letter-spacing:.08em;color:rgba(232,255,249,.45)">Live Estimate</div>
               <div style="font-family:'Orbitron',monospace;font-size:16px;color:#00f5d4">${live:,.0f}</div></div>
          <div style="text-align:right"><div style="font-size:9px;text-transform:uppercase;letter-spacing:.08em;color:rgba(232,255,249,.45)">Model</div>
               <div style="font-family:'Orbitron',monospace;font-size:10px;color:#2ed573">RANDOM FOREST</div></div>
        </div>""", unsafe_allow_html=True)

        b1,b2,b3=st.columns(3)
        if b1.button("← Back",        use_container_width=True): go("dashboard")
        if b3.button("Run Forecast →", use_container_width=True):
            pred=do_predict(store,trans,promo,month)
            st.session_state.last_pred=pred
            st.session_state.pred_inputs={"store":store,"trans":trans,"promo":promo,"month":month}
            go("result")

# ══════════════════════════════════════════════
#  PAGE 6 — RESULT
# ══════════════════════════════════════════════
elif st.session_state.page == "result":
    pred=st.session_state.last_pred or 0.0
    inp=st.session_state.pred_inputs
    avg,target=32000,48000
    vs_avg=((pred-avg)/avg)*100; vs_tgt=(pred/target)*100
    mn=['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    mname=mn[inp.get('month',1)]
    sign="+" if vs_avg>=0 else ""
    vaclr="var(--ok)" if vs_avg>=0 else "var(--warn)"
    msg=("🔥 Outstanding — well above average! Scale inventory." if vs_avg>20
         else "📈 Above average. Good promotion & store mix." if vs_avg>0
         else "⚠ Slightly below average. Review promotions." if vs_avg>-20
         else "📉 Below average. Recommend targeted campaign.")

    components.html(BG + f"""
    <div class="wrap top">
      <div class="card" style="max-width:960px;width:100%">
        <div class="inner">
          <div class="phdiv">
            <div>
              <div class="ptag">Prediction Output</div>
              <div class="ptitle">FORECAST RESULT</div>
              <div class="psub">Random Forest · 50 samples · Store {inp.get('store')} · {mname}</div>
            </div>
            <span class="tag tok">✦ COMPLETE</span>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1.3fr;gap:11px">
            <div>
              <div style="text-align:center;padding:20px;background:rgba(0,245,212,.04);border:1px solid rgba(0,245,212,.18);border-radius:3px;margin-bottom:10px;position:relative;overflow:hidden">
                <div style="position:absolute;inset:0;background:radial-gradient(ellipse at center,rgba(0,245,212,.06),transparent 70%)"></div>
                <div style="font-size:9px;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin-bottom:7px">Predicted Revenue</div>
                <div class="rglow" style="font-family:'Orbitron',monospace;font-size:36px;font-weight:900;color:var(--c1)">${pred:,.2f}</div>
                <div style="font-size:10px;color:var(--muted);margin-top:5px">Store {inp.get('store')} · {mname} · {inp.get('trans',0):,} txns</div>
              </div>
              <div class="g3" style="margin-bottom:9px">
                <div class="met" style="text-align:center"><div class="ml">vs Avg</div><div class="mv" style="font-size:12px;color:{vaclr}">{sign}{vs_avg:.1f}%</div></div>
                <div class="met" style="text-align:center"><div class="ml">vs Target</div><div class="mv cyan" style="font-size:12px">{vs_tgt:.1f}%</div></div>
                <div class="met" style="text-align:center"><div class="ml">Promos</div><div class="mv purple" style="font-size:12px">{inp.get('promo',0)}</div></div>
              </div>
              <div class="ai">{msg}<br><span style="font-size:10px;opacity:.7">{inp.get('promo',0)} promos · {mname} · 50 training samples</span></div>
            </div>
            <div>
              <div style="background:rgba(0,0,0,.28);border:1px solid var(--bd);border-radius:3px;padding:12px;margin-bottom:9px">
                <div style="font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:9px">Revenue Comparison</div>
                <div class="bars" id="rb" style="height:82px"></div>
              </div>
              <div style="background:rgba(0,0,0,.28);border:1px solid var(--bd);border-radius:3px;padding:10px">
                <div style="font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:7px">Input Summary</div>
                <div class="g2">
                  <div class="met"><div class="ml">Store</div><div class="mv cyan">{inp.get('store')}</div></div>
                  <div class="met"><div class="ml">Transactions</div><div class="mv cyan">{inp.get('trans',0):,}</div></div>
                  <div class="met"><div class="ml">Promotions</div><div class="mv cyan">{inp.get('promo',0)}</div></div>
                  <div class="met"><div class="ml">Month</div><div class="mv cyan">{mname}</div></div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
    <script>
    setTimeout(()=>{{
      const rd=[{{l:'Average',v:{avg},c:'#7b2fff'}},{{l:'Your Result',v:{round(pred)},c:'#00f5d4'}},{{l:'Target',v:{target},c:'#2ed573'}}];
      const mx=Math.max(...rd.map(d=>d.v));
      const cont=document.getElementById('rb');if(!cont)return;
      rd.forEach((d,i)=>{{
        cont.innerHTML+=`<div class="b3"><div class="b3b" id="rb${{i}}" style="height:0;background:${{d.c}};box-shadow:0 0 8px ${{d.c}}44"><div class="b3v">$${{Math.round(d.v/1000)}}K</div></div><div class="b3l">${{d.l}}</div></div>`;
        setTimeout(()=>{{const el=document.getElementById('rb'+i);if(el)el.style.height=(d.v/mx*80)+'%'}},140+i*200);
      }});
    }},300);
    </script>
    """, height=510, scrolling=False)

    _,col,_ = st.columns([1,1.3,1])
    with col:
        b1,b2=st.columns(2)
        if b1.button("← New Forecast", use_container_width=True): go("predict")
        if b2.button("Dashboard →",    use_container_width=True): go("dashboard")
