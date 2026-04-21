
\"\"\"
app.py  —  Fashion AI Supply Chain & Brand Intelligence
=======================================================
Run:  streamlit run app.py
\"\"\"
from __future__ import annotations
import io, logging, warnings
from pathlib import Path
import numpy as np, pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="Fashion AI — Supply Chain Intelligence",
    page_icon="👗", layout="wide",
    initial_sidebar_state="expanded",
)

from utils import (
    load_models, models_status, validate,
    eng_sales, eng_inventory, eng_social,
    tfidf_keywords, trend_scores, brand_visibility,
    predict_demand_30d, predict_risk_batch, generate_insights, fmt_num,
    chart_sales, chart_forecast, chart_sentiment,
    chart_keywords, chart_risk_pie, chart_competitor, chart_bvi,
    RISK_COLORS,
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(\"\"\"
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:#0b0b12;color:#e2e0f0;}
.stApp{background:#0b0b12;}
[data-testid="stSidebar"]{background:#100f1e;border-right:1px solid #1e1d34;}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{
    font-family:'DM Serif Display',serif;color:#a78bfa;font-size:0.95rem;
    letter-spacing:.06em;text-transform:uppercase;}
.app-header{background:linear-gradient(135deg,#1a0533,#0f0f1e 60%,#001a2e);
    border-bottom:1px solid #2d2060;padding:2rem 2.5rem 1.5rem;margin:-4rem -2rem 2rem;}
.app-header h1{font-family:'DM Serif Display',serif;font-size:2.3rem;color:#fff;margin:0 0 .3rem;}
.app-header .sub{font-size:.88rem;color:#a78bfa;letter-spacing:.12em;text-transform:uppercase;}
.kpi{background:#13122a;border:1px solid #1e1d34;border-radius:12px;
     padding:1.2rem 1.4rem;position:relative;overflow:hidden;}
.kpi::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
     background:linear-gradient(90deg,#7c3aed,#a78bfa,#60a5fa);}
.kpi .lbl{font-size:.7rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:#8b8aab;margin-bottom:.4rem;}
.kpi .val{font-family:'DM Serif Display',serif;font-size:1.9rem;color:#e2e0f0;line-height:1;}
.kpi .dlt{font-size:.75rem;color:#a78bfa;margin-top:.3rem;}
.sec{font-family:'DM Serif Display',serif;font-size:1.25rem;color:#e2e0f0;
     border-left:3px solid #7c3aed;padding-left:.8rem;margin:1.5rem 0 1rem;}
.ins{border-radius:10px;padding:1rem 1.2rem;margin-bottom:.7rem;border-left:3px solid;}
.ins.success{background:#0d2e1a;border-color:#22c55e;}
.ins.warning{background:#2a1e0a;border-color:#f59e0b;}
.ins.danger {background:#2a0d0d;border-color:#ef4444;}
.ins.info   {background:#0d1a2e;border-color:#60a5fa;}
.ins .ititle{font-weight:600;font-size:.88rem;color:#e2e0f0;}
.ins .ibody {font-size:.82rem;color:#a0a0c0;margin-top:.3rem;line-height:1.6;}
.chip{display:inline-block;padding:2px 10px;border-radius:20px;
      font-size:.72rem;font-weight:600;font-family:'JetBrains Mono',monospace;}
.chip-ok{background:#14401e;color:#4ade80;border:1px solid #22c55e;}
.chip-no{background:#3a1a0a;color:#fb923c;border:1px solid #f59e0b;}
[data-testid="stFileUploader"]{border:1px dashed #2d2060!important;
    border-radius:8px!important;background:#0f0e20!important;}
[data-testid="stTabs"] button{font-weight:500;letter-spacing:.03em;font-size:.83rem;}
[data-testid="stTabs"] button[aria-selected="true"]{color:#a78bfa!important;border-bottom-color:#7c3aed!important;}
</style>\"\"\", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
_DEFAULTS = dict(models=None, sales_df=None, inventory_df=None, social_df=None,
                 competitor_df=None, products_df=None, forecast_df=None,
                 inv_risk_df=None, daily_sent=pd.DataFrame(), kw_df=pd.DataFrame(),
                 bvi_df=pd.DataFrame(), insights=[])
for k,v in _DEFAULTS.items():
    if k not in st.session_state: st.session_state[k]=v

# ── Load models once ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models…")
def _load(): return load_models()
if st.session_state["models"] is None:
    st.session_state["models"] = _load()
MODELS = st.session_state["models"]
AVAIL  = models_status(MODELS)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👗 Fashion AI")
    st.caption("Supply Chain Intelligence v1.0")
    st.divider()

    st.markdown("### 🤖 Model Status")
    for k,lbl in [("forecast","Demand Model"),("risk","Risk Classifier"),
                   ("scaler","Scaler"),("vectorizer","TF-IDF Vectorizer")]:
        ok=AVAIL.get(k,False)
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;'>"
            f"<span style='font-size:.8rem;color:#a0a0c0;'>{lbl}</span>"
            f"<span class='chip {'chip-ok' if ok else 'chip-no'}'>{'LOADED' if ok else 'MISSING'}</span></div>",
            unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📂 Upload Your Datasets")
    st.caption("All processing happens in the browser — nothing is stored.")

    def _up(label, key, ds_name, cleaner=None, extra=None):
        f = st.file_uploader(label, type="csv", key=f"up_{key}")
        if f:
            try:
                df = pd.read_csv(f)
                ok, miss = validate(df, ds_name)
                if miss: st.warning(f"Missing columns: {miss}")
                if cleaner: df = cleaner(df)
                if extra and st.session_state.get(extra) is not None:
                    df = cleaner(df) if cleaner else df
                st.session_state[f"{key}_df"] = df
                st.success(f"✅ {df.shape[0]:,} rows")
            except Exception as e: st.error(str(e))

    _up("sales.csv",             "sales",      "sales",            eng_sales)
    _up("inventory.csv",         "inventory",  "inventory")
    _up("social_posts.csv",      "social",     "social_posts",     eng_social)
    _up("competitor_prices.csv", "competitor", "competitor_prices")
    _up("products.csv",          "products",   "products")

    # Re-run engineering on inventory after both dfs exist
    if st.session_state["inventory_df"] is not None and st.session_state["sales_df"] is not None:
        if "stock_gap" not in st.session_state["inventory_df"].columns:
            st.session_state["inventory_df"] = eng_inventory(
                st.session_state["inventory_df"], st.session_state["sales_df"])

    st.divider()
    col1,col2 = st.columns(2)
    if col1.button("🔮 Forecast", use_container_width=True):
        if st.session_state["sales_df"] is None:
            st.sidebar.error("Upload sales.csv first.")
        else:
            with st.spinner("Running forecast…"):
                st.session_state["forecast_df"] = predict_demand_30d(
                    MODELS, st.session_state["sales_df"])
            st.sidebar.success("Done!")

    if col2.button("💡 Insights", use_container_width=True):
        with st.spinner("Generating…"):
            st.session_state["insights"] = generate_insights(
                sales=st.session_state["sales_df"],
                forecast=st.session_state["forecast_df"],
                inv_risk=st.session_state["inv_risk_df"],
                bvi=st.session_state["bvi_df"],
                kw=st.session_state["kw_df"],
                competitor=st.session_state["competitor_df"],
                daily_sent=st.session_state["daily_sent"])

    if st.button("🧠 Run Full NLP Analysis", use_container_width=True):
        if st.session_state["social_df"] is not None:
            with st.spinner("Running NLP pipeline…"):
                sdf = st.session_state["social_df"]
                kw  = tfidf_keywords(sdf["text"].tolist(), MODELS)
                sdf = trend_scores(sdf)
                st.session_state["social_df"] = sdf
                st.session_state["kw_df"] = kw
                daily = (sdf.groupby("date")
                           .agg(avg_sent=("trend_score","mean"),
                                total_eng=("engagement","sum"))
                           .reset_index())
                st.session_state["daily_sent"] = daily
                if st.session_state["products_df"] is not None:
                    brands = st.session_state["products_df"]["brand"].dropna().unique().tolist()
                else:
                    brands = ["Zara","H&M","Shein","Uniqlo","Nike"]
                st.session_state["bvi_df"] = brand_visibility(sdf, brands)
            st.sidebar.success("NLP done!")
        else:
            st.sidebar.error("Upload social_posts.csv first.")

    if st.button("📦 Run Inventory Risk", use_container_width=True):
        if st.session_state["inventory_df"] is not None and st.session_state["sales_df"] is not None:
            with st.spinner("Analysing risk…"):
                st.session_state["inv_risk_df"] = predict_risk_batch(
                    MODELS, st.session_state["inventory_df"], st.session_state["sales_df"])
            st.sidebar.success("Done!")
        else:
            st.sidebar.error("Upload inventory.csv + sales.csv.")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(\"\"\"
<div class='app-header'>
  <h1>👗 AI Supply Chain & Brand Intelligence</h1>
  <div class='sub'>Fashion Retail · Multi-Modal Deep Learning · Real-Time Intelligence</div>
</div>\"\"\", unsafe_allow_html=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────
sdf   = st.session_state["sales_df"]
fdf   = st.session_state["forecast_df"]
irdf  = st.session_state["inv_risk_df"]

rev   = float(sdf["revenue"].sum())   if sdf  is not None else 0
units = int(sdf["units_sold"].sum())  if sdf  is not None else 0
fc30  = int(fdf["predicted_units"].sum()) if fdf is not None and not fdf.empty else 0
nso   = int((irdf["risk_label"]=="STOCKOUT_RISK").sum()) \
        if irdf is not None and not irdf.empty and "risk_label" in irdf.columns else 0

c1,c2,c3,c4 = st.columns(4)
def kpi(col,lbl,val,dlt=""):
    col.markdown(f"<div class='kpi'><div class='lbl'>{lbl}</div>"
                 f"<div class='val'>{val}</div><div class='dlt'>{dlt}</div></div>",
                 unsafe_allow_html=True)
kpi(c1,"Total Revenue",    f"₹{fmt_num(rev)}",   "Historical")
kpi(c2,"Units Sold",        fmt_num(units),         "All time")
kpi(c3,"Forecast 30d",     f"{fmt_num(fc30)} units","Model output")
kpi(c4,"Stockout Alerts",   str(nso), "⚠️ Reorder needed" if nso>0 else "✅ All safe")
st.markdown("<br>",unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
T = st.tabs(["📈 Sales","🔮 Forecast","💬 NLP / Social","📦 Inventory",
             "🏷️ Competitor","💡 Insights","🔍 Live Risk Predictor"])

# ── Tab 0: Sales ──────────────────────────────────────────────────────────────
with T[0]:
    st.markdown("<div class='sec'>Historical Sales Analysis</div>",unsafe_allow_html=True)
    if sdf is not None and not sdf.empty:
        ca,cb = st.columns(2)
        with ca: st.plotly_chart(chart_sales(sdf), use_container_width=True)
        with cb:
            cat = sdf.groupby("category")["units_sold"].sum().sort_values(ascending=True).reset_index()
            import plotly.express as px
            st.plotly_chart(px.bar(cat,x="units_sold",y="category",orientation="h",
                template="plotly_dark",color="units_sold",color_continuous_scale="Purples",
                title="Sales by Category"),use_container_width=True)
        with st.expander("📋 Raw Data"):
            st.dataframe(sdf.sort_values("date",ascending=False).head(300),use_container_width=True)
    else:
        st.info("⬅️ Upload **sales.csv** from the sidebar.")

# ── Tab 1: Forecast ───────────────────────────────────────────────────────────
with T[1]:
    st.markdown("<div class='sec'>30-Day Demand Forecast</div>",unsafe_allow_html=True)
    if not AVAIL.get("forecast"):
        st.warning("forecast_model.pkl not found. Place it in models/ and restart.")
    elif fdf is not None and not fdf.empty:
        st.plotly_chart(chart_forecast(sdf, fdf), use_container_width=True)
        m1,m2,m3 = st.columns(3)
        m1.metric("Total (30d)",  f"{fc30:,} units")
        m2.metric("Daily Avg",    f"{fc30//30:,} units/day")
        peak = fdf.loc[fdf["predicted_units"].idxmax()]
        m3.metric("Peak Day", pd.Timestamp(peak["date"]).strftime("%d %b"))
        csv = fdf.to_csv(index=False).encode()
        st.download_button("⬇️ Download Forecast CSV", csv, "forecast_30d.csv","text/csv")
    else:
        st.info("Click **🔮 Forecast** in the sidebar after uploading sales.csv.")

# ── Tab 2: NLP / Social ───────────────────────────────────────────────────────
with T[2]:
    st.markdown("<div class='sec'>Social Media NLP Intelligence</div>",unsafe_allow_html=True)
    socdf = st.session_state["social_df"]
    if socdf is not None and not socdf.empty:
        cc1,cc2,cc3 = st.columns(3)
        cc1.metric("Total Posts", f"{len(socdf):,}")
        cc2.metric("Total Engagement", fmt_num(float(socdf["engagement"].sum())))
        cc3.metric("Unique Dates", str(socdf["date"].nunique()))

        ds = st.session_state["daily_sent"]
        if not ds.empty:
            st.plotly_chart(chart_sentiment(ds), use_container_width=True)

        kw = st.session_state["kw_df"]
        if not kw.empty:
            cl,cr = st.columns([2,1])
            with cl: st.plotly_chart(chart_keywords(kw), use_container_width=True)
            with cr:
                st.markdown("**Top Keywords**")
                for _,r in kw.head(10).iterrows():
                    pct = int(r["score"]/kw["score"].max()*100)
                    st.markdown(f"`{r['keyword']}` <span style='color:#a78bfa;font-size:.75rem;'>{r['score']:.4f}</span>",unsafe_allow_html=True)
                    st.progress(pct)

        bv = st.session_state["bvi_df"]
        if not bv.empty:
            st.markdown("<div class='sec'>Brand Visibility Index</div>",unsafe_allow_html=True)
            st.plotly_chart(chart_bvi(bv), use_container_width=True)

        if st.button("Run NLP (or re-run)"):
            st.info("Use the **🧠 Run Full NLP Analysis** button in the sidebar.")
    else:
        st.info("⬅️ Upload **social_posts.csv** and click **🧠 Run Full NLP Analysis**.")

# ── Tab 3: Inventory ──────────────────────────────────────────────────────────
with T[3]:
    st.markdown("<div class='sec'>Inventory Risk Intelligence</div>",unsafe_allow_html=True)
    irdf2 = st.session_state["inv_risk_df"]
    if irdf2 is not None and not irdf2.empty and "risk_label" in irdf2.columns:
        cp,ct = st.columns([1,2])
        with cp: st.plotly_chart(chart_risk_pie(irdf2), use_container_width=True)
        with ct:
            st.markdown("<div class='sec'>High-Risk SKUs</div>",unsafe_allow_html=True)
            dc = [c for c in ["product_id","warehouse","stock_level","reorder_point",
                               "days_stock","risk_label","stockout_p","overstock_p"]
                  if c in irdf2.columns]
            st.dataframe(irdf2.sort_values("stockout_p",ascending=False).head(20)[dc],
                         use_container_width=True)
    elif st.session_state["inventory_df"] is None:
        st.info("⬅️ Upload **inventory.csv** + **sales.csv** then click **📦 Run Inventory Risk**.")
    else:
        st.info("Click **📦 Run Inventory Risk** in the sidebar.")

# ── Tab 4: Competitor ─────────────────────────────────────────────────────────
with T[4]:
    st.markdown("<div class='sec'>Competitor Price Intelligence</div>",unsafe_allow_html=True)
    cdf = st.session_state["competitor_df"]
    if cdf is not None and not cdf.empty:
        if "date" in cdf.columns: cdf["date"] = pd.to_datetime(cdf["date"],errors="coerce")
        st.plotly_chart(chart_competitor(cdf), use_container_width=True)
        if "date" in cdf.columns:
            import plotly.express as px
            st.plotly_chart(px.line(
                cdf.groupby(["date","competitor_name"])["price"].mean().reset_index(),
                x="date",y="price",color="competitor_name",
                title="Price Trend Over Time",template="plotly_dark"),
                use_container_width=True)
    else:
        st.info("⬅️ Upload **competitor_prices.csv**.")

# ── Tab 5: Insights ───────────────────────────────────────────────────────────
with T[5]:
    st.markdown("<div class='sec'>AI Business Intelligence Report</div>",unsafe_allow_html=True)
    ins = st.session_state["insights"]
    if not ins:
        st.info("👈 Click **💡 Insights** in the sidebar after uploading datasets.")
    else:
        for i in ins:
            st.markdown(
                f"<div class='ins {i['sev']}'>"
                f"<span style='font-size:1.1rem'>{i['icon']}</span> "
                f"<span class='ititle'>{i['title']}</span>"
                f"<div class='ibody'>{i['body']}</div></div>",
                unsafe_allow_html=True)

# ── Tab 6: Live Risk Predictor ────────────────────────────────────────────────
with T[6]:
    st.markdown("<div class='sec'>Single SKU Live Risk Predictor</div>",unsafe_allow_html=True)
    with st.form("risk_form"):
        c1,c2 = st.columns(2)
        pid  = c1.text_input("Product ID", "P001")
        wh   = c2.text_input("Warehouse",  "WH1")
        stk  = c1.number_input("Stock Level",      value=150, min_value=0)
        rop  = c2.number_input("Reorder Point",    value=50,  min_value=0)
        ltd  = c1.number_input("Lead Time (days)", value=7,   min_value=1)
        ads  = c2.number_input("Avg Daily Sales",  value=12.0,min_value=0.0)
        sub  = st.form_submit_button("⚡ Predict Risk", use_container_width=True)
    if sub:
        if not AVAIL.get("risk"):
            st.error("risk_model.pkl not found.")
        else:
            from utils import predict_risk_batch, eng_inventory, RISK_COLORS
            row = pd.DataFrame([dict(product_id=pid,warehouse=wh,stock_level=float(stk),
                                     reorder_point=float(rop),lead_time_days=float(ltd))])
            sale_proxy = pd.DataFrame([dict(product_id=pid,units_sold=float(ads),revenue=float(ads)*500)])
            res = predict_risk_batch(MODELS, row, sale_proxy)
            if not res.empty and "risk_label" in res.columns:
                r   = res.iloc[0]
                col = RISK_COLORS.get(r["risk_label"],"#6b7280")
                st.markdown(f"<div style='background:#13122a;border-left:4px solid {col};"
                            f"border-radius:12px;padding:1.5rem;margin-top:1rem;'>"
                            f"<div style='font-size:1.8rem;color:{col};font-family:serif;'>{r['risk_label']}</div>"
                            f"<div style='color:#8b8aab;font-size:.85rem;'>Product: <b style=color:#e2e0f0>{pid}</b></div>"
                            f"</div>",unsafe_allow_html=True)
                m1,m2,m3 = st.columns(3)
                m1.metric("Days of Stock",   round(r.get("days_stock",0),1))
                m2.metric("Stockout Prob",   f"{r.get('stockout_p',0):.1%}")
                m3.metric("Overstock Prob",  f"{r.get('overstock_p',0):.1%}")

st.divider()
st.markdown("<div style='text-align:center;color:#3d3c5c;font-size:.75rem;"
            "font-family:monospace;padding:.5rem;'>"
            "Fashion AI Supply Chain Intelligence · PyTorch · XGBoost · DistilBERT · Streamlit"
            "</div>",unsafe_allow_html=True)
