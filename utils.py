"""
utils.py — Fashion AI Supply Chain Intelligence
Shared utilities: model loading, inference, feature engineering, charts, insights.
"""
from __future__ import annotations
import logging, warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib, numpy as np, pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")
logger = logging.getLogger("FashionAI.utils")

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

RISK_MAP    = {0: "SAFE", 1: "STOCKOUT_RISK", 2: "OVERSTOCK_RISK"}
RISK_COLORS = {"SAFE": "#22c55e", "STOCKOUT_RISK": "#ef4444", "OVERSTOCK_RISK": "#f59e0b"}
TEMPLATE    = "plotly_dark"
ACCENT      = "#a78bfa"

FORECAST_FEATS = ["price","sent_score","trend_score","comp_avg","dow","month","week"]
RISK_FEATS     = ["stock_level","reorder_point","lead_time_days","stock_gap",
                  "days_stock","stock_ratio","urgency","avg_daily","sales_std","total_rev"]
FASHION_TERMS  = ["hoodie","cargo","linen","korean","streetwear","vintage","oversized",
                  "aesthetic","outfit","fashion","style","trend","y2k","cottagecore"]

# ── Model loading ─────────────────────────────────────────────────────────────
@joblib.Memory(location=None).cache if False else lambda f: f
def load_models() -> Dict:
    m: Dict = {}
    for name, fname in [("forecast","forecast_model.pkl"),("risk","risk_model.pkl"),
                         ("scaler","scaler.pkl"),("risk_scaler","risk_scaler.pkl"),
                         ("vectorizer","vectorizer.pkl")]:
        p = MODELS_DIR / fname
        m[name] = joblib.load(p) if p.exists() else None
        logger.info(f"{'✅' if m[name] else '⚠️ '} {fname}")
    return m

def models_status(m: Dict) -> Dict[str, bool]:
    return {k: v is not None for k, v in m.items()}

# ── Data validation ───────────────────────────────────────────────────────────
REQUIRED = {
    "sales":            ["date","product_id","category","units_sold","price","revenue"],
    "inventory":        ["product_id","stock_level","reorder_point","warehouse","lead_time_days"],
    "social_posts":     ["timestamp","platform","text","likes","comments","shares"],
    "competitor_prices":["date","competitor_name","product_category","price"],
    "products":         ["product_id","product_name","category","brand"],
}
def validate(df: pd.DataFrame, name: str) -> Tuple[bool, List[str]]:
    missing = [c for c in REQUIRED.get(name,[]) if c not in df.columns]
    return len(missing)==0, missing

# ── Feature engineering (mirrors Colab) ───────────────────────────────────────
def eng_sales(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"]       = pd.to_datetime(df["date"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce").fillna(0).clip(0)
    df["price"]      = pd.to_numeric(df["price"],      errors="coerce").fillna(df["price"].median())
    df["revenue"]    = pd.to_numeric(df["revenue"],    errors="coerce").fillna(df["units_sold"]*df["price"])
    df.dropna(subset=["date","product_id"], inplace=True)
    df["dow"]   = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["week"]  = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["dow"].isin([5,6]).astype(int)
    df = df.sort_values(["product_id","date"])
    df["roll7"] = df.groupby("product_id")["units_sold"].transform(lambda x: x.rolling(7,min_periods=1).mean())
    return df

def eng_inventory(df: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["stock_level","reorder_point","lead_time_days"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0)
    recent = sales.groupby("product_id").agg(avg_daily=("units_sold","mean"),
                                              sales_std=("units_sold","std"),
                                              total_rev=("revenue","sum")).reset_index()
    df = df.merge(recent, on="product_id", how="left")
    df.fillna({"avg_daily":0,"sales_std":0,"total_rev":0}, inplace=True)
    df["stock_gap"]  = df["stock_level"] - df["reorder_point"]
    df["days_stock"] = (df["stock_level"]/df["avg_daily"].replace(0,np.nan)).fillna(999).clip(0,365)
    df["stock_ratio"]= (df["stock_level"]/df["reorder_point"].replace(0,np.nan)).fillna(10).clip(0,50)
    df["urgency"]    = (df["lead_time_days"]/df["days_stock"].replace(0,0.001)).clip(0,10)
    return df

def eng_social(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df.dropna(subset=["timestamp","text"], inplace=True)
    df["text"] = df["text"].astype(str).str.replace(r"http\S+","",regex=True)
    df["text"] = df["text"].str.replace(r"[^\w\s#@]"," ",regex=True).str.strip()
    for c in ["likes","comments","shares"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0)
    df["engagement"] = df["likes"] + df["comments"]*2 + df["shares"]*3
    df["date"] = df["timestamp"].dt.date
    return df

# ── NLP (runtime, lightweight — no model loading for speed) ──────────────────
def quick_sentiment_score(texts: List[str], models: Dict) -> pd.DataFrame:
    """Use saved vectorizer for keyword density as lightweight sentiment proxy."""
    pattern = "|".join(FASHION_TERMS)
    scores  = [min(t.lower().count(p) for p in FASHION_TERMS) for t in texts]
    labels  = ["POSITIVE" if s>0 else "NEGATIVE" for s in scores]
    return pd.DataFrame({"sent_label":labels, "sent_score":[float(s>0) for s in scores],
                         "sent_num":[1 if s>0 else -1 for s in scores]})

def tfidf_keywords(texts: List[str], models: Dict, top_n: int=20) -> pd.DataFrame:
    vec = models.get("vectorizer")
    if vec is None:
        vec = TfidfVectorizer(ngram_range=(1,3),max_features=300,stop_words="english",min_df=1)
        vec.fit(texts)
    try: mat = vec.transform(texts)
    except: mat = vec.fit_transform(texts)
    names = vec.get_feature_names_out()
    sc    = np.array(mat.mean(axis=0)).flatten()
    idx   = sc.argsort()[::-1][:top_n]
    return pd.DataFrame({"keyword":names[idx],"score":sc[idx]})

def trend_scores(social: pd.DataFrame) -> pd.DataFrame:
    df = social.copy()
    scaler = MinMaxScaler()
    df["n_eng"] = scaler.fit_transform(df[["engagement"]])
    pattern = "|".join(FASHION_TERMS)
    df["kd"]    = df["text"].str.lower().str.count(pattern)
    df["n_kd"]  = scaler.fit_transform(df[["kd"]])
    df["trend_score"] = 0.6*df["n_eng"] + 0.4*df["n_kd"]
    return df

def brand_visibility(social: pd.DataFrame, brands: List[str]) -> pd.DataFrame:
    rows=[]
    for b in brands:
        mask = social["text"].str.lower().str.contains(b.lower(), na=False)
        bp   = social[mask]
        if bp.empty: continue
        avg_eng = bp["engagement"].mean() if "engagement" in bp else 0
        days    = bp["date"].nunique() if "date" in bp else 1
        pc      = min(days/30,1.0)
        bvi     = 0.5*min(avg_eng/1000,1.0) + 0.5*pc
        rows.append(dict(brand=b, mentions=int(mask.sum()),
                         avg_engagement=round(avg_eng,1),
                         posting_consistency=round(pc,3), bvi=round(bvi,4)))
    return pd.DataFrame(rows).sort_values("bvi",ascending=False)

# ── Inference ─────────────────────────────────────────────────────────────────
def predict_demand_30d(models: Dict, sales: pd.DataFrame,
                       social: Optional[pd.DataFrame]=None,
                       competitor: Optional[pd.DataFrame]=None) -> pd.DataFrame:
    from datetime import timedelta
    model = models.get("forecast")
    if model is None:
        last  = pd.to_datetime(sales["date"]).max()
        dates = [last+timedelta(days=i) for i in range(1,31)]
        return pd.DataFrame({"date":dates,"predicted_units":[0]*30})
    df = sales.groupby("date").agg(units_sold=("units_sold","sum"),
                                    price=("price","mean")).reset_index()
    df["date"] = pd.to_datetime(df["date"])
    last = df["date"].max()
    rows=[]
    for i in range(1,31):
        d = last+timedelta(days=i)
        rows.append({"price":df["price"].iloc[-1],
                     "sent_score":0.0,"trend_score":0.0,"comp_avg":df["price"].iloc[-1]*0.9,
                     "dow":d.dayofweek,"month":d.month,"week":d.isocalendar()[1]})
    X = pd.DataFrame(rows)[[c for c in FORECAST_FEATS if c in pd.DataFrame(rows).columns]]
    preds = np.clip(model.predict(X),0,None).round().astype(int)
    dates = [last+timedelta(days=i) for i in range(1,31)]
    return pd.DataFrame({"date":dates,"predicted_units":preds})

def predict_risk_batch(models: Dict, inv: pd.DataFrame,
                       sales: pd.DataFrame) -> pd.DataFrame:
    inv_fe = eng_inventory(inv, sales)
    model  = models.get("risk")
    scaler = models.get("risk_scaler")
    if model is None:
        inv_fe["risk_label"]  = "UNKNOWN"
        inv_fe["stockout_p"]  = 0.0
        inv_fe["overstock_p"] = 0.0
        return inv_fe
    fc  = [c for c in RISK_FEATS if c in inv_fe.columns]
    X   = inv_fe[fc].fillna(0)
    Xs  = scaler.transform(X) if scaler else X.values
    pr  = model.predict(Xs)
    prb = model.predict_proba(Xs)
    inv_fe["risk_label"]  = [RISK_MAP.get(int(p),"UNKNOWN") for p in pr]
    inv_fe["risk_color"]  = inv_fe["risk_label"].map(RISK_COLORS)
    inv_fe["stockout_p"]  = [float(p[1]) if len(p)>1 else 0.0 for p in prb]
    inv_fe["overstock_p"] = [float(p[2]) if len(p)>2 else 0.0 for p in prb]
    return inv_fe

# ── Chart builders ────────────────────────────────────────────────────────────
def chart_sales(df: pd.DataFrame) -> go.Figure:
    d = df.groupby("date")["units_sold"].sum().reset_index()
    f = px.area(d,x="date",y="units_sold",title="Daily Sales Trend",
                template=TEMPLATE,color_discrete_sequence=[ACCENT])
    f.update_traces(line=dict(width=2),fillcolor="rgba(167,139,250,0.12)")
    return f

def chart_forecast(sales: Optional[pd.DataFrame], fc: pd.DataFrame) -> go.Figure:
    fig=go.Figure()
    if sales is not None and not sales.empty:
        h = sales.groupby("date")["units_sold"].sum().reset_index().tail(60)
        fig.add_trace(go.Scatter(x=h["date"],y=h["units_sold"],mode="lines",
                                  name="Historical",line=dict(color="#60a5fa",width=2)))
    fig.add_trace(go.Scatter(x=fc["date"],y=fc["predicted_units"],mode="lines+markers",
                              name="Forecast",line=dict(color="#f59e0b",width=2,dash="dot"),
                              marker=dict(size=5)))
    fig.update_layout(title="30-Day Demand Forecast",template=TEMPLATE,
                       xaxis_title="Date",yaxis_title="Units")
    return fig

def chart_sentiment(daily: pd.DataFrame) -> go.Figure:
    fig=make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Bar(x=daily["date"],y=daily["total_eng"],name="Engagement",
                          marker_color="#818cf8",opacity=0.55),secondary_y=False)
    if "avg_sent" in daily.columns:
        fig.add_trace(go.Scatter(x=daily["date"],y=daily["avg_sent"],name="Sentiment",
                                  mode="lines",line=dict(color="#34d399",width=2)),secondary_y=True)
    fig.update_layout(title="Social Sentiment & Engagement",template=TEMPLATE)
    return fig

def chart_keywords(kw: pd.DataFrame) -> go.Figure:
    df=kw.head(20).sort_values("score")
    return px.bar(df,x="score",y="keyword",orientation="h",title="Top Trending Keywords",
                  template=TEMPLATE,color="score",color_continuous_scale="Plasma")

def chart_risk_pie(inv_risk: pd.DataFrame) -> go.Figure:
    c=inv_risk["risk_label"].value_counts().reset_index()
    c.columns=["risk_label","count"]
    return px.pie(c,names="risk_label",values="count",title="Inventory Risk Distribution",
                  template=TEMPLATE,color="risk_label",
                  color_discrete_map=RISK_COLORS,hole=0.45)

def chart_competitor(comp: pd.DataFrame) -> go.Figure:
    return px.box(comp,x="product_category",y="price",color="competitor_name",
                  title="Competitor Price Comparison",template=TEMPLATE,
                  color_discrete_sequence=px.colors.qualitative.Vivid)

def chart_bvi(bv: pd.DataFrame) -> go.Figure:
    df=bv.head(8).sort_values("bvi",ascending=True)
    return px.bar(df,x="bvi",y="brand",orientation="h",title="Brand Visibility Index",
                  template=TEMPLATE,color="bvi",color_continuous_scale="Viridis",text_auto=".3f")

# ── Insights engine ───────────────────────────────────────────────────────────
def generate_insights(sales=None,forecast=None,inv_risk=None,bvi=None,
                      kw=None,competitor=None,daily_sent=None) -> List[Dict]:
    out=[]
    if forecast is not None and not forecast.empty:
        total=int(forecast["predicted_units"].sum())
        peak=forecast.loc[forecast["predicted_units"].idxmax()]
        out.append({"icon":"📈","sev":"info","title":"30-Day Demand Forecast",
                    "body":f"**{total:,} units** forecast. Peak: **{int(peak['predicted_units']):,}** on {pd.Timestamp(peak['date']).strftime('%d %b %Y')}."})
    if sales is not None and not sales.empty:
        cats=sales.groupby("category")["units_sold"].sum().sort_values(ascending=False)
        if not cats.empty:
            out.append({"icon":"🏆","sev":"info","title":"Top Category",
                        "body":f"**{cats.index[0]}** leads with {int(cats.iloc[0]):,} units. Lowest: **{cats.index[-1]}**."})
    if inv_risk is not None and not inv_risk.empty and "risk_label" in inv_risk.columns:
        so=inv_risk[inv_risk["risk_label"]=="STOCKOUT_RISK"]
        ov=inv_risk[inv_risk["risk_label"]=="OVERSTOCK_RISK"]
        for _,r in so.head(3).iterrows():
            out.append({"icon":"🚨","sev":"danger","title":f"Stockout Alert — {r['product_id']}",
                        "body":f"~{int(r.get('days_stock',0))} day(s) of stock. Lead time: {int(r.get('lead_time_days',0))}d."})
        if not ov.empty:
            out.append({"icon":"📦","sev":"warning","title":"Overstock Risk",
                        "body":f"{len(ov)} SKU(s) overstocked. Consider clearance or redistribution."})
    if daily_sent is not None and not daily_sent.empty and "avg_sent" in daily_sent.columns:
        s=daily_sent.tail(7)["avg_sent"].mean()
        sev="success" if s>0.15 else ("danger" if s<0 else "info")
        out.append({"icon":"💬","sev":sev,"title":"Social Sentiment (7d)",
                    "body":f"Avg: **{s:.3f}** — {'positive 🟢' if s>0.15 else 'negative 🔴' if s<0 else 'neutral 🟡'}"})
    if kw is not None and not kw.empty:
        top=kw.head(3)["keyword"].tolist()
        out.append({"icon":"🔥","sev":"info","title":"Trending Keywords",
                    "body":f"**{', '.join(top)}** dominating social. Restock these categories."})
    if bvi is not None and not bvi.empty:
        t=bvi.iloc[0]
        out.append({"icon":"🏷️","sev":"success","title":"Brand Leader",
                    "body":f"**{t['brand']}** BVI={t['bvi']:.3f} | {int(t['mentions'])} mentions."})
    if competitor is not None and not competitor.empty:
        ac=competitor.groupby("product_category")["price"].mean()
        out.append({"icon":"🏷️","sev":"warning","title":"Competitor Pricing",
                    "body":f"Lowest avg: **{ac.idxmin()}** at ₹{ac.min():.0f}. Review pricing strategy."})
    if not out:
        out.append({"icon":"ℹ️","sev":"info","title":"No Data","body":"Upload datasets to generate insights."})
    return out

def fmt_num(n: float) -> str:
    if n>=1e6: return f"{n/1e6:.1f}M"
    if n>=1e3: return f"{n/1e3:.1f}K"
    return str(int(n))
