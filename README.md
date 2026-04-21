# 👗 Fashion AI — Supply Chain & Brand Intelligence

> **Final Year Project** · AI/ML Engineering · Multi-Modal Deep Learning

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Structure

```
fashion-ai-app/
├── app.py                  Streamlit dashboard
├── utils.py                Model loading, inference, charts, insights
├── requirements.txt
├── README.md
├── models/
│   ├── forecast_model.pkl  XGBoost demand regressor
│   ├── risk_model.pkl      XGBoost inventory risk classifier
│   ├── risk_scaler.pkl     StandardScaler for risk features
│   ├── scaler.pkl          MinMaxScaler for forecast features
│   └── vectorizer.pkl      TF-IDF keyword vectorizer
└── data/                   (place CSV files here for local dev)
```

## Upload Datasets in the App

When the Streamlit app opens, upload via the sidebar:
- `sales.csv`
- `inventory.csv`
- `social_posts.csv`
- `competitor_prices.csv`
- `products.csv`

## CSV Schemas

| File | Required Columns |
|------|-----------------|
| sales.csv | date, product_id, category, units_sold, price, revenue |
| inventory.csv | product_id, stock_level, reorder_point, warehouse, lead_time_days |
| social_posts.csv | timestamp, platform, text, likes, comments, shares |
| competitor_prices.csv | date, competitor_name, product_category, price |
| products.csv | product_id, product_name, category, brand |

## Features

| Tab | Content |
|-----|---------|
| 📈 Sales | Trend chart + category breakdown |
| 🔮 Forecast | 30-day LSTM/XGBoost demand forecast |
| 💬 NLP | Sentiment timeline · TF-IDF keywords · Brand Visibility Index |
| 📦 Inventory | Risk classification (SAFE / STOCKOUT / OVERSTOCK) |
| 🏷️ Competitor | Price comparison + trend over time |
| 💡 Insights | Auto-generated AI business intelligence |
| 🔍 Live Predictor | Single-SKU real-time risk form |

## Deploy on Streamlit Cloud

1. Push folder to GitHub
2. Visit share.streamlit.io → connect repo → select `app.py`
