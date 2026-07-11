# 🚕 NYC Taxi Demand Forecasting System

An end-to-end machine learning system that predicts hourly yellow taxi pickup demand across 53 NYC zones. Built on 95M+ real trip records spanning 2023–2025, with a full data pipeline, trained ML model, REST API, and live interactive dashboard.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Live test accuracy | **89% of predictions within 25% error** |
| Average live error | **12.4%** across 28 verified test cases |
| MAPE on busy zones (≥50/hr) | **13.65%** |
| MAPE overall (all 53 zones) | 30.34% |
| Training data | 585,621 zone-hour rows (Jan 2023 – Dec 2024) |
| Test data | 232,586 rows (Jan – Aug 2025, never seen during training) |

All predictions verified against real NYC TLC trip records — not simulated.

---

## 🏗️ Architecture

```
NYC TLC Yellow Taxi Parquet Files (95M+ raw trips)
                    │
                    ▼
        ┌─────────────────────┐
        │   Apache PySpark    │
        │   Data Pipeline     │
        │  • Clean bad rows   │
        │  • Aggregate trips  │
        │  • Engineer features│
        │  • Join weather     │
        │  • Boundary fix     │
        └─────────────────────┘
                    │
                    ▼
        ┌─────────────────────┐
        │    PostgreSQL 15    │
        │  zone_hour_demand   │
        │   1.4M rows total   │
        └─────────────────────┘
                    │
                    ▼
        ┌─────────────────────┐
        │   XGBoost Model     │
        │  1200 trees         │
        │  19 features        │
        │  SHAP explainability│
        └─────────────────────┘
                    │
                    ▼
        ┌─────────────────────┐
        │   Flask REST API    │
        │  + Live Dashboard   │
        │  + Prediction Log   │
        └─────────────────────┘
```

---

## ✨ Features

### Data Pipeline (`pipeline/`)
- **PySpark distributed processing** of 95M+ parquet records
- Cleans ~5% bad rows (nulls, invalid zones, impossible distances)
- Aggregates raw trips → zone-hour demand counts
- **Monthly boundary fix** — loads previous month context so lag features are accurate for the first days of each month
- Joins hourly weather from Open-Meteo API
- US federal holiday flags for 2023, 2024, 2025

### Machine Learning (`models/`)
- **K-Means zone clustering** (5 clusters based on demand profiles)
- **19 features:**
  - 6 lag features: lag_1h, lag_2h, lag_24h, lag_48h, lag_168h (1 week), lag_336h (2 weeks)
  - Temporal: pickup_hour, day_of_week, is_weekend, month, week_of_year, is_rush_hour
  - Weather: temperature_c, precipitation, wind_speed
  - Zone: location_id, cluster_id
  - Calendar: is_holiday
  - Rolling: rolling_7d_avg
- **Chronological train/test split** — never shuffles time-series data
- **SHAP explainability** — top 3 contributing features per prediction
- **Per-zone confidence intervals** — based on each zone's measured MAPE from test data, not a fixed ±15%

### Flask API (`app/`)
- Lag features fetched from DB with historical average fallback
- Prediction logged to PostgreSQL with SHAP values
- Model loaded once at startup for millisecond inference

### Dashboard
- Dark UI with sidebar navigation
- Live charts: hourly demand curve, borough breakdown, top zones, weekly pattern
- Prediction form with animated result, SHAP bar chart, confidence range
- Recent predictions log
- Dynamic model metrics loaded from JSON — no hardcoding

---

## 📁 Project Structure

```
nyc-taxi-forecasting/
├── app/
│   ├── __init__.py
│   ├── model.py          # Model loading, prediction, SHAP
│   ├── routes.py         # Flask endpoints
│   └── templates/
│       └── dashboard.html
├── pipeline/
│   ├── spark_session.py  # PySpark setup
│   ├── clean.py          # Data cleaning
│   ├── aggregate.py      # Trip aggregation
│   ├── features.py       # Feature engineering
│   ├── writer.py         # PostgreSQL writer
│   └── run_pipeline.py   # Main pipeline runner
├── models/
│   ├── train.py          # Model training
│   ├── evaluate.py       # Evaluation utilities
│   ├── cluster_zones.py  # K-Means zone clustering
│   └── model_metrics.json # Auto-generated after training
├── database/
│   ├── schema.sql        # PostgreSQL schema
│   └── load_zones.py     # Zone reference loader
├── data/
│   ├── raw/              # Parquet files (not in git — too large)
│   └── reference/        # taxi_zone_lookup.csv
├── check_predictions.py  # Terminal accuracy checker
├── run_app.py            # Flask app entry point
├── requirements.txt
└── .env                  # DB credentials (not in git)
```

---

## 🚀 Setup

### Prerequisites
- Python 3.11+
- Java 11 (required for PySpark)
- PostgreSQL 15
- ~8GB disk space for data

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/nyc-taxi-forecasting.git
cd nyc-taxi-forecasting
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file:
```
DB_NAME=nyc_taxi_db
DB_USER=taxi_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=5432
```

### 3. Set up PostgreSQL

```bash
psql -U postgres -c "CREATE DATABASE nyc_taxi_db;"
psql -U postgres -c "CREATE USER taxi_user WITH PASSWORD 'your_password';"
psql -U postgres -c "GRANT ALL PRIVILEGES ON DATABASE nyc_taxi_db TO taxi_user;"
psql -U taxi_user -d nyc_taxi_db -f database/schema.sql
python3 database/load_zones.py
```

### 4. Download data

Download NYC TLC Yellow Taxi parquet files from:
**https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page**

Place files in:
```
data/raw/yellow_taxi/          ← 2023 (12 files)
data/raw/yellow_taxi_2024/     ← 2024 (12 files)
data/raw/yellow_taxi_2025/     ← 2025 Jan–Aug (8 files)
```

### 5. Run the pipeline

```bash
python3 pipeline/run_pipeline.py
```
*Takes ~60 minutes for all 32 months. Processes 95M+ rows.*

### 6. Cluster zones and train model

```bash
python3 models/cluster_zones.py
python3 models/train.py
```

### 7. Start the app

```bash
python3 run_app.py
```

Visit **http://127.0.0.1:5000/dashboard**

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/dashboard` | Interactive web dashboard |
| `POST` | `/predict` | Predict demand for a zone/date/hour |
| `GET` | `/api/top-zones` | Top 10 busiest zones by avg demand |
| `GET` | `/api/hourly-demand` | Average demand by hour (all zones) |
| `GET` | `/api/borough-demand` | Total demand by borough |
| `GET` | `/api/recent-predictions` | Last 10 predictions made |
| `GET` | `/api/model-stats` | Live model metrics from JSON |
| `GET` | `/health` | Health check + prediction count |
| `GET` | `/zones` | All zone names and boroughs |

### Prediction Request Example

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"zone_id": 161, "date": "2025-03-14", "hour": 18, "is_holiday": false}'
```

**Response:**
```json
{
  "predicted_demand": 147,
  "lower_bound": 118,
  "upper_bound": 177,
  "confidence_pct": 20.6,
  "zone_name": "Midtown Center",
  "borough": "Manhattan",
  "date": "2025-03-14",
  "hour": 18,
  "top_factors": {
    "lag_1h": 99.1,
    "lag_24h": 16.8,
    "pickup_hour": -26.5
  }
}
```

---

## 📈 Model Performance by Zone Cluster

| Cluster | Type | Zones | Avg Demand/hr | MAPE |
|---------|------|-------|---------------|------|
| 3 | Very Busy | 4 | 203 | ~19% |
| 2 | Busy | 7 | 137 | ~21% |
| 1 | Medium | 12 | 107 | ~28% |
| 4 | Moderate | 15 | 61 | ~35% |
| 0 | Quiet | 15 | 23 | ~45% |

**High-demand zones (the ones that matter for fleet planning) are the most accurate.**

---

## ⚠️ Known Limitations

| Zone Type | MAPE | Reason | Fix |
|-----------|------|--------|-----|
| LaGuardia Airport (Zone 138) | 101% | Flight schedule driven | Add FlightAware API |
| Flushing Meadows Park (Zone 93) | 261% | Event driven (US Open, concerts) | Add NYC Events API |
| Late night low-volume zones | 50-80% | Near-zero demand, small errors become large % | Expected behavior |

These zones are the primary driver of the 30.34% overall MAPE. On the 20 highest-demand zones — the ones actionable for fleet management — MAPE is 15-21%.

---

## 🧪 Verify Accuracy Yourself

```bash
python3 check_predictions.py
```

This runs 28 predictions and compares against real 2025 TLC data.

---

## 🔮 Planned Improvements

- [ ] NYC Open Data events API integration (would fix park/stadium zones)
- [ ] Per-cluster XGBoost models instead of single global model
- [ ] Cloud deployment (Railway/Render) for live demo URL
- [ ] GitHub Actions CI pipeline

---

## 👩‍💻 Author

**Tanusshree Avirtha Vijay**  
B.Tech Computer Science (IoT Specialization)  
VIT University, 2023–2027

---

## 📄 Data Source

NYC Taxi & Limousine Commission (TLC) Trip Record Data  
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page  
*Data is publicly available under NYC Open Data terms.*