"""
model.py — Loads the saved XGBoost model and runs predictions.
The model is loaded ONCE when Flask starts, then reused for every request.
"""

import joblib
import numpy as np
import pandas as pd
import shap
import os

MODEL_PATH = "models/taxi_demand_model.pkl"

print(f"Loading model from {MODEL_PATH}...")
model = joblib.load(MODEL_PATH)
explainer = shap.TreeExplainer(model)
print("Model loaded successfully ✅")

FEATURES = [
    'location_id',
    'cluster_id',
    'pickup_hour',
    'day_of_week',
    'is_weekend',
    'month',
    'week_of_year',
    'is_rush_hour',
    'temperature_c',
    'precipitation',
    'wind_speed',
    'is_holiday',
    'lag_1h',
    'lag_2h',
    'lag_24h',
    'lag_48h',
    'lag_168h',
    'lag_336h',
    'rolling_7d_avg'
]

# Per-zone MAPE from Jan–Aug 2025 test results
# Used for honest zone-specific confidence intervals
ZONE_MAPE = {
    48:  0.1562,   # 15.6%
    230: 0.1696,   # 17.0%
    141: 0.1789,   # 17.9%
    170: 0.1913,   # 19.1%
    107: 0.1923,   # 19.2%
    263: 0.1953,   # 19.5%
    164: 0.1959,   # 19.6%
    163: 0.2024,   # 20.2%
    68:  0.2026,   # 20.3%
    249: 0.2034,   # 20.3%
    162: 0.2059,   # 20.6%
    161: 0.2059,   # 20.6%
    229: 0.2103,   # 21.0%
    100: 0.2105,   # 21.1%
    90:  0.2114,   # 21.1%
    79:  0.2158,   # 21.6%
    140: 0.2172,   # 21.7%
    237: 0.2188,   # 21.9%
    186: 0.2278,   # 22.8%
    137: 0.2299,   # 23.0%
    239: 0.2423,   # 24.2%
    236: 0.2490,   # 24.9%
    238: 0.2512,   # 25.1%
    234: 0.2519,   # 25.2%
    233: 0.2629,   # 26.3%
    142: 0.2704,   # 27.0%
    132: 0.2776,   # 27.8%
    75:  0.2904,   # 29.0%
    151: 0.2935,   # 29.3%
    113: 0.2949,   # 29.5%
    262: 0.2990,   # 29.9%
    231: 0.3028,   # 30.3%
    143: 0.3242,   # 32.4%
    166: 0.3396,   # 34.0%
    50:  0.3399,   # 34.0%
    41:  0.3679,   # 36.8%
    148: 0.3749,   # 37.5%
    74:  0.3752,   # 37.5%
    13:  0.3802,   # 38.0%
    158: 0.3832,   # 38.3%
    87:  0.3867,   # 38.7%
    114: 0.3891,   # 38.9%
    24:  0.3990,   # 39.9%
    125: 0.4014,   # 40.1%
    246: 0.4026,   # 40.3%
    43:  0.4188,   # 41.9%
    261: 0.4391,   # 43.9%
    211: 0.4436,   # 44.4%
    144: 0.4520,   # 45.2%
    42:  0.4795,   # 47.9%
    88:  0.5744,   # 57.4%
    232: 0.5790,   # 57.9%
    209: 0.6081,   # 60.8%
    45:  0.6633,   # 66.3%
    70:  0.7988,   # 79.9%
    4:   0.8305,   # 83.0%
    138: 1.1168,   # 111.7% — LaGuardia Airport
    255: 1.2065,   # 120.6%
}

DEFAULT_MAPE = 0.32


def get_lag_features(conn, location_id, pickup_date, pickup_hour):
    from datetime import datetime, timedelta
    cur = conn.cursor()

    def get_demand(date, hour):
        cur.execute("""
            SELECT demand FROM zone_hour_demand
            WHERE location_id = %s
              AND pickup_date  = %s
              AND pickup_hour  = %s
            LIMIT 1
        """, (location_id, str(date), hour))
        row = cur.fetchone()
        return float(row[0]) if row else None

    def get_zone_avg(hour):
        cur.execute("""
            SELECT AVG(demand) FROM zone_hour_demand
            WHERE location_id = %s
              AND pickup_hour  = %s
        """, (location_id, hour))
        row = cur.fetchone()
        return float(row[0]) if row and row[0] else 50.0

    def get_rolling_avg(date, hour):
        cur.execute("""
            SELECT AVG(demand) FROM zone_hour_demand
            WHERE location_id = %s
              AND pickup_date  < %s
              AND pickup_date >= %s
              AND pickup_hour  = %s
        """, (
            location_id,
            str(date),
            str(date - timedelta(days=7)),
            hour
        ))
        row = cur.fetchone()
        return float(row[0]) if row and row[0] else None

    target_dt   = datetime.strptime(f"{pickup_date} {pickup_hour}", "%Y-%m-%d %H")
    lag_1h_dt   = target_dt - timedelta(hours=1)
    lag_2h_dt   = target_dt - timedelta(hours=2)
    lag_24h_dt  = target_dt - timedelta(hours=24)
    lag_48h_dt  = target_dt - timedelta(hours=48)
    lag_168h_dt = target_dt - timedelta(hours=168)
    lag_336h_dt = target_dt - timedelta(hours=336)

    zone_avg = get_zone_avg(pickup_hour)

    lag_1h   = get_demand(lag_1h_dt.date(),   lag_1h_dt.hour)   or zone_avg
    lag_2h   = get_demand(lag_2h_dt.date(),   lag_2h_dt.hour)   or zone_avg
    lag_24h  = get_demand(lag_24h_dt.date(),  lag_24h_dt.hour)  or zone_avg
    lag_48h  = get_demand(lag_48h_dt.date(),  lag_48h_dt.hour)  or zone_avg
    lag_168h = get_demand(lag_168h_dt.date(), lag_168h_dt.hour) or zone_avg
    lag_336h = get_demand(lag_336h_dt.date(), lag_336h_dt.hour) or zone_avg

    rolling  = get_rolling_avg(
        datetime.strptime(pickup_date, "%Y-%m-%d").date(),
        pickup_hour
    ) or zone_avg

    cur.close()
    return lag_1h, lag_2h, lag_24h, lag_48h, lag_168h, lag_336h, rolling


def get_weather_features(conn, pickup_date, pickup_hour):
    cur = conn.cursor()
    cur.execute("""
        SELECT temperature_c, precipitation, wind_speed
        FROM weather_hourly
        WHERE DATE(weather_datetime) = %s
          AND EXTRACT(HOUR FROM weather_datetime) = %s
        LIMIT 1
    """, (pickup_date, pickup_hour))
    row = cur.fetchone()
    cur.close()
    if row:
        return float(row[0]), float(row[1]), float(row[2])
    return 15.0, 0.0, 10.0


def get_zone_cluster(conn, location_id):
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT cluster_id FROM zone_hour_demand
        WHERE location_id = %s AND cluster_id IS NOT NULL
        LIMIT 1
    """, (location_id,))
    row = cur.fetchone()
    cur.close()
    return int(row[0]) if row else 0


def predict(conn, location_id, pickup_date, pickup_hour, is_holiday=False):
    from datetime import datetime

    dt = datetime.strptime(pickup_date, "%Y-%m-%d")

    # Time features
    day_of_week  = dt.weekday() + 1
    is_weekend   = int(day_of_week in [6, 7])
    month        = dt.month
    week_of_year = dt.isocalendar()[1]
    is_rush_hour = int(
        not bool(is_weekend) and
        (7 <= pickup_hour <= 9 or 17 <= pickup_hour <= 19)
    )

    # Lag features
    lag_1h, lag_2h, lag_24h, lag_48h, lag_168h, lag_336h, rolling_7d_avg = get_lag_features(
        conn, location_id, pickup_date, pickup_hour
    )

    # Weather
    temperature_c, precipitation, wind_speed = get_weather_features(
        conn, pickup_date, pickup_hour
    )

    # Cluster
    cluster_id = get_zone_cluster(conn, location_id)

    # Build feature row — must match FEATURES list exactly
    feature_row = pd.DataFrame([{
        'location_id':    location_id,
        'cluster_id':     cluster_id,
        'pickup_hour':    pickup_hour,
        'day_of_week':    day_of_week,
        'is_weekend':     is_weekend,
        'month':          month,
        'week_of_year':   week_of_year,
        'is_rush_hour':   is_rush_hour,
        'temperature_c':  temperature_c,
        'precipitation':  precipitation,
        'wind_speed':     wind_speed,
        'is_holiday':     int(is_holiday),
        'lag_1h':         lag_1h,
        'lag_2h':         lag_2h,
        'lag_24h':        lag_24h,
        'lag_48h':        lag_48h,
        'lag_168h':       lag_168h,
        'lag_336h':       lag_336h,
        'rolling_7d_avg': rolling_7d_avg
    }])

    predicted = float(max(model.predict(feature_row[FEATURES])[0], 0))

    # Per-zone confidence interval
    zone_error = ZONE_MAPE.get(location_id, DEFAULT_MAPE)
    lower = max(round(predicted * (1 - zone_error)), 0)
    upper = round(predicted * (1 + zone_error))

    # SHAP explanation — top 3 features
    shap_values = explainer.shap_values(feature_row[FEATURES])
    shap_df = pd.DataFrame({
        'feature':    FEATURES,
        'shap_value': shap_values[0]
    }).reindex(
        pd.Series(shap_values[0]).abs().sort_values(ascending=False).index
    ).head(3)

    top_factors = {
        row['feature']: round(float(row['shap_value']), 2)
        for _, row in shap_df.iterrows()
    }

    return {
        'predicted_demand': round(predicted),
        'lower_bound':      lower,
        'upper_bound':      upper,
        'confidence_pct':   round(zone_error * 100, 1),
        'top_factors':      top_factors,
        'features_used': {
            'lag_1h':         lag_1h,
            'lag_2h':         lag_2h,
            'lag_24h':        lag_24h,
            'lag_48h':        lag_48h,
            'lag_168h':       lag_168h,
            'lag_336h':       lag_336h,
            'rolling_7d_avg': rolling_7d_avg,
            'temperature_c':  temperature_c,
            'precipitation':  precipitation,
            'is_weekend':     bool(is_weekend),
            'is_rush_hour':   bool(is_rush_hour),
            'is_holiday':     is_holiday
        }
    }