import os
import time
import joblib
import numpy as np
import pandas as pd
import psycopg2
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "dbname":   os.getenv("DB_NAME", "nyc_taxi_db"),
    "user":     os.getenv("DB_USER", "taxi_user"),
    "password": os.getenv("DB_PASSWORD", ""),
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     os.getenv("DB_PORT", "5432"),
}

MODEL_PATH = "models/taxi_demand_model.pkl"

FEATURES = [
    'location_id',
    'cluster_id',
    'pickup_hour',
    'day_of_week',
    'is_weekend',
    'month',
    'week_of_year',    # broad enough to capture seasonal patterns
    'is_rush_hour',    # explicit rush hour flag
    # day_of_month REMOVED — caused overfitting on specific dates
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

TARGET = 'demand'


def load_data():
    print("\n📦 Loading data from PostgreSQL...")
    conn = psycopg2.connect(**DB_CONFIG)

    query = """
        SELECT
            location_id, cluster_id,
            pickup_date, pickup_hour, demand,
            day_of_week, is_weekend, month,
            temperature_c, precipitation, wind_speed, is_holiday,
            lag_1h, lag_2h, lag_24h, lag_48h, lag_168h, lag_336h,
            rolling_7d_avg
        FROM zone_hour_demand
        WHERE lag_1h        IS NOT NULL
          AND lag_2h        IS NOT NULL
          AND lag_24h       IS NOT NULL
          AND lag_48h       IS NOT NULL
          AND lag_168h      IS NOT NULL
          AND lag_336h      IS NOT NULL
          AND temperature_c IS NOT NULL
          AND cluster_id    IS NOT NULL
        ORDER BY pickup_date, pickup_hour, location_id
    """

    df = pd.read_sql(query, conn)
    conn.close()

    df['pickup_date'] = pd.to_datetime(df['pickup_date'])
    df['is_weekend']  = df['is_weekend'].astype(int)
    df['is_holiday']  = df['is_holiday'].astype(int)
    df['cluster_id']  = df['cluster_id'].astype(int)

    print(f"   Total rows loaded  : {len(df):,}")
    print(f"   Date range         : {df['pickup_date'].min().date()} → {df['pickup_date'].max().date()}")
    print(f"   Unique zones       : {df['location_id'].nunique()}")

    # Filter to zones with avg demand >= 10
    zone_avg   = df.groupby('location_id')['demand'].mean()
    busy_zones = zone_avg[zone_avg >= 10].index
    df         = df[df['location_id'].isin(busy_zones)].copy()

    print(f"   Zones after filter (avg >= 10): {df['location_id'].nunique()}")
    print(f"   Rows after filter  : {len(df):,}")

    # Derive features from pickup_date — no pipeline rerun needed
    # day_of_month intentionally excluded — too granular, causes overfitting
    df['week_of_year'] = df['pickup_date'].dt.isocalendar().week.astype(int)
    df['is_rush_hour'] = (
        (df['is_weekend'] == 0) &
        (df['pickup_hour'].between(7, 9) | df['pickup_hour'].between(17, 19))
    ).astype(int)

    print(f"   New features added : week_of_year, is_rush_hour")

    return df


def split_data(df):
    print("\n✂️  Splitting data chronologically...")

    train_df = df[df['pickup_date'] < '2025-01-01'].copy()
    test_df  = df[df['pickup_date'] >= '2025-01-01'].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_test  = test_df[FEATURES]
    y_test  = test_df[TARGET]

    print(f"   Train size : {len(X_train):,} rows (Jan 2023–Dec 2024)")
    print(f"   Test size  : {len(X_test):,} rows (Jan–Aug 2025)")

    return X_train, y_train, X_test, y_test, test_df


def train_model(X_train, y_train):
    print("\n🧠 Training XGBoost model...")
    start = time.time()

    model = XGBRegressor(
        n_estimators=1200,      # reduced from 3000 — prevents overfitting
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=100
    )

    elapsed = time.time() - start
    print(f"   Training complete in {int(elapsed//60)}m {int(elapsed%60)}s")
    return model


def evaluate_model(model, X_test, y_test, test_df):
    print("\n📊 Evaluating model on Jan–Aug 2025 test data...")

    y_pred = model.predict(X_test)
    y_pred = np.maximum(y_pred, 0)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1))) * 100

    print(f"\n{'='*40}")
    print(f"  OVERALL METRICS (Jan–Aug 2025)")
    print(f"{'='*40}")
    print(f"  RMSE : {rmse:.2f} pickups")
    print(f"  MAE  : {mae:.2f} pickups")
    print(f"  MAPE : {mape:.2f}%")
    print(f"{'='*40}")

    test_df = test_df.copy()
    test_df['predicted'] = y_pred
    test_df['abs_error'] = np.abs(test_df['demand'] - test_df['predicted'])
    test_df['pct_error'] = test_df['abs_error'] / np.maximum(test_df['demand'], 1) * 100

    zone_metrics = test_df.groupby('location_id').agg(
        avg_demand=('demand', 'mean'),
        mae=('abs_error', 'mean'),
        mape=('pct_error', 'mean')
    ).reset_index()

    print(f"\n🏆 Top 10 Most Accurate Zones:")
    print(zone_metrics.nsmallest(10, 'mape')[
        ['location_id', 'avg_demand', 'mae', 'mape']
    ].to_string(index=False))

    print(f"\n⚠️  Top 10 Hardest Zones to Predict:")
    print(zone_metrics.nlargest(10, 'mape')[
        ['location_id', 'avg_demand', 'mae', 'mape']
    ].to_string(index=False))

    busy = test_df[test_df['demand'] >= 10]
    print(f"\n  MAPE on zones with demand >= 10 : {busy['pct_error'].mean():.2f}%")
    print(f"  MAPE on zones with demand >= 50 : {test_df[test_df['demand']>=50]['pct_error'].mean():.2f}%")

    return y_pred, rmse, mae, mape


def save_model(model):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
    print(f"\n💾 Model saved to {MODEL_PATH} ({size_mb:.1f} MB)")


def main():
    print("=" * 50)
    print("  NYC TAXI DEMAND — MODEL TRAINING")
    print("=" * 50)

    df = load_data()
    X_train, y_train, X_test, y_test, test_df = split_data(df)
    model = train_model(X_train, y_train)
    y_pred, rmse, mae, mape = evaluate_model(model, X_test, y_test, test_df)
    save_model(model)

    # ── Save metrics for dynamic dashboard ──
    import json
    busy    = test_df.copy()
    busy['predicted'] = y_pred
    busy['pct_error'] = np.abs(busy['demand'] - busy['predicted']) / np.maximum(busy['demand'], 1) * 100
    metrics = {
        "rmse":         round(float(rmse), 2),
        "mae":          round(float(mae), 2),
        "mape":         round(float(mape), 2),
        "mape_busy":    round(float(busy[busy['demand'] >= 10]['pct_error'].mean()), 2),
        "mape_50":      round(float(busy[busy['demand'] >= 50]['pct_error'].mean()), 2),
        "n_estimators": 1200,
        "n_features":   len(FEATURES),
        "train_rows":   len(X_train),
        "test_rows":    len(X_test),
        "version":      "4.0",
        "trained_at":   pd.Timestamp.now().isoformat()
    }
    with open("models/model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"   Metrics saved to models/model_metrics.json ✅")

    print("\n✅ Training pipeline complete!")
    print(f"   Model ready at: {MODEL_PATH}")
    print(f"   Load it with: joblib.load('{MODEL_PATH}')")


if __name__ == "__main__":
    main()