"""
evaluate.py — Loads saved model, runs evaluation, generates SHAP plots.

Run from project root AFTER train.py:
    python3 models/evaluate.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import psycopg2
import matplotlib.pyplot as plt
import shap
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
    'pickup_hour',
    'day_of_week',
    'is_weekend',
    'month',
    'lag_1h',
    'lag_24h',
    'lag_168h',
    'rolling_7d_avg'
]


def load_test_data():
    """Load only Nov-Dec data for evaluation."""
    print("\n📦 Loading Nov-Dec test data...")
    conn = psycopg2.connect(**DB_CONFIG)

    query = """
        SELECT
            location_id, pickup_date, pickup_hour,
            demand, day_of_week, is_weekend, month,
            lag_1h, lag_24h, lag_168h, rolling_7d_avg
        FROM zone_hour_demand
        WHERE pickup_date >= '2023-11-01'
          AND lag_1h IS NOT NULL
          AND lag_24h IS NOT NULL
          AND lag_168h IS NOT NULL
        ORDER BY pickup_date, pickup_hour, location_id
    """

    df = pd.read_sql(query, conn)
    conn.close()

    df['pickup_date'] = pd.to_datetime(df['pickup_date'])
    df['is_weekend']  = df['is_weekend'].astype(int)

    print(f"   Loaded {len(df):,} test rows")
    return df


def plot_predictions_vs_actual(y_test, y_pred):
    """
    Scatter plot of predicted vs actual demand.
    Perfect predictions = all points on the diagonal line.
    """
    print("\n📈 Generating predicted vs actual plot...")

    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.3, s=5, color='steelblue')
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        'r--', linewidth=2, label='Perfect prediction'
    )
    plt.xlabel('Actual Demand (pickups)', fontsize=12)
    plt.ylabel('Predicted Demand (pickups)', fontsize=12)
    plt.title('Predicted vs Actual Taxi Demand\n(Nov-Dec 2023 Test Set)', fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.savefig('models/predicted_vs_actual.png', dpi=150)
    plt.show()
    print("   Saved to models/predicted_vs_actual.png")


def plot_hourly_pattern(test_df):
    """
    Compare average predicted vs actual demand by hour of day.
    Shows whether the model captures rush hour patterns correctly.
    """
    print("\n📈 Generating hourly pattern plot...")

    hourly = test_df.groupby('pickup_hour').agg(
        actual=('demand', 'mean'),
        predicted=('predicted', 'mean')
    ).reset_index()

    plt.figure(figsize=(12, 5))
    plt.plot(hourly['pickup_hour'], hourly['actual'],
             marker='o', label='Actual', color='steelblue', linewidth=2)
    plt.plot(hourly['pickup_hour'], hourly['predicted'],
             marker='s', label='Predicted', color='orange',
             linewidth=2, linestyle='--')
    plt.xlabel('Hour of Day', fontsize=12)
    plt.ylabel('Avg Demand (pickups)', fontsize=12)
    plt.title('Average Demand by Hour — Actual vs Predicted', fontsize=14)
    plt.xticks(range(0, 24))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/hourly_pattern.png', dpi=150)
    plt.show()
    print("   Saved to models/hourly_pattern.png")


def plot_shap_summary(model, X_test_sample):
    """
    SHAP summary plot — shows which features drive predictions most.
    Each dot is one prediction. Red = high feature value, Blue = low.
    Position on x-axis = how much that feature pushed the prediction up or down.
    """
    print("\n🔍 Computing SHAP values (this takes 1-2 minutes)...")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_sample)

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_test_sample,
        plot_type="bar",
        show=False
    )
    plt.title('Feature Importance (SHAP)', fontsize=14)
    plt.tight_layout()
    plt.savefig('models/shap_importance.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   Saved to models/shap_importance.png")

    # Also print the mean absolute SHAP values as a table
    mean_shap = pd.DataFrame({
        'feature': X_test_sample.columns,
        'mean_shap': np.abs(shap_values).mean(axis=0)
    }).sort_values('mean_shap', ascending=False)

    print("\n   Feature Importance (mean |SHAP|):")
    print(mean_shap.to_string(index=False))

    return shap_values


def plot_single_prediction_explanation(model, X_test_sample, idx=0):
    """
    SHAP waterfall plot for one specific prediction.
    Shows exactly how each feature contributed to that prediction.
    """
    print(f"\n🔍 Explaining single prediction (row {idx})...")

    explainer   = shap.TreeExplainer(model)
    explanation = explainer(X_test_sample.iloc[[idx]])

    plt.figure()
    shap.plots.waterfall(explanation[0], show=False)
    plt.tight_layout()
    plt.savefig('models/shap_single_prediction.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   Saved to models/shap_single_prediction.png")


def plot_error_by_zone(test_df, conn_config):
    """
    Bar chart of top 15 zones by MAPE.
    Shows which zones the model predicts best and worst.
    Joins with taxi_zones to show real zone names.
    """
    print("\n📈 Generating per-zone error plot...")

    conn = psycopg2.connect(**conn_config)
    zones = pd.read_sql("SELECT location_id, zone_name, borough FROM taxi_zones", conn)
    conn.close()

    test_df = test_df.copy()
    test_df['pct_error'] = (
        np.abs(test_df['demand'] - test_df['predicted'])
        / np.maximum(test_df['demand'], 1) * 100
    )

    zone_mape = test_df.groupby('location_id')['pct_error'].mean().reset_index()
    zone_mape = zone_mape.merge(zones, on='location_id')
    zone_mape = zone_mape[zone_mape['location_id'].isin(
        test_df.groupby('location_id')['demand'].mean()
        [lambda x: x > 5].index          # only zones with avg demand > 5
    )]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Best zones
    best = zone_mape.nsmallest(15, 'pct_error')
    axes[0].barh(best['zone_name'], best['pct_error'], color='steelblue')
    axes[0].set_title('Top 15 Most Accurate Zones (lowest MAPE)', fontsize=12)
    axes[0].set_xlabel('MAPE (%)')
    axes[0].invert_yaxis()

    # Worst zones
    worst = zone_mape.nlargest(15, 'pct_error')
    axes[1].barh(worst['zone_name'], worst['pct_error'], color='tomato')
    axes[1].set_title('Top 15 Hardest Zones to Predict (highest MAPE)', fontsize=12)
    axes[1].set_xlabel('MAPE (%)')
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig('models/zone_accuracy.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   Saved to models/zone_accuracy.png")


def main():
    print("=" * 50)
    print("  NYC TAXI DEMAND — MODEL EVALUATION")
    print("=" * 50)

    # Load model
    print(f"\n📂 Loading model from {MODEL_PATH}...")
    model = joblib.load(MODEL_PATH)
    print("   Model loaded successfully")

    # Load test data
    test_df = load_test_data()
    X_test  = test_df[FEATURES]
    y_test  = test_df['demand']

    # Predict
    print("\n🔮 Running predictions on test set...")
    y_pred = model.predict(X_test)
    y_pred = np.maximum(y_pred, 0)
    test_df['predicted'] = y_pred

    # Plot 1 — predicted vs actual scatter
    plot_predictions_vs_actual(y_test, y_pred)

    # Plot 2 — hourly pattern
    plot_hourly_pattern(test_df)

    # Plot 3 — SHAP feature importance (use sample of 2000 rows for speed)
    X_sample = X_test.sample(2000, random_state=42)
    shap_values = plot_shap_summary(model, X_sample)

    # Plot 4 — single prediction explanation
    plot_single_prediction_explanation(model, X_sample, idx=0)

    # Plot 5 — per zone accuracy
    plot_error_by_zone(test_df, DB_CONFIG)

    print("\n" + "=" * 50)
    print("  ✅ EVALUATION COMPLETE")
    print("  All plots saved to models/ folder")
    print("=" * 50)


if __name__ == "__main__":
    main()