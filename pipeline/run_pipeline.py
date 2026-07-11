"""
run_pipeline.py — Batched pipeline with monthly boundary fix.
Loads previous month's tail as context so lag features are correct
for the first 7 days of each month.
"""

import time
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from spark_session import get_spark_session
from clean import clean_data, select_relevant_columns
from aggregate import aggregate_to_zone_hour
from features import run_feature_engineering
from writer import write_to_postgres

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Only 2024 and 2025 — 2023 boundary is already fine
BATCHES = []
for month in [f"{m:02d}" for m in range(1, 13)]:
    BATCHES.append((
        f"2024-{month}", 2024,
        f"{PROJECT_ROOT}/data/raw/yellow_taxi_2024/yellow_tripdata_2024-{month}.parquet"
    ))
for month in [f"{m:02d}" for m in range(1, 9)]:
    BATCHES.append((
        f"2025-{month}", 2025,
        f"{PROJECT_ROOT}/data/raw/yellow_taxi_2025/yellow_tripdata_2025-{month}.parquet"
    ))


def get_previous_month_context(spark, label, year, month_num):
    """
    Load the last 7 days of the previous month from PostgreSQL.
    This gives PySpark enough history to compute lag_168h and lag_336h
    for the first days of the current month.
    """
    import psycopg2
    import pandas as pd
    from datetime import date, timedelta

    # Figure out the last 7 days of the previous month
    if month_num == 1:
        prev_year  = year - 1
        prev_month = 12
    else:
        prev_year  = year
        prev_month = month_num - 1

    # Last day of previous month
    if prev_month == 12:
        last_day = date(prev_year, 12, 31)
    else:
        last_day = date(prev_year, prev_month + 1, 1) - timedelta(days=1)

    first_context_day = last_day - timedelta(days=13)  # 14 days back for lag_336h safety

    print(f"   Loading context from {first_context_day} to {last_day}...")

    conn = psycopg2.connect(
        dbname="nyc_taxi_db", user="taxi_user",
        password=os.getenv("DB_PASSWORD", ""), host=os.getenv("DB_HOST", "localhost")
    )

    query = f"""
        SELECT
            location_id,
            pickup_date,
            pickup_hour,
            demand
        FROM zone_hour_demand
        WHERE pickup_date >= '{first_context_day}'
          AND pickup_date <= '{last_day}'
        ORDER BY location_id, pickup_date, pickup_hour
    """

    pdf = pd.read_sql(query, conn)
    conn.close()

    if pdf.empty:
        print(f"   No context rows found for previous month")
        return None

    print(f"   Context rows loaded: {len(pdf):,}")

    # Add dummy columns needed by the pipeline
    pdf['tpep_pickup_datetime'] = pd.to_datetime(
        pdf['pickup_date'].astype(str) + ' ' + pdf['pickup_hour'].astype(str) + ':00:00'
    )
    pdf['tpep_dropoff_datetime'] = pdf['tpep_pickup_datetime']
    pdf['PULocationID']   = pdf['location_id']
    pdf['DOLocationID']   = pdf['location_id']
    pdf['trip_distance']  = 1.0
    pdf['fare_amount']    = 10.0
    pdf['passenger_count']= 1.0
    pdf['_is_context']    = True   # flag to exclude from writing

    return pdf


def process_month(spark, label, year, filepath):
    import pandas as pd
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    month_num = int(label.split('-')[1])

    print(f"\n{'='*50}")
    print(f"  Processing {label} (with boundary fix)")
    print(f"{'='*50}")

    if not os.path.exists(filepath):
        print(f"   File not found, skipping")
        return

    # Load current month
    pdf = pd.read_parquet(filepath, columns=[
        "tpep_pickup_datetime", "tpep_dropoff_datetime",
        "PULocationID", "DOLocationID",
        "trip_distance", "fare_amount", "passenger_count"
    ])
    pdf["PULocationID"]    = pdf["PULocationID"].astype("Int32")
    pdf["DOLocationID"]    = pdf["DOLocationID"].astype("Int32")
    pdf["passenger_count"] = pdf["passenger_count"].astype("float64")
    print(f"   Current month rows: {len(pdf):,}")

    # Clean current month
    df_current = spark.createDataFrame(pdf)
    df_current = clean_data(df_current, year=year)
    df_current = select_relevant_columns(df_current)
    df_current = aggregate_to_zone_hour(df_current)

    # Get current month date range for filtering later
    current_month_start = f"{year}-{month_num:02d}-01"

    # Load previous month context from DB
    ctx_pdf = get_previous_month_context(spark, label, year, month_num)

    if ctx_pdf is not None:
        # Convert context to spark and aggregate (it's already aggregated, just need demand col)
        ctx_spark = spark.createDataFrame(
            ctx_pdf[['location_id', 'pickup_date', 'pickup_hour', 'demand']].rename(
                columns={'pickup_date': 'pickup_date', 'pickup_hour': 'pickup_hour'}
            )
        )
        ctx_spark = ctx_spark.withColumn('pickup_date', F.to_date('pickup_date'))

        # Rename location_id to match current month schema
        # Combine context + current month for feature engineering
        combined = ctx_spark.unionByName(df_current, allowMissingColumns=True)
        combined = combined.fillna(0, subset=['demand'])
    else:
        combined = df_current

    # Run feature engineering on combined data
    combined = run_feature_engineering(combined)

    # Filter back to current month only before writing
    combined = combined.filter(F.col("pickup_date") >= current_month_start)
    print(f"   Rows after filtering to current month: {combined.count():,}")

    # Write to DB
    write_to_postgres(combined)
    print(f"✅ {label} done")


def run_pipeline():
    start = time.time()
    print("=" * 50)
    print("  NYC TAXI — 2024+2025 PIPELINE (BOUNDARY FIX)")
    print("=" * 50)

    spark = get_spark_session()

    for label, year, filepath in BATCHES:
        t = time.time()
        process_month(spark, label, year, filepath)
        elapsed = time.time() - t
        print(f"   Time: {int(elapsed//60)}m {int(elapsed%60)}s")

    total = time.time() - start
    print(f"\n✅ ALL DONE in {int(total//60)}m {int(total//60)}s")
    spark.stop()


if __name__ == "__main__":
    run_pipeline()
