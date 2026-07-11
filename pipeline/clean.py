from pyspark.sql import functions as F
import pandas as pd
import os


def read_raw_data(spark, data_path):
    print(f"\nReading parquet files from {data_path}")

    files = sorted([
        os.path.join(data_path, f)
        for f in os.listdir(data_path)
        if f.endswith(".parquet")
    ])

    print(f"   Found {len(files)} parquet files")

    dfs = []
    for f in files:
        print(f"   Reading {os.path.basename(f)}...")
        pdf = pd.read_parquet(f, columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
            "trip_distance",
            "fare_amount",
            "passenger_count"
        ])
        pdf["PULocationID"]    = pdf["PULocationID"].astype("Int32")
        pdf["DOLocationID"]    = pdf["DOLocationID"].astype("Int32")
        pdf["passenger_count"] = pdf["passenger_count"].astype("float64")
        dfs.append(pdf)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"   Total rows: {len(combined):,}")
    df = spark.createDataFrame(combined)
    return df


def clean_data(df, year=None):
    print("\nCleaning data...")
    before = df.count()

    df_clean = df \
        .filter(F.col("PULocationID").isNotNull()) \
        .filter(F.col("DOLocationID").isNotNull()) \
        .filter(F.col("tpep_pickup_datetime").isNotNull()) \
        .filter(F.col("tpep_dropoff_datetime").isNotNull()) \
        .filter(F.col("fare_amount") > 0) \
        .filter(F.col("trip_distance") > 0.1) \
        .filter(F.col("trip_distance") < 100) \
        .filter(F.col("PULocationID").between(1, 263)) \
        .filter(F.col("DOLocationID").between(1, 263)) \
        .filter(F.col("tpep_pickup_datetime") < F.col("tpep_dropoff_datetime"))

    # Only filter by year if specified
    if year is not None:
        df_clean = df_clean.filter(F.year("tpep_pickup_datetime") == year)

    after = df_clean.count()
    removed = before - after
    print(f"   Before : {before:,}")
    print(f"   After  : {after:,}")
    print(f"   Removed: {removed:,} ({removed/before*100:.1f}%)")
    return df_clean


def select_relevant_columns(df):
    print("\nSelecting relevant columns...")
    return df.select(
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "fare_amount",
        "passenger_count"
    )
