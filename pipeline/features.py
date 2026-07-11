from pyspark.sql import functions as F
from pyspark.sql.window import Window


def engineer_time_features(df):
    print("\n⚙️  Engineering time features...")
    df_time = df \
        .withColumn("day_of_week", F.dayofweek("pickup_date")) \
        .withColumn("is_weekend", F.col("day_of_week").isin([1, 7])) \
        .withColumn("month", F.month("pickup_date")) \
        .withColumn("day_of_month", F.dayofmonth("pickup_date")) \
        .withColumn("week_of_year", F.weekofyear("pickup_date")) \
        .withColumn("is_rush_hour",
            (F.col("is_weekend") == False) &
            (F.col("pickup_hour").between(7, 9) | F.col("pickup_hour").between(17, 19))
        )
    return df_time


def engineer_lag_features(df):
    print("\n⚙️  Engineering lag features...")
    window_zone = Window \
        .partitionBy("location_id") \
        .orderBy("pickup_date", "pickup_hour")

    df_lag = df \
        .withColumn("lag_1h",   F.lag("demand", 1).over(window_zone)) \
        .withColumn("lag_2h",   F.lag("demand", 2).over(window_zone)) \
        .withColumn("lag_24h",  F.lag("demand", 24).over(window_zone)) \
        .withColumn("lag_48h",  F.lag("demand", 48).over(window_zone)) \
        .withColumn("lag_168h", F.lag("demand", 168).over(window_zone)) \
        .withColumn("lag_336h", F.lag("demand", 336).over(window_zone))
    return df_lag


def engineer_rolling_features(df):
    print("\n⚙️  Engineering rolling average features...")
    window_rolling = Window \
        .partitionBy("location_id") \
        .orderBy("pickup_date", "pickup_hour") \
        .rowsBetween(-168, -1)

    df_rolling = df \
        .withColumn("rolling_7d_avg", F.avg("demand").over(window_rolling))
    return df_rolling


def drop_nulls_from_lags(df):
    print("\n🗑️  Dropping rows with null lag features...")
    before = df.count()

    df_clean = df.filter(
        F.col("lag_1h").isNotNull() &
        F.col("lag_2h").isNotNull() &
        F.col("lag_24h").isNotNull() &
        F.col("lag_48h").isNotNull() &
        F.col("lag_168h").isNotNull() &
        F.col("lag_336h").isNotNull()
    )

    after = df_clean.count()
    print(f"   Dropped {before - after:,} rows with null lags")
    print(f"   Final row count: {after:,}")
    return df_clean


def run_feature_engineering(df):
    df = engineer_time_features(df)
    df = engineer_lag_features(df)
    df = engineer_rolling_features(df)
    df = drop_nulls_from_lags(df)
    return df
