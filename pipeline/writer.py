from pyspark.sql import functions as F
import os
from dotenv import load_dotenv
import psycopg2

load_dotenv()

DB_NAME     = os.getenv("DB_NAME", "nyc_taxi_db")
DB_USER     = os.getenv("DB_USER", "taxi_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_HOST     = os.getenv("DB_HOST", "localhost")
DB_PORT     = os.getenv("DB_PORT", "5432")

JDBC_URL = f"jdbc:postgresql://{DB_HOST}:{DB_PORT}/{DB_NAME}"


def write_to_postgres(df, table_name="zone_hour_demand"):
    print(f"\n💾 Writing to PostgreSQL table: {table_name}...")

    df_final = df.select(
        "pickup_date", "pickup_hour", "location_id", "demand",
        "day_of_week", "is_weekend", "month",
        "lag_1h", "lag_2h", "lag_24h", "lag_48h", "lag_168h", "lag_336h",
        "rolling_7d_avg"
    ) \
    .withColumn("pickup_date",    F.col("pickup_date").cast("date")) \
    .withColumn("pickup_hour",    F.col("pickup_hour").cast("integer")) \
    .withColumn("location_id",    F.col("location_id").cast("integer")) \
    .withColumn("demand",         F.col("demand").cast("integer")) \
    .withColumn("day_of_week",    F.col("day_of_week").cast("integer")) \
    .withColumn("is_weekend",     F.col("is_weekend").cast("boolean")) \
    .withColumn("month",          F.col("month").cast("integer")) \
    .withColumn("lag_1h",         F.col("lag_1h").cast("float")) \
    .withColumn("lag_2h",         F.col("lag_2h").cast("float")) \
    .withColumn("lag_24h",        F.col("lag_24h").cast("float")) \
    .withColumn("lag_48h",        F.col("lag_48h").cast("float")) \
    .withColumn("lag_168h",       F.col("lag_168h").cast("float")) \
    .withColumn("lag_336h",       F.col("lag_336h").cast("float")) \
    .withColumn("rolling_7d_avg", F.col("rolling_7d_avg").cast("float"))

    pdf = df_final.toPandas()

    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER,
        password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    cur = conn.cursor()

    insert_sql = """
        INSERT INTO zone_hour_demand
            (pickup_date, pickup_hour, location_id, demand,
             day_of_week, is_weekend, month,
             lag_1h, lag_2h, lag_24h, lag_48h, lag_168h, lag_336h,
             rolling_7d_avg)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (pickup_date, pickup_hour, location_id) DO UPDATE SET
            lag_2h   = EXCLUDED.lag_2h,
            lag_48h  = EXCLUDED.lag_48h,
            lag_336h = EXCLUDED.lag_336h
    """

    rows = [tuple(row) for row in pdf.itertuples(index=False)]
    cur.executemany(insert_sql, rows)
    conn.commit()

    print(f"✅ Successfully wrote {len(rows):,} rows to {table_name}")
    cur.close()
    conn.close()
