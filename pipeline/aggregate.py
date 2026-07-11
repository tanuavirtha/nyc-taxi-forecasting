from pyspark.sql import functions as F


def aggregate_to_zone_hour(df):
    """
    Collapses 36M individual trip rows into zone-hour demand counts.

    Input:  one row per trip (36M rows)
    Output: one row per zone per hour (263 zones x 24 hours x 365 days)
            = roughly 2.3M rows
    """
    print("\n📊 Aggregating trips to zone-hour demand...")

    df_demand = df \
        .withColumn(
            "pickup_date",
            F.to_date("tpep_pickup_datetime")
        ) \
        .withColumn(
            "pickup_hour",
            F.hour("tpep_pickup_datetime")
        ) \
        .groupBy(
            "PULocationID",
            "pickup_date",
            "pickup_hour"
        ) \
        .agg(
            F.count("*").alias("demand"),
            F.avg("trip_distance").alias("avg_trip_distance"),
            F.avg("fare_amount").alias("avg_fare")
        ) \
        .withColumnRenamed("PULocationID", "location_id") \
        .orderBy("pickup_date", "pickup_hour", "location_id")

    print(f"   Aggregated row count: {df_demand.count():,}")
    print("   Sample output:")
    df_demand.show(5)

    return df_demand