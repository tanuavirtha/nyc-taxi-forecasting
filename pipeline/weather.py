import requests
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, FloatType, IntegerType
)


def fetch_weather_data(spark):
    """
    Fetches hourly NYC weather for all of 2023 from Open-Meteo API.
    Open-Meteo is free, no API key needed.

    Returns a Spark DataFrame with hourly weather records.
    """
    print("\n🌦️  Fetching NYC weather data from Open-Meteo...")

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": 40.7128,        # NYC coordinates
        "longitude": -74.0060,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "hourly": "temperature_2m,precipitation,windspeed_10m,weathercode",
        "timezone": "America/New_York",
        "temperature_unit": "celsius"
    }

    response = requests.get(url, params=params)

    if response.status_code != 200:
        raise Exception(f"Weather API failed: {response.status_code} {response.text}")

    data = response.json()

    # Build a pandas DataFrame from the API response
    weather_df = pd.DataFrame({
        "weather_datetime": pd.to_datetime(data["hourly"]["time"]),
        "temperature_c":    data["hourly"]["temperature_2m"],
        "precipitation":    data["hourly"]["precipitation"],
        "wind_speed":       data["hourly"]["windspeed_10m"],
        "weather_code":     data["hourly"]["weathercode"]
    })

    print(f"   Fetched {len(weather_df):,} hourly weather records")

    # Convert pandas DataFrame to Spark DataFrame
    schema = StructType([
        StructField("weather_datetime", StringType(), True),
        StructField("temperature_c",    FloatType(),  True),
        StructField("precipitation",    FloatType(),  True),
        StructField("wind_speed",       FloatType(),  True),
        StructField("weather_code",     IntegerType(),True)
    ])

    weather_df["weather_datetime"] = weather_df["weather_datetime"].astype(str)
    spark_weather = spark.createDataFrame(weather_df, schema=schema)
    spark_weather = spark_weather.withColumn(
        "weather_datetime",
        F.to_timestamp("weather_datetime")
    )

    return spark_weather


def join_weather_to_demand(df_demand, df_weather):
    """
    Joins weather data to zone-hour demand table.
    Matches on date + hour so every zone-hour row
    gets the weather conditions for that exact hour.
    """
    print("\n🔗 Joining weather data to demand table...")

    # Add date and hour columns to weather for joining
    df_weather_keyed = df_weather \
        .withColumn("pickup_date", F.to_date("weather_datetime")) \
        .withColumn("pickup_hour", F.hour("weather_datetime")) \
        .drop("weather_datetime")

    # Left join — keep all demand rows, attach weather where available
    df_joined = df_demand.join(
        df_weather_keyed,
        on=["pickup_date", "pickup_hour"],
        how="left"
    )

    print(f"   Joined row count: {df_joined.count():,}")

    return df_joined