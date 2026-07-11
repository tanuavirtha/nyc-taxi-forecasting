"""
improve_features.py — Adds weather and holiday features to zone_hour_demand.
Run once before retraining.
"""
import os
import requests
import pandas as pd
import psycopg2
import numpy as np
from datetime import date

DB_CONFIG = {
    "dbname": "nyc_taxi_db", "user": "taxi_user",
    "password": os.getenv("DB_PASSWORD", ""), "host": "localhost"
}

# ── US Federal holidays + major NYC dates 2023 ──
HOLIDAYS_2023 = [
    "2023-01-01",  # New Year's Day
    "2023-01-02",  # New Year's observed
    "2023-01-16",  # MLK Day
    "2023-02-20",  # Presidents Day
    "2023-05-29",  # Memorial Day
    "2023-06-19",  # Juneteenth
    "2023-07-04",  # Independence Day
    "2023-09-04",  # Labor Day
    "2023-10-09",  # Columbus Day
    "2023-11-10",  # Veterans Day observed
    "2023-11-23",  # Thanksgiving
    "2023-11-24",  # Black Friday (high demand)
    "2023-12-24",  # Christmas Eve
    "2023-12-25",  # Christmas
    "2023-12-31",  # New Year's Eve (huge demand spike)
]


def fetch_weather():
    print("\n🌦️  Fetching 2023 NYC weather from Open-Meteo...")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "hourly": "temperature_2m,precipitation,windspeed_10m",
        "timezone": "America/New_York"
    }

    resp = requests.get(url, params=params)
    if resp.status_code != 200:
        raise Exception(f"Weather API failed: {resp.status_code}")

    data = resp.json()
    df = pd.DataFrame({
        "weather_datetime": pd.to_datetime(data["hourly"]["time"]),
        "temperature_c":    data["hourly"]["temperature_2m"],
        "precipitation":    data["hourly"]["precipitation"],
        "wind_speed":       data["hourly"]["windspeed_10m"]
    })

    print(f"   Fetched {len(df):,} hourly weather records")
    return df


def load_weather_to_db(df):
    print("\n💾 Loading weather into weather_hourly table...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Clear existing
    cur.execute("TRUNCATE TABLE weather_hourly")

    rows = [
        (str(row.weather_datetime), row.temperature_c,
         row.precipitation, row.wind_speed)
        for row in df.itertuples(index=False)
    ]

    cur.executemany("""
        INSERT INTO weather_hourly
            (weather_datetime, temperature_c, precipitation, wind_speed)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT DO NOTHING
    """, rows)

    conn.commit()
    cur.close()
    conn.close()
    print(f"   Loaded {len(rows):,} weather rows ✅")


def update_demand_with_weather(weather_df):
    print("\n🔗 Joining weather to zone_hour_demand...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Build a date+hour → weather lookup
    weather_df['pickup_date'] = weather_df['weather_datetime'].dt.date
    weather_df['pickup_hour'] = weather_df['weather_datetime'].dt.hour
    weather_lookup = weather_df.set_index(['pickup_date', 'pickup_hour'])

    updated = 0
    for (d, h), row in weather_lookup.iterrows():
        cur.execute("""
            UPDATE zone_hour_demand
            SET temperature_c = %s,
                precipitation  = %s,
                wind_speed     = %s
            WHERE pickup_date = %s
              AND pickup_hour  = %s
        """, (
            float(row.temperature_c),
            float(row.precipitation),
            float(row.wind_speed),
            str(d), int(h)
        ))
        updated += cur.rowcount

    conn.commit()
    cur.close()
    conn.close()
    print(f"   Updated {updated:,} rows with weather ✅")


def update_demand_with_holidays():
    print("\n📅 Adding holiday flags...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Reset all to false first
    cur.execute("UPDATE zone_hour_demand SET is_holiday = FALSE")

    for holiday in HOLIDAYS_2023:
        cur.execute("""
            UPDATE zone_hour_demand
            SET is_holiday = TRUE
            WHERE pickup_date = %s
        """, (holiday,))
        print(f"   Flagged {holiday} ({cur.rowcount} rows)")

    conn.commit()
    cur.close()
    conn.close()
    print("   Holiday flags added ✅")


def verify():
    print("\n✅ Verifying updates...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM weather_hourly")
    print(f"   Weather rows     : {cur.fetchone()[0]:,}")

    cur.execute("SELECT COUNT(*) FROM zone_hour_demand WHERE temperature_c IS NOT NULL")
    print(f"   Demand with weather : {cur.fetchone()[0]:,}")

    cur.execute("SELECT COUNT(*) FROM zone_hour_demand WHERE is_holiday = TRUE")
    print(f"   Holiday rows     : {cur.fetchone()[0]:,}")

    cur.execute("""
        SELECT AVG(temperature_c), AVG(precipitation)
        FROM zone_hour_demand
        WHERE temperature_c IS NOT NULL
    """)
    row = cur.fetchone()
    print(f"   Avg temperature  : {row[0]:.1f}°C")
    print(f"   Avg precipitation: {row[1]:.2f}mm")

    conn.close()


if __name__ == "__main__":
    print("=" * 50)
    print("  ADDING WEATHER + HOLIDAY FEATURES")
    print("=" * 50)

    weather_df = fetch_weather()
    load_weather_to_db(weather_df)
    update_demand_with_weather(weather_df)
    update_demand_with_holidays()
    verify()

    print("\n✅ Done! Now retrain with: python3 models/train.py")
