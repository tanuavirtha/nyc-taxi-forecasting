import os
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import psycopg2

# DB connection
conn = psycopg2.connect(
    dbname="nyc_taxi_db",
    user="taxi_user",
    password=os.getenv("DB_PASSWORD", ""),
    host="localhost"
)
cur = conn.cursor()

# Load the CSV
df = pd.read_csv("data/reference/taxi_zone_lookup.csv")
print(f"Loaded {len(df)} zones from CSV")
print(df.head())

# Insert into taxi_zones
for _, row in df.iterrows():
    cur.execute("""
        INSERT INTO taxi_zones (location_id, zone_name, borough, service_zone)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (location_id) DO NOTHING
    """, (
        int(row['LocationID']),
        row['Zone'],
        row['Borough'],
        row['service_zone']
    ))

conn.commit()
cur.close()
conn.close()

print("✅ Taxi zones loaded into database successfully!")
