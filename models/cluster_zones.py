"""
cluster_zones.py — Groups NYC taxi zones into behaviour clusters.
Run this BEFORE retraining. It adds cluster_id to zone_hour_demand.
"""
import os
import pandas as pd
import numpy as np
import psycopg2
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DB_CONFIG = {
    "dbname": "nyc_taxi_db", "user": "taxi_user",
    "password": os.getenv("DB_PASSWORD", ""), "host": "localhost"
}


def load_zone_stats():
    """
    Build a feature profile for each zone based on demand patterns.
    These features describe HOW each zone behaves — not raw demand.
    """
    print("\n📦 Loading zone demand profiles...")
    conn = psycopg2.connect(**DB_CONFIG)

    query = """
        SELECT
            location_id,
            AVG(demand)                                    AS avg_demand,
            MAX(demand)                                    AS peak_demand,
            STDDEV(demand)                                 AS std_demand,
            AVG(CASE WHEN pickup_hour BETWEEN 7 AND 9
                     OR pickup_hour BETWEEN 17 AND 19
                     THEN demand ELSE 0 END)               AS rush_hour_avg,
            AVG(CASE WHEN is_weekend THEN demand ELSE 0 END)  AS weekend_avg,
            AVG(CASE WHEN NOT is_weekend THEN demand ELSE 0 END) AS weekday_avg,
            AVG(CASE WHEN pickup_hour BETWEEN 0 AND 5
                     THEN demand ELSE 0 END)               AS night_avg
        FROM zone_hour_demand
        GROUP BY location_id
        HAVING AVG(demand) >= 10
        ORDER BY location_id
    """

    df = pd.read_sql(query, conn)
    conn.close()

    print(f"   Zones with avg demand >= 10: {len(df)}")
    return df


def build_clusters(zone_stats, n_clusters=5):
    """
    Run K-means clustering on zone behaviour profiles.
    StandardScaler normalizes features so high-demand zones
    don't dominate the clustering.
    """
    print(f"\n🔵 Running K-means with {n_clusters} clusters...")

    features = [
        'avg_demand', 'peak_demand', 'std_demand',
        'rush_hour_avg', 'weekend_avg', 'weekday_avg', 'night_avg'
    ]

    X = zone_stats[features].fillna(0)

    # Normalize — essential for K-means
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    zone_stats['cluster_id'] = kmeans.fit_predict(X_scaled)

    # Print cluster profiles so you can understand what each cluster means
    print("\n📊 Cluster Profiles:")
    print("-" * 60)
    for c in range(n_clusters):
        cluster = zone_stats[zone_stats['cluster_id'] == c]
        print(f"\nCluster {c} — {len(cluster)} zones")
        print(f"  Avg demand    : {cluster['avg_demand'].mean():.1f} pickups/hour")
        print(f"  Peak demand   : {cluster['peak_demand'].mean():.1f} pickups/hour")
        print(f"  Rush hour avg : {cluster['rush_hour_avg'].mean():.1f}")
        print(f"  Weekend avg   : {cluster['weekend_avg'].mean():.1f}")
        print(f"  Night avg     : {cluster['night_avg'].mean():.1f}")

    return zone_stats[['location_id', 'cluster_id']]


def save_clusters_to_db(cluster_df):
    """
    Add cluster_id column to zone_hour_demand table.
    """
    print("\n💾 Saving cluster IDs to database...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Add column if it doesn't exist
    cur.execute("""
        ALTER TABLE zone_hour_demand
        ADD COLUMN IF NOT EXISTS cluster_id INTEGER
    """)

    # Update each zone
    for _, row in cluster_df.iterrows():
        cur.execute("""
            UPDATE zone_hour_demand
            SET cluster_id = %s
            WHERE location_id = %s
        """, (int(row['cluster_id']), int(row['location_id'])))

    conn.commit()
    cur.close()
    conn.close()
    print(f"   Updated {len(cluster_df)} zones with cluster IDs ✅")


def plot_clusters(zone_stats):
    """
    Scatter plot of zones coloured by cluster.
    x = avg demand, y = rush hour avg
    """
    print("\n📈 Generating cluster plot...")

    colors = ['steelblue', 'orange', 'green', 'red', 'purple']
    plt.figure(figsize=(10, 6))

    for c in range(zone_stats['cluster_id'].nunique()):
        cluster = zone_stats[zone_stats['cluster_id'] == c]
        plt.scatter(
            cluster['avg_demand'],
            cluster['rush_hour_avg'],
            label=f'Cluster {c} ({len(cluster)} zones)',
            color=colors[c], alpha=0.7, s=80
        )

    plt.xlabel('Average Demand (pickups/hour)', fontsize=12)
    plt.ylabel('Rush Hour Average', fontsize=12)
    plt.title('NYC Taxi Zone Clusters', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/zone_clusters.png', dpi=150)
    plt.show()
    print("   Saved to models/zone_clusters.png")


if __name__ == "__main__":
    print("=" * 50)
    print("  NYC TAXI ZONE CLUSTERING")
    print("=" * 50)

    zone_stats  = load_zone_stats()
    cluster_df  = build_clusters(zone_stats)
    save_clusters_to_db(cluster_df)
    plot_clusters(zone_stats)

    print("\n✅ Clustering complete!")
    print("   Now retrain with: python3 models/train.py")
