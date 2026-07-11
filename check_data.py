import pandas as pd

df = pd.read_parquet("data/raw/yellow_taxi/yellow_tripdata_2023-01.parquet")

print("Shape:", df.shape)
print("\nColumns:", list(df.columns))
print("\nSample rows:")
print(df.head(3))
print("\nNull counts:")
print(df.isnull().sum())
