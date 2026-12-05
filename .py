
import pandas as pd
import json
from pathlib import Path

# Paths
DATA_PATH = Path("data/train.parquet")
OUTPUT_PATH = Path("models/dropdown_options.json")

# Read required columns only
print("Reading store_id and product_id...")

df = pd.read_parquet(
    DATA_PATH,
    columns=["store_id", "product_id"]
)

# Extract unique IDs
store_ids = sorted(df["store_id"].dropna().unique().tolist())
product_ids = sorted(df["product_id"].dropna().unique().tolist())

# Combine into one JSON
dropdown_options = {
    "store_ids": store_ids,
    "product_ids": product_ids
}

# Export
with open(OUTPUT_PATH, "w") as f:
    json.dump(dropdown_options, f, indent=2)

print("Extraction completed successfully!")
print(f"Total stores: {len(store_ids)}")
print(f"Total products: {len(product_ids)}")
print(f"Saved to: {OUTPUT_PATH}")
