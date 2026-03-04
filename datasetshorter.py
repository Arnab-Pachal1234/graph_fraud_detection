# Save this as make_small_csv.py
import pandas as pd

print("⏳ Reading first 50k rows...")
# Read only 50,000 rows (approx 100k nodes, well within the 200k limit)
df = pd.read_csv("data/raw/paysim_dataset.csv", nrows=50000)

output_path = "data/raw/paysim_small.csv"
df.to_csv(output_path, index=False)

print(f"✅ Created {output_path}! Use this file in the Importer.")