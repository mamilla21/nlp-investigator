import pandas as pd

df = pd.read_csv("data/raw/manifest.csv")
print(df.groupby(["company", "form"]).size().unstack(fill_value=0))
print("\nTotal documents:", len(df))
print("Total size (MB):", round(df["bytes"].sum() / 1e6, 1))
print("Date range:", df["filing_date"].min(), "to", df["filing_date"].max())