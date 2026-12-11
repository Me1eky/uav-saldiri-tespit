
import pandas as pd
import json
from pathlib import Path

dosya = next(
    Path("data").rglob("Access Point Case2 Label.csv")
)

print("Case 2 veri seti okunuyor...")

df = pd.read_csv(
    dosya,
    encoding="latin1",
    low_memory=False
)

with open("models/features.json", "r") as f:
    features = json.load(f)

print("\n--- VERI SETI BOYUTU ---")
print("Satir sayisi:", len(df))
print("Sutun sayisi:", len(df.columns))

print("\n--- SUTUNLAR ---")
print(df.columns.tolist())

print("\n--- ETIKET DAGILIMI ---")

if "Label" in df.columns:
    print(df["Label"].value_counts(dropna=False))
else:
    print("Label sutunu bulunamadi.")

eksik = [s for s in features if s not in df.columns]

print("\n--- MODEL UYUMLULUGU ---")
print("Modelin bekledigi ozellik:", len(features))
print("Uyumlu ozellik:", len(features) - len(eksik))
print("Eksik ozellikler:", eksik)

print("\nInceleme tamamlandi.")

print("\n--- NORMAL SUTUNU ICERIGI ---")
print(df["Normal"].value_counts(dropna=False))

print("\n--- ILK 5 KAYIT ---")
print(df.iloc[:5, :8].to_string())

print("\n--- SON 5 SUTUN ---")
print(df.iloc[:5, -5:].to_string())