import pandas as pd
import numpy as np
from pathlib import Path

dosya = next(Path("data").glob("*Case3*.csv"))
df = pd.read_csv(dosya, encoding="latin1")

df.columns = df.columns.str.strip()

print("Baslangic kayit sayisi:", len(df))

df = df.dropna(subset=["label"]).copy()

df["Target"] = (
    df["label"].str.strip().str.lower() != "normal"
).astype(int)

X = df.drop(columns=["label", "Target"])
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Negatif zaman degerlerini eksik deger olarak isle
for sutun in X.columns:
    if "iat" in sutun or sutun == "flow_duration":
        X[sutun] = X[sutun].mask(X[sutun] < 0)

# Sabit sutunlari kaldir
sabit = X.columns[X.nunique() <= 1].tolist()
X = X.drop(columns=sabit)

print("Kaldirilan sabit sutunlar:", sabit)

# Modelin kullanacagi sayisal formata donustur
X = X.astype(np.float32)

ozellikler = X.columns.tolist()

temiz = X.copy()
temiz["Target"] = df["Target"]

# Tekrar eden kayitlari kaldir
once = len(temiz)
temiz = temiz.drop_duplicates()

print("Silinen tekrar:", once - len(temiz))

# Ayni ozelliklere sahip normal ve saldiri kayitlari
celiski = temiz.duplicated(
    subset=ozellikler, keep=False
)

print("Celiskili kayit:", celiski.sum())

temiz = temiz.loc[~celiski].copy()

print("\nTemiz veri boyutu:", temiz.shape)

print("\nSinif dagilimi:")
print(temiz["Target"].value_counts())

temiz.to_csv(
    "data/temiz_gcs_verisi.csv",
    index=False
)

print("\nTemiz veri kaydedildi.")