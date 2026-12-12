import pandas as pd
import numpy as np
from pathlib import Path

dosya = next(Path("data").glob("*Case3*.csv"))
df = pd.read_csv(dosya, encoding="latin1")

df.columns = df.columns.str.strip()

print("Veri boyutu:", df.shape)
print("Eksik etiket:", df["label"].isna().sum())
print("Tekrar eden kayit:", df.duplicated().sum())

X = df.drop(columns=["label"])
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

print("\nEksik degerler:")
print(X.isna().sum())

print("\nSabit sutunlar:")
print(X.columns[X.nunique() <= 1].tolist())

print("\nSutun istatistikleri:")
print(X.describe().T.to_string())

kontrol = X.copy()
kontrol["label"] = df["label"]

ozellikler = X.columns.tolist()

celiski = kontrol.groupby(
    ozellikler, dropna=False
)["label"].nunique()

print("\nFarkli etiketli ayni kayit gruplari:")
print((celiski > 1).sum())

print("\nSinif dagilimi:")
print(df["label"].value_counts())