from pathlib import Path
import pandas as pd

dosya = next(Path("data").rglob("UAV-Case1-Label.csv"))

print("Veri setinin tamami okunuyor...")

df = pd.read_csv(dosya, encoding="latin1", low_memory=False)

print("\n--- VERI SETI BOYUTU ---")
print("Toplam satir:", df.shape[0])
print("Toplam sutun:", df.shape[1])

print("\n--- ETIKET DAGILIMI ---")
print(df["Label"].value_counts(dropna=False))

print("\n--- ETIKET YUZDELERI ---")
print(df["Label"].value_counts(normalize=True) * 100)

print("\n--- SABIT DEGERLI SUTUNLAR ---")
sabit = df.columns[df.nunique(dropna=False) <= 1]
print(sabit.tolist())
print("Toplam:", len(sabit))

print("\n--- EKSIK VERILER ---")
print("Toplam eksik deger:", df.isnull().sum().sum())

print("\n--- TEKRARLANAN SATIRLAR ---")
print(df.duplicated().sum())

print("\n--- VERI TIPLERI ---")
print(df.dtypes)

print("\nInceleme tamamlandi.")