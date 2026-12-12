import pandas as pd
from pathlib import Path

dosyalar = {
    "Case 1": "UAV-Case1-Label.csv",
    "Case 2": "Access Point Case2 Label.csv",
    "Case 3": next(Path("data").glob("*Case3*.csv")).name
}

sutunlar = {}

for ad, dosya in dosyalar.items():
    df = pd.read_csv(
        Path("data") / dosya,
        encoding="latin1",
        low_memory=False
    )

    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace(
        "ï»¿", "", regex=False
    )

    sutunlar[ad] = set(df.columns)

    print("\n" + "=" * 60)
    print(ad)
    print("Veri boyutu:", df.shape)
    print("\nSutunlar:")
    print(df.columns.tolist())

    print("\nIlk 3 kayit:")
    print(df.head(3).to_string())

    print("\nSon sutundaki degerler:")
    print(df.iloc[:, -1].value_counts().head(20))

ortak = set.intersection(*sutunlar.values())

print("\n" + "=" * 60)
print("ORTAK SUTUN SAYISI:", len(ortak))

for sutun in sorted(ortak):
    print(sutun)