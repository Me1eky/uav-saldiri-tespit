import csv
from pathlib import Path

dosyalar = [
    "UAV-Case1-Label.csv",
    "Access Point Case2 Label.csv"
]

for isim in dosyalar:
    dosya = next(Path("data").rglob(isim))

    print("\n---", isim, "---")

    with open(dosya, encoding="latin1", newline="") as f:
        reader = csv.reader(f)

        baslik = next(reader)
        kayit = next(reader)

        print("Baslik sayisi:", len(baslik))
        print("Deger sayisi:", len(kayit))

        for i, (sutun, deger) in enumerate(
            zip(baslik, kayit)
        ):
            print(i, sutun, "=>", deger)