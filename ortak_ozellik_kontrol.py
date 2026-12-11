import pandas as pd
from pathlib import Path

ozellikler = [
    "frame.encap_type",
    "frame.len",
    "frame.time_delta_displayed",
    "udp.srcport",
    "udp.dstport",
    "udp.length"
]

for isim in [
    "UAV-Case1-Label.csv",
    "Access Point Case2 Label.csv"
]:
    dosya = next(Path("data").rglob(isim))

    df = pd.read_csv(
        dosya,
        encoding="latin1",
        low_memory=False
    )

    df.columns = df.columns.str.replace(
        "ï»¿", "", regex=False
    )

    print("\n---", isim, "---")

    for sutun in ozellikler:
        veri = pd.to_numeric(
            df[sutun], errors="coerce"
        )

        print("\n", sutun)
        print(veri.describe())
        print("Eksik:", veri.isna().sum())