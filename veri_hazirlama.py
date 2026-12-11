from pathlib import Path
import pandas as pd
import numpy as np

dosya = next(Path("data").rglob("UAV-Case1-Label.csv"))

print("Veri seti okunuyor...")

df = pd.read_csv(
    dosya,
    encoding="latin1",
    low_memory=False
)

print("Baslangic kayit sayisi:", len(df))

# Etiketi eksik kayitlari temizle
df = df.dropna(subset=["Label"])

df["Label"] = df["Label"].str.strip()

df = df[
    ~df["Label"].str.lower().isin(["", "nan", "label"])
].copy()

# Etiket isimlerini duzenle
df["Label"] = df["Label"].replace({
    "replay": "Replay",
    "Reconnassiance": "Reconnaissance"
})

# Kimlik ve zaman kaynakli ezberlemeyi azalt
cikarilacak = [
    "frame.number",
    "frame.time_epoch",
    "frame.time_relative",
    "ip.src",
    "ip.dst",
    "wlan.bssid",
    "wlan.seq",
    "radiotap.mactime",
    "radiotap.timestamp.ts",
    "wlan_radio.start_tsf",
    "wlan_radio.timestamp",
    "tcp.ack"
]

df = df.drop(columns=cikarilacak, errors="ignore")

# Ozellikleri sayisal formata donustur
for sutun in df.columns:
    if sutun != "Label":
        df[sutun] = pd.to_numeric(
            df[sutun],
            errors="coerce"
        )

df = df.replace([np.inf, -np.inf], np.nan)

# Tamamen eksik veya sabit ozellikleri kaldir
sabit_sutunlar = [
    s for s in df.columns
    if s != "Label" and df[s].nunique() <= 1
]

df = df.drop(columns=sabit_sutunlar)

# Tekrarlanan kayitlari temizle
df = df.drop_duplicates()

# Ikili siniflandirma hedefi
df["Target"] = (df["Label"] != "Normal").astype(int)

# Temiz veriyi kaydet
df.to_csv(
    "data/temiz_uav_verisi.csv",
    index=False
)

print("\n--- TEMIZLEME SONUCLARI ---")
print("Kalan kayit sayisi:", len(df))
print("Sutun sayisi:", len(df.columns))

print("\nSaldiri turleri:")
print(df["Label"].value_counts())

print("\nIkili sinif dagilimi:")
print(df["Target"].value_counts())

print("\nKaldirilan sabit sutunlar:")
print(sabit_sutunlar)

print("\nKalan eksik degerler:")
print(df.isna().sum().sort_values(ascending=False))

print("\nVeri hazirlama tamamlandi.")