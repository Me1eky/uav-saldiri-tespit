import json
import time
import numpy as np
import pandas as pd
import onnxruntime as ort
from pathlib import Path

print("UAV Siber Guvenlik Sistemi")
print("1 - UAV Ag Paketi Modeli")
print("2 - GCS Ag Akisi Modeli")

secim = input("Model seciniz (1/2): ").strip()

if secim == "1":
    model_path = "models/uav_saldiri_modeli.onnx"
    features_path = "models/features.json"
    test_path = "data/X_test.csv"
    label_path = "data/y_test.csv"

elif secim == "2":
    model_path = "models/gcs_saldiri_modeli.onnx"
    features_path = "models/gcs_features.json"
    test_path = "data/gcs_X_test.csv"
    label_path = "data/gcs_y_test.csv"

else:
    print("Gecersiz secim.")
    raise SystemExit

for dosya in [
    model_path, features_path,
    test_path, label_path
]:
    if not Path(dosya).exists():
        print("Dosya bulunamadi:", dosya)
        raise SystemExit

with open(features_path, "r") as f:
    features = json.load(f)

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

df = pd.read_csv(test_path)
y = pd.read_csv(label_path)["Target"]

df = pd.concat([
    df.loc[y == 0].sample(5, random_state=42),
    df.loc[y == 1].sample(5, random_state=42)
]).sample(frac=1, random_state=42)

gercek = y.loc[df.index].to_numpy()

X = df[features].to_numpy(dtype=np.float32)

dogru = 0
sureler = []

print("\nSaldiri tespit sistemi baslatildi.\n")

for i, kayit in enumerate(X):

    baslangic = time.perf_counter()

    outputs = session.run(
        None,
        {input_name: kayit.reshape(1, -1)}
    )

    tahmin = int(outputs[0].reshape(-1)[0])

    sure = (time.perf_counter() - baslangic) * 1000
    sureler.append(sure)

    durum = "SALDIRI" if tahmin == 1 else "NORMAL"
    gercek_durum = "SALDIRI" if gercek[i] == 1 else "NORMAL"

    dogru += int(tahmin == gercek[i])

    print(f"Kayit {i+1}: {durum}")
    print(f"Gercek durum: {gercek_durum}")
    print(f"Islem suresi: {sure:.3f} ms\n")

print("Test tamamlandi.")
print(f"Dogru tahmin: {dogru}/{len(X)}")
print(f"Demo dogrulugu: %{dogru / len(X) * 100:.2f}")
print(f"Ortalama sure: {np.mean(sureler):.3f} ms")