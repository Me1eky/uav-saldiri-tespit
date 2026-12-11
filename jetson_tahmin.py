
import json
import time
import numpy as np
import pandas as pd
import onnxruntime as ort

with open("models/features.json", "r") as f:
    features = json.load(f)

session = ort.InferenceSession(
    "models/uav_saldiri_modeli.onnx",
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("UAV saldiri tespit sistemi baslatildi.")

df = pd.read_csv("data/X_test.csv")
y = pd.read_csv("data/y_test.csv")["Target"]

df = pd.concat([
    df.loc[y == 0].sample(5, random_state=42),
    df.loc[y == 1].sample(5, random_state=42)
])

X = df[features].to_numpy(dtype=np.float32)

for i, kayit in enumerate(X):

    baslangic = time.perf_counter()

    outputs = session.run(
        None,
        {input_name: kayit.reshape(1, -1)}
    )

    tahmin = int(outputs[0].reshape(-1)[0])

    sure = (time.perf_counter() - baslangic) * 1000

    durum = "SALDIRI TESPIT EDILDI" if tahmin == 1 else "NORMAL TRAFIK"

    print(f"Kayit {i+1}: {durum}")
    print(f"Islem suresi: {sure:.3f} ms")

print("\nTest tamamlandi.")
