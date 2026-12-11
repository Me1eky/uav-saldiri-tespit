
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

print("Test verileri yukleniyor...")

X_test = pd.read_csv("data/X_test.csv").astype("float32")
y_test = pd.read_csv("data/y_test.csv")["Target"]

model = XGBClassifier()
model.load_model("models/xgboost_model.json")

session = ort.InferenceSession(
    "models/uav_saldiri_modeli.onnx",
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
X_numpy = X_test.to_numpy()

# Ilk calistirma (isinma)
model.predict(X_test.iloc[:100])

session.run(
    None,
    {input_name: X_numpy[:100]}
)

# XGBoost performans testi
sureler = []

for _ in range(5):
    baslangic = time.perf_counter()
    xgb_pred = model.predict(X_test)
    sureler.append(time.perf_counter() - baslangic)

xgb_sure = float(np.median(sureler))

# ONNX performans testi
sureler = []

for _ in range(5):
    baslangic = time.perf_counter()

    outputs = session.run(
        None,
        {input_name: X_numpy}
    )

    sureler.append(time.perf_counter() - baslangic)

onnx_sure = float(np.median(sureler))

onnx_pred = np.asarray(outputs[0]).reshape(-1)

# Tahmin uyumu
uyum = float(np.mean(xgb_pred == onnx_pred))

sonuclar = {
    "test_kayit_sayisi": len(X_test),
    "xgboost_accuracy": float(
        accuracy_score(y_test, xgb_pred)
    ),
    "onnx_accuracy": float(
        accuracy_score(y_test, onnx_pred)
    ),
    "xgboost_macro_f1": float(
        f1_score(y_test, xgb_pred, average="macro")
    ),
    "onnx_macro_f1": float(
        f1_score(y_test, onnx_pred, average="macro")
    ),
    "tahmin_uyumu_yuzde": uyum * 100,
    "farkli_tahmin_sayisi": int(
        np.sum(xgb_pred != onnx_pred)
    ),
    "xgboost_sure_saniye": xgb_sure,
    "onnx_sure_saniye": onnx_sure,
    "xgboost_kayit_saniye": len(X_test) / xgb_sure,
    "onnx_kayit_saniye": len(X_test) / onnx_sure,
    "xgboost_boyut_kb": Path(
        "models/xgboost_model.json"
    ).stat().st_size / 1024,
    "onnx_boyut_kb": Path(
        "models/uav_saldiri_modeli.onnx"
    ).stat().st_size / 1024
}

print("\n--- PERFORMANS KARSILASTIRMASI ---")

for anahtar, deger in sonuclar.items():
    print(f"{anahtar}: {deger:.6f}")

with open("results/onnx_performance.json", "w") as f:
    json.dump(sonuclar, f, indent=4)

print("\nONNX performans testi tamamlandi.")
