import pandas as pd
import numpy as np
import xgboost as xgb
import onnx
import onnxmltools
import onnxruntime as ort
import json
import time
from pathlib import Path
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

Path("results").mkdir(exist_ok=True)

# Veri setini yukle
df = pd.read_csv("data/temiz_gcs_verisi.csv")

X = df.drop(columns=["Target"])
y = df["Target"]

features = X.columns.tolist()

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# XGBoost modelini yukle
model = xgb.XGBClassifier()
model.load_model("models/gcs_xgboost_model.json")

X_array = X_test.to_numpy(dtype=np.float32)

# XGBoost tahmini
baslangic = time.perf_counter()
xgb_tahmin = model.predict(X_test)
xgb_sure = time.perf_counter() - baslangic

# ONNX donusumu
model.get_booster().feature_names = [
    f"f{i}" for i in range(len(features))
]

onnx_model = onnxmltools.convert_xgboost(
    model,
    initial_types=[
        ("input", FloatTensorType([None, len(features)]))
    ],
    target_opset=15
)

onnx.checker.check_model(onnx_model)

onnx_path = "models/gcs_saldiri_modeli.onnx"

onnxmltools.utils.save_model(
    onnx_model,
    onnx_path
)

# ONNX Runtime testi
session = ort.InferenceSession(
    onnx_path,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

baslangic = time.perf_counter()

onnx_tahmin = session.run(
    None,
    {input_name: X_array}
)[0]

onnx_sure = time.perf_counter() - baslangic

onnx_tahmin = np.asarray(onnx_tahmin).reshape(-1)

# Sonuclari hesapla
sonuclar = {
    "test_kayit_sayisi": len(y_test),
    "xgboost_accuracy": float(
        accuracy_score(y_test, xgb_tahmin)
    ),
    "onnx_accuracy": float(
        accuracy_score(y_test, onnx_tahmin)
    ),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_test, onnx_tahmin)
    ),
    "macro_f1": float(
        f1_score(y_test, onnx_tahmin, average="macro")
    ),
    "tahmin_uyumu": float(
        np.mean(xgb_tahmin == onnx_tahmin)
    ),
    "xgboost_sure_s": xgb_sure,
    "onnx_sure_s": onnx_sure,
    "xgboost_boyut_kb": (
        Path("models/gcs_xgboost_model.json").stat().st_size
        / 1024
    ),
    "onnx_boyut_kb": (
        Path(onnx_path).stat().st_size / 1024
    )
}

# Sonuclari kaydet
with open("results/gcs_onnx_metrics.json", "w") as f:
    json.dump(sonuclar, f, indent=4)

with open("models/gcs_features.json", "w") as f:
    json.dump(features, f, indent=4)

# Arayuz ve SHAP icin test verilerini kaydet
X_test.to_csv("data/gcs_X_test.csv", index=False)
y_test.to_csv("data/gcs_y_test.csv", index=False)

print("\nGCS ONNX TEST SONUCLARI")
print("=" * 45)

for anahtar, deger in sonuclar.items():
    print(f"{anahtar}: {deger}")

print("\nONNX modeli basariyla kaydedildi.")