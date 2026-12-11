
import json
from pathlib import Path

import onnx
import onnxmltools

from xgboost import XGBClassifier
from onnxmltools.convert.common.data_types import (
    FloatTensorType
)

print("XGBoost modeli yukleniyor...")

model = XGBClassifier()
model.load_model("models/xgboost_model.json")

with open("models/features.json", "r") as f:
    features = json.load(f)

print("Ozellik sayisi:", len(features))

# ONNX donusturucusu icin ozellik isimlerini duzenle
booster = model.get_booster()

booster.feature_names = [
    f"f{i}" for i in range(len(features))
]

initial_types = [
    (
        "input",
        FloatTensorType([None, len(features)])
    )
]

print("Model ONNX formatina donusturuluyor...")

onnx_model = onnxmltools.convert_xgboost(
    model,
    initial_types=initial_types,
    target_opset=15
)

dosya = "models/uav_saldiri_modeli.onnx"

onnxmltools.utils.save_model(
    onnx_model,
    dosya
)

# ONNX modelinin yapisini dogrula
onnx.checker.check_model(
    onnx.load(dosya)
)

boyut = Path(dosya).stat().st_size / 1024

print("\n--- ONNX DONUSUM SONUCLARI ---")
print("Model:", dosya)
print(f"Model boyutu: {boyut:.2f} KB")
print("ONNX model dogrulamasi: BASARILI")

print("\nONNX donusumu tamamlandi.")
