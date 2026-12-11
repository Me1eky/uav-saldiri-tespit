
import pandas as pd
import numpy as np
import json
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix
)

features = [
    "frame.len",
    "frame.time_delta_displayed"
]

def veri_oku(dosya_adi, etiket):
    dosya = next(Path("data").rglob(dosya_adi))

    df = pd.read_csv(
        dosya,
        encoding="latin1",
        low_memory=False
    )

    df = df.dropna(subset=[etiket]).copy()
    df[etiket] = df[etiket].str.strip()

    X = df[features].apply(
        pd.to_numeric, errors="coerce"
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    # Gecersiz negatif degerleri eksik kabul et
    X = X.mask(X < 0)

    y = (df[etiket] != "Normal").astype(int)

    return X, y


print("Case 1 egitim verisi okunuyor...")

X_train, y_train = veri_oku(
    "UAV-Case1-Label.csv",
    "Label"
)

print("Case 2 bagimsiz test verisi okunuyor...")

X_test, y_test = veri_oku(
    "Access Point Case2 Label.csv",
    "Normal"
)

agirliklar = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.1,
    tree_method="hist",
    random_state=42,
    n_jobs=4
)

print("Dogrulama modeli egitiliyor...")

model.fit(
    X_train,
    y_train,
    sample_weight=agirliklar
)

print("Case 2 uzerinde test yapiliyor...")

y_pred = model.predict(X_test)

sonuclar = {
    "accuracy": float(
        accuracy_score(y_test, y_pred)
    ),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_test, y_pred)
    ),
    "macro_f1": float(
        f1_score(y_test, y_pred, average="macro")
    ),
    "test_kayit_sayisi": len(X_test),
    "ozellikler": features
}

print("\n--- BAGIMSIZ TEST SONUCLARI ---")

for key, value in sonuclar.items():
    print(key, ":", value)

print("\n--- SINIFLANDIRMA RAPORU ---")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Saldiri"],
    zero_division=0
))

print("\n--- CONFUSION MATRIX ---")
print(confusion_matrix(y_test, y_pred))

model.save_model("models/dogrulama_modeli.json")

with open("results/bagimsiz_test.json", "w") as f:
    json.dump(sonuclar, f, indent=4)

print("\nBagimsiz test tamamlandi.")
