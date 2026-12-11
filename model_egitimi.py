
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("Temiz veri seti okunuyor...")

df = pd.read_csv("data/temiz_uav_verisi.csv")

X = df.drop(columns=["Label", "Target"]).astype("float32")
y = df["Target"].astype(int)

print("Toplam ozellik:", X.shape[1])

# Ayni ozelliklere sahip kayitlari ayni grupta tut
gruplar = pd.util.hash_pandas_object(X, index=False)

grup_tablosu = pd.DataFrame({
    "grup": gruplar,
    "target": y
})

grup_etiketleri = grup_tablosu.groupby("grup")["target"].max()

egitim_gruplari, test_gruplari = train_test_split(
    grup_etiketleri.index.to_numpy(),
    test_size=0.20,
    random_state=42,
    stratify=grup_etiketleri.to_numpy()
)

egitim_maskesi = gruplar.isin(egitim_gruplari)
test_maskesi = gruplar.isin(test_gruplari)

X_train = X.loc[egitim_maskesi]
X_test = X.loc[test_maskesi]

y_train = y.loc[egitim_maskesi]
y_test = y.loc[test_maskesi]

print("Egitim kayit sayisi:", len(X_train))
print("Test kayit sayisi:", len(X_test))

print("\nEgitim sinif dagilimi:")
print(y_train.value_counts())

print("\nTest sinif dagilimi:")
print(y_test.value_counts())

# Sinif dengesizligini azalt
agirliklar = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=4
)

print("\nXGBoost modeli egitiliyor...")

baslangic = time.perf_counter()

model.fit(
    X_train,
    y_train,
    sample_weight=agirliklar
)

egitim_suresi = time.perf_counter() - baslangic

print("Egitim tamamlandi.")

# Test tahminleri
baslangic = time.perf_counter()

y_pred = model.predict(X_test)

tahmin_suresi = time.perf_counter() - baslangic

sonuclar = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(
        y_test, y_pred, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, y_pred, zero_division=0
    )),
    "f1_score": float(f1_score(
        y_test, y_pred, zero_division=0
    )),
    "macro_f1": float(f1_score(
        y_test, y_pred, average="macro",
        zero_division=0
    )),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_test, y_pred)
    ),
    "egitim_suresi_saniye": egitim_suresi,
    "tahmin_suresi_saniye": tahmin_suresi,
    "egitim_kayit_sayisi": len(X_train),
    "test_kayit_sayisi": len(X_test)
}

print("\n--- MODEL SONUCLARI ---")

for anahtar, deger in sonuclar.items():
    print(f"{anahtar}: {deger:.4f}")

rapor = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Saldiri"],
    zero_division=0
)

print("\n--- SINIFLANDIRMA RAPORU ---")
print(rapor)

# Confusion Matrix
cm = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Saldiri"]
).plot(ax=ax, cmap="Blues", values_format="d")

plt.title("XGBoost - UAV Saldiri Tespiti")
plt.tight_layout()
plt.savefig(
    "results/confusion_matrix.png",
    dpi=200
)
plt.close()

# Modeli kaydet
model.save_model("models/xgboost_model.json")

# Ozellik isimlerini kaydet
with open("models/features.json", "w") as f:
    json.dump(X.columns.tolist(), f, indent=4)

# Performans sonuclarini kaydet
with open("results/metrics.json", "w") as f:
    json.dump(sonuclar, f, indent=4)

with open("results/classification_report.txt", "w") as f:
    f.write(rapor)

# ONNX ve SHAP testleri icin verileri sakla
X_test.to_csv("data/X_test.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("\nModel kaydedildi.")
print("Grafikler ve sonuclar results klasorunde.")
print("Tum islemler tamamlandi.")
