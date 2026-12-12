import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

df = pd.read_csv("data/temiz_gcs_verisi.csv")

X = df.drop(columns=["Target"])
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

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
    tree_method="hist",
    random_state=42,
    n_jobs=4
)

model.fit(
    X_train,
    y_train,
    sample_weight=agirliklar
)

tahmin = model.predict(X_test)

print("Egitim sinif dagilimi:")
print(y_train.value_counts())

print("\nTest sinif dagilimi:")
print(y_test.value_counts())

print("\nDogruluk:", accuracy_score(y_test, tahmin))
print("Dengeli dogruluk:",
      balanced_accuracy_score(y_test, tahmin))
print("Macro F1:",
      f1_score(y_test, tahmin, average="macro"))

print("\nSiniflandirma raporu:")
print(classification_report(
    y_test, tahmin,
    labels=[0, 1],
    target_names=["Normal", "Saldiri"],
    zero_division=0
))

print("\nKarisiklik matrisi:")
print(confusion_matrix(y_test, tahmin, labels=[0, 1]))

model.save_model("models/gcs_xgboost_model.json")

print("\nGCS modeli kaydedildi.")