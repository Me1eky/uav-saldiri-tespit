import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

Path("results").mkdir(exist_ok=True)

# Modeli yukle
model = xgb.XGBClassifier()
model.load_model("models/gcs_xgboost_model.json")

# Test verilerini yukle
X_test = pd.read_csv("data/gcs_X_test.csv")
y_test = pd.read_csv("data/gcs_y_test.csv").iloc[:, 0]

# Normal ve saldiri kayitlarini sec
normal = X_test[y_test == 0]
saldiri = X_test[y_test == 1]

normal = normal.sample(
    n=min(500, len(normal)),
    random_state=42
)

saldiri = saldiri.sample(
    n=min(500, len(saldiri)),
    random_state=42
)

X_shap = pd.concat([normal, saldiri])

print("Normal kayit:", len(normal))
print("Saldiri kaydi:", len(saldiri))
print("Toplam SHAP kaydi:", len(X_shap))

# SHAP degerlerini hesapla
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap)

# Ozellik onem grafigi
shap.summary_plot(
    shap_values,
    X_shap,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.title("GCS - SHAP Ozellik Onemi")
plt.tight_layout()
plt.savefig(
    "results/gcs_shap_importance.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# Detayli SHAP grafigi
shap.summary_plot(
    shap_values,
    X_shap,
    max_display=15,
    show=False
)

plt.title("GCS - SHAP Analizi")
plt.tight_layout()
plt.savefig(
    "results/gcs_shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# Ozellik onem tablosu
importance = pd.DataFrame({
    "Feature": X_shap.columns,
    "Importance": np.abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    "results/gcs_shap_feature_importance.csv",
    index=False
)

print("\nEn etkili 10 ozellik:")
print(importance.head(10).to_string(index=False))

print("\nGCS SHAP analizi tamamlandi.")