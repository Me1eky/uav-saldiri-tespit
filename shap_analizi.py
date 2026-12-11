
from pathlib import Path

import pandas as pd
import shap
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

Path("results").mkdir(exist_ok=True)

print("XGBoost modeli yukleniyor...")

model = XGBClassifier()
model.load_model("models/xgboost_model.json")

print("Test verileri okunuyor...")

X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv")["Target"]

# Her iki siniftan dengeli ornek al
normal = X_test.loc[y_test == 0]
saldiri = X_test.loc[y_test == 1]

ornek = pd.concat([
    normal.sample(
        n=min(500, len(normal)),
        random_state=42
    ),
    saldiri.sample(
        n=min(500, len(saldiri)),
        random_state=42
    )
])

print("SHAP analiz kayit sayisi:", len(ornek))

print("SHAP degerleri hesaplaniyor...")

explainer = shap.TreeExplainer(model)
shap_values = explainer(ornek)

# Ozellik onem grafigi
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("UAV - SHAP Feature Importance")
plt.tight_layout()
plt.savefig(
    "results/shap_importance.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# SHAP dagilim grafigi
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("UAV - SHAP Summary")
plt.tight_layout()
plt.savefig(
    "results/shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# Ozellik onemlerini tablo olarak kaydet
onem = pd.DataFrame({
    "Ozellik": ornek.columns,
    "SHAP_Onemi": abs(shap_values.values).mean(axis=0)
}).sort_values("SHAP_Onemi", ascending=False)

onem.to_csv(
    "results/shap_feature_importance.csv",
    index=False
)

print("\n--- EN ONEMLI 10 OZELLIK ---")
print(onem.head(10).to_string(index=False))

print("\nSHAP analizi tamamlandi.")
print("Grafikler results klasorune kaydedildi.")
