
import streamlit as st
import pandas as pd
import numpy as np
import onnxruntime as ort
import json
import time
from pathlib import Path

st.set_page_config(
    page_title="UAV Siber Güvenlik Sistemi",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def model_yukle(model_path):
    return ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

st.sidebar.title("🛡️ UAV Security")
st.sidebar.caption("Akıllı Saldırı Tespit Sistemi")
secim = st.sidebar.selectbox("Model seçimi", ["UAV – Case 1", "GCS – Case 3"])
gcs = secim.startswith("GCS")
prefix = "gcs_" if gcs else ""
model_path = "models/gcs_saldiri_modeli.onnx" if gcs else "models/uav_saldiri_modeli.onnx"
metrics_path = "results/gcs_onnx_metrics.json" if gcs else "results/onnx_performance.json"
try:
    session = model_yukle(model_path)
    with open(f"models/{prefix}features.json", encoding="utf-8") as f:
        features = json.load(f)
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)
except Exception as e:
    st.error(f"Model dosyaları yüklenemedi: {e}")
    st.stop()

sayfa = st.sidebar.radio(
    "Menü",
    [
        "Genel Bakış",
        "Saldırı Tespiti",
        "SHAP Analizi",
        "Model Performansı",
        "Proje Hakkında"
    ]
)

st.sidebar.divider()
st.sidebar.success("ONNX modeli hazır")
st.sidebar.caption("Geliştirici: Melek TERZİ")

if sayfa == "Genel Bakış":

    st.title("🛡️ UAV Siber Güvenlik Sistemi")

    st.write(
        "İnsansız hava araçlarının ağ trafiğinde "
        "saldırı tespiti ve açıklanabilir yapay zekâ."
    )

    a, b, c, d = st.columns(4)

    a.metric("Eğitim verisi", "28.015" if gcs else "678.412")
    b.metric("Test doğruluğu", f"%{metrics['onnx_accuracy'] * 100:.4f}")
    c.metric("Giriş özelliği", len(features))
    d.metric("ONNX boyutu", f"{metrics['onnx_boyut_kb']:.2f} KB")

    st.divider()

    st.subheader("Sistem nasıl çalışır?")

    a, b, c = st.columns(3)

    with a:
        st.info(
            "### XGBoost\n"
            "Ağ trafiğini normal veya saldırı "
            "olarak sınıflandırır."
        )

    with b:
        st.info(
            "### SHAP\n"
            "Modelin kararlarını etkileyen "
            "özellikleri açıklar."
        )

    with c:
        st.info(
            "### ONNX\n"
            "Eğitilen modelin farklı cihazlara "
            "taşınmasını sağlar."
        )

    st.subheader("Modelin sınıflandırma sonuçları")

    if gcs:
        st.dataframe(pd.DataFrame([[36, 3], [7, 6958]],
            index=["Gerçek normal", "Gerçek saldırı"],
            columns=["Normal tahmini", "Saldırı tahmini"]))
        st.warning("Case 3 testi 7.004 kayıt içerir; yalnızca 39 kayıt normaldir. Eğitim ve test aynı senaryodandır.")
    else:
        st.image("results/confusion_matrix.png", width=550)
        st.warning("Case 1 testi aynı senaryodandır. Farklı ağ ortamlarında aynı başarı garanti edilmez.")
    st.caption("UAV paket, GCS akış verisini analiz eder. İki modelin giriş özellikleri farklıdır.")


elif sayfa == "Saldırı Tespiti":

    st.title("🔍 Ağ Trafiği Analizi")

    kaynak = st.radio(
        "Veri kaynağı",
        ["Hazır test verisi", "CSV dosyası yükle"]
    )

    df = None
    gercek = None

    if kaynak == "Hazır test verisi":

        x_path = Path(f"data/{prefix}X_test.csv")
        y_path = Path(f"data/{prefix}y_test.csv")
        if x_path.exists() and y_path.exists():
            X = pd.read_csv(x_path)
            y = pd.read_csv(y_path)["Target"]
            limit = min(100, int((y == 0).sum()), int((y == 1).sum()))
            if len(X) != len(y) or limit < 1:
                st.error("Test verisi ve etiketler uyumlu değil.")
                st.stop()
            adet = st.slider("Her sınıftan alınacak kayıt sayısı", 1, limit, min(10, limit)) if limit > 1 else 1
            normal = X.loc[y == 0].sample(adet, random_state=42)
            saldiri = X.loc[y == 1].sample(adet, random_state=42)
            df = pd.concat([normal, saldiri]).sample(frac=1, random_state=42)
            gercek = y.loc[df.index].to_numpy()
        else:
            st.warning("Test verisi bulunamadı. " + ("case3_onnx.py" if gcs else "model_egitimi.py") + " çalıştırılmalıdır.")

    else:

        dosya = st.file_uploader(
            "Ağ verisi CSV dosyası",
            type=["csv"]
        )

        st.caption(
            "CSV dosyası modelin beklediği "
            f"{len(features)} giriş özelliğini içermelidir. Temizlenmiş, modele uygun CSV kullanın."
        )

        if dosya is not None:
            try:
                df = pd.read_csv(
                    dosya, encoding="latin1"
                )
            except Exception as e:
                st.error(str(e))

    if df is not None and df.empty:
        st.warning("CSV boş.")
        st.stop()

    if df is not None:

        eksik = [
            s for s in features
            if s not in df.columns
        ]

        if eksik:

            st.error("CSV sütunları modelle uyumlu değil.")
            st.write(eksik)

        else:

            st.write("Analiz edilecek kayıt:", len(df))
            st.dataframe(df.head(10))

            if st.button(
                "Trafiği Analiz Et",
                type="primary"
            ):

                X = df[features].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if gcs:
                    for col in X.columns:
                        if "iat" in col or col == "flow_duration":
                            X[col] = X[col].mask(X[col] < 0)

                X = X.replace(
                    [np.inf, -np.inf], np.nan
                ).to_numpy(dtype=np.float32)

                baslangic = time.perf_counter()

                outputs = session.run(
                    None,
                    {session.get_inputs()[0].name: X}
                )

                tahmin = np.asarray(
                    outputs[0]
                ).reshape(-1)

                sure = (
                    time.perf_counter() - baslangic
                ) * 1000

                normal_sayisi = int(
                    np.sum(tahmin == 0)
                )

                saldiri_sayisi = int(
                    np.sum(tahmin == 1)
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Normal trafik", normal_sayisi
                )

                b.metric(
                    "Saldırı", saldiri_sayisi
                )

                c.metric(
                    "İşlem süresi", f"{sure:.2f} ms"
                )

                if saldiri_sayisi > 0:
                    st.error(
                        f"{saldiri_sayisi} kayıtta "
                        "saldırı tahmin edildi!"
                    )
                else:
                    st.success(
                        "Saldırı tahmin edilmedi."
                    )

                sonuc = pd.DataFrame({
                    "Kayıt": range(1, len(tahmin) + 1),
                    "Tahmin": np.where(
                        tahmin == 1,
                        "SALDIRI",
                        "NORMAL"
                    )
                })

                if gercek is not None:

                    sonuc["Gerçek durum"] = np.where(
                        gercek == 1,
                        "SALDIRI",
                        "NORMAL"
                    )

                    sonuc["Sonuç"] = np.where(
                        gercek == tahmin,
                        "Doğru",
                        "Yanlış"
                    )

                    dogruluk = np.mean(
                        gercek == tahmin
                    ) * 100

                    st.metric(
                        "Demo doğruluğu",
                        f"%{dogruluk:.2f}"
                    )

                st.subheader("Analiz sonuçları")
                st.dataframe(sonuc, hide_index=True)

                grafik = pd.DataFrame({
                    "Kayıt sayısı": [
                        normal_sayisi,
                        saldiri_sayisi
                    ]
                }, index=["Normal", "Saldırı"])

                st.bar_chart(grafik)

                st.download_button(
                    "Sonuçları CSV olarak indir",
                    sonuc.to_csv(index=False).encode(
                        "utf-8-sig"
                    ),
                    file_name="analiz_sonuclari.csv",
                    mime="text/csv"
                )

elif sayfa == "SHAP Analizi":

    st.title("🧠 Genel SHAP Analizi")

    ornek = "39 normal ve 500 saldırı (539 kayıt)" if gcs else "500 normal ve 500 saldırı (1.000 kayıt)"
    st.info(f"Genel SHAP analizi {ornek} üzerinden hesaplanmıştır. Son gerçekleştirilen saldırı tespitine ait değildir.")

    a, b = st.columns(2)

    with a:
        st.subheader("Özellik önem sıralaması")
        st.image(f"results/{prefix}shap_importance.png")

    with b:
        st.subheader("SHAP dağılımı")
        st.image(f"results/{prefix}shap_summary.png")

    st.subheader("Özellik önem değerleri")

    st.dataframe(
        pd.read_csv(
            f"results/{prefix}shap_feature_importance.csv"
        ),
        hide_index=True
    )

    st.warning(
        "Veri setindeki sütun tutarsızlıkları "
        "nedeniyle özelliklerin fiziksel anlamları "
        "dikkatli yorumlanmalıdır."
    )

elif sayfa == "Model Performansı":

    st.title("📊 Model Performansı")
    st.info("Case 3: 7.004 test kaydı, Windows CPU, tek süre ölçümü." if gcs else "Case 1: 169.555 test kaydı, Windows CPU, beş ölçümün medyanı. Son demo analizi değildir.")
    if gcs:
        st.metric("Dengeli doğruluk", f"%{metrics['balanced_accuracy'] * 100:.2f}")
    st.subheader("Üç senaryonun sonuçları")
    st.dataframe(pd.DataFrame({
        "Senaryo": ["Case 1 – UAV", "Case 2 – ayrı iki özellikli model", "Case 3 – GCS"],
        "Doğruluk (%)": [99.9965, 78.21, 99.86],
        "Dengeli doğruluk (%)": [None, 52.19, 96.10],
        "Macro F1 (%)": [99.8814, 50.36, 93.87]
    }), hide_index=True)
    st.caption("Farklı modeller ve test koşullarıdır; doğrudan başarı sıralaması değildir.")
    st.subheader(f"{secim}: XGBoost ve ONNX")

    tablo = pd.DataFrame({
        "Ölçüt": [
            "Doğruluk (%)",
            "Macro F1 (%)",
            "Model boyutu (KB)",
            "Tahmin süresi (sn)"
        ],
        "XGBoost": [
            metrics["xgboost_accuracy"] * 100,
            metrics["macro_f1" if gcs else "xgboost_macro_f1"] * 100,
            metrics["xgboost_boyut_kb"],
            metrics["xgboost_sure_s" if gcs else "xgboost_sure_saniye"]
        ],
        "ONNX": [
            metrics["onnx_accuracy"] * 100,
            metrics["macro_f1" if gcs else "onnx_macro_f1"] * 100,
            metrics["onnx_boyut_kb"],
            metrics["onnx_sure_s" if gcs else "onnx_sure_saniye"]
        ]
    })

    st.dataframe(tablo, hide_index=True)

    st.success(
        "XGBoost ve ONNX tahminleri %100 uyumlu."
    )

    st.subheader("Model boyutu karşılaştırması")

    st.bar_chart(pd.DataFrame({
        "Boyut (KB)": [
            metrics["xgboost_boyut_kb"],
            metrics["onnx_boyut_kb"]
        ]
    }, index=["XGBoost", "ONNX"]))

    st.divider()

    st.subheader("Bağımsız senaryo deneyi")

    with open("results/bagimsiz_test.json") as f:
        test = json.load(f)

    a, b, c = st.columns(3)

    a.metric(
        "Doğruluk",
        f"%{test['accuracy'] * 100:.2f}"
    )

    b.metric(
        "Dengeli doğruluk",
        f"%{test['balanced_accuracy'] * 100:.2f}"
    )

    c.metric(
        "Macro F1",
        f"%{test['macro_f1'] * 100:.2f}"
    )

    st.info(
        "Bu deney iki özellikli ayrı bir modelle "
        "Case 2 üzerinde yapılmıştır. Ana modelin "
        "doğrudan bağımsız testi değildir."
    )

elif sayfa == "Proje Hakkında":

    st.title("📋 Proje Hakkında")

    st.markdown("""
    ### İHA/UAV Saldırı Tespit Sistemi

    **Geliştirici:** Melek TERZİ

    **Bölüm:** Bilgisayar Mühendisliği

    **Alan:** IoT ve uç cihaz güvenliği

    ### Kullanılan teknolojiler

    - Python
    - XGBoost
    - SHAP
    - ONNX Runtime
    - Streamlit
    - Pandas ve NumPy

    ### Veri seti

    [UAV Intrusion Detection Dataset](
    https://github.com/CyberSaR-KAUST/UAV-Intrusion-Detection-Dataset)

    ### Senaryolar

    - Case 1: UAV paket modeli (30 özellik).
    - Case 2: İki ortak özellik ile bağımsız deney; ana modelin testi değildir.
    - Case 3: GCS ağ akışı modeli (41 özellik). Tekrarlar ve çelişkili ikili etiketler çıkarılmıştır.

    ### Sınırlılıklar

    - Veri setinde sınıf dengesizliği vardır. Case 3 testinde yalnızca 39 normal kayıt vardır.
    - Case 1 ve Case 3 testleri kendi senaryoları içindedir.
    - Case 3 temizleme işlemi test edilen veri dağılımını değiştirmiştir.
    - Bazı sütunlarda veri tutarsızlıkları vardır.
    - Canlı ağ trafiği entegrasyonu yapılmamıştır.
    - Fiziksel Jetson testi yapılmamıştır.
    - Farklı ağ ortamlarında başarı değişebilir.
    """)
