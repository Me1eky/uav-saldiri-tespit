# İHA/UAV için XGBoost + ONNX + SHAP Saldırı Tespit Sistemi

## Projenin Amacı

Bu proje, insansız hava araçlarının (İHA/UAV) ağ trafiğinde meydana gelen siber saldırıların yapay zekâ destekli yöntemlerle tespit edilmesini amaçlamaktadır.

XGBoost algoritması ile saldırı tespiti gerçekleştirilmiş, SHAP yöntemi ile model kararları açıklanmış ve ONNX formatı kullanılarak modeller Jetson gibi uç cihazlara aktarılmak üzere hazırlanmıştır.

## Kullanılan Teknolojiler

- Python
- XGBoost
- Scikit-learn
- Pandas ve NumPy
- SHAP
- ONNX ve ONNX Runtime
- Matplotlib
- Streamlit

## Veri Seti

Projede UAV Intrusion Detection Dataset kullanılmıştır.

Veri seti: [https://github.com/CyberSaR-KAUST/UAV-Intrusion-Detection-Dataset](https://github.com/CyberSaR-KAUST/UAV-Intrusion-Detection-Dataset)

| Senaryo | Açıklama                  | Ham kayıt sayısı |
| ------- | ------------------------- | ---------------: |
| Case 1  | UAV ağ trafiği            |          885.384 |
| Case 2  | Access Point ağ trafiği   |          631.356 |
| Case 3  | GCS yer kontrol istasyonu |          149.434 |

Ana saldırı tespit modeli UAV ağ verileri üzerinde geliştirilmiştir. GCS modeli ek çalışma olarak oluşturulmuş, Access Point verileri ise senaryolar arası değerlendirmede kullanılmıştır.

Modeller ikili sınıflandırma gerçekleştirmektedir:

- 0: Normal trafik
- 1: Saldırı trafiği

## Sistem Mimarisi

Ağ verisi → Veri ön işleme → XGBoost model eğitimi → SHAP analizi → ONNX dönüşümü → Uç cihaz tahmini

## Model Performansı

| Metrik                   |      UAV |      GCS |
| ------------------------ | -------: | -------: |
| Temizlenmiş kayıt sayısı |  847.967 |   35.019 |
| Model giriş özellikleri  |       30 |       41 |
| Test kayıt sayısı        |  169.555 |    7.004 |
| Accuracy                 | %99,9965 | %99,8572 |
| Macro F1-Score           |   %99,88 |   %93,87 |

Sonuçlar, her modelin kendi veri toplama senaryosundan ayrılan test verileri üzerinde elde edilmiştir.

### UAV Confusion Matrix



## ONNX Performans Karşılaştırması

| Metrik                       |       UAV |       GCS |
| ---------------------------- | --------: | --------: |
| XGBoost model boyutu         | 268,61 KB | 255,06 KB |
| ONNX model boyutu            | 116,97 KB | 108,39 KB |
| Boyut azalması               |    %56,45 |    %57,50 |
| XGBoost ve ONNX tahmin uyumu |      %100 |      %100 |

ONNX dönüşümü ile modellerin sınıflandırma sonuçları korunmuş ve dosya boyutları azaltılmıştır.

## SHAP Analizi

Model kararlarını açıklamak ve saldırı tespitinde etkili olan özellikleri belirlemek amacıyla SHAP analizi gerçekleştirilmiştir.

UAV modeli için 1.000, GCS modeli için 539 test kaydı kullanılmıştır.

### UAV SHAP Özellik Önem Grafiği



### UAV SHAP Dağılım Grafiği



### GCS SHAP Özellik Önem Grafiği



### GCS SHAP Dağılım Grafiği



## Senaryolar Arası Değerlendirme

Farklı ağ ortamlarındaki genelleme performansını incelemek amacıyla iki ortak özellik kullanan ayrı bir XGBoost modeli geliştirilmiştir. Model Case 1 üzerinde eğitilmiş ve Case 2 üzerinde test edilmiştir.

| Metrik            |   Sonuç |
| ----------------- | ------: |
| Test kayıt sayısı | 631.356 |
| Accuracy          |  %78,21 |
| Balanced Accuracy |  %52,19 |
| Macro F1          |  %50,36 |

Bu deney, farklı ağ ortamlarının sınıflandırma performansı üzerindeki etkisini değerlendirmektedir. Ana UAV modelinden ayrı bir doğrulama modelidir.

## Kullanıcı Arayüzü

Streamlit kullanılarak interaktif bir saldırı tespit arayüzü geliştirilmiştir.

- Genel bakış ve proje istatistikleri
- UAV ve GCS model seçimi
- Test verileri üzerinden saldırı tespiti
- CSV dosyası ile veri analizi
- Normal ve saldırı trafiğinin sınıflandırılması
- SHAP grafiklerinin görüntülenmesi
- Model performansının karşılaştırılması
- Tahmin sürelerinin ölçülmesi

## Kurulum

Gerekli Python kütüphanelerini yüklemek için:

```bash
pip install -r requirements.txt
```

Veri setleri dosya boyutları nedeniyle GitHub deposuna eklenmemiştir. Case 1, Case 2 ve Case 3 CSV dosyaları veri seti bağlantısından indirilerek `data` klasörüne yerleştirilmelidir.

## Model Eğitimi ve Çalıştırma

### UAV Modeli

```bash
python veri_inceleme.py
python veri_hazirlama.py
python model_egitimi.py
python shap_analizi.py
python onnx_donustur.py
python onnx_test.py
```

### GCS Modeli

```bash
python case3_kontrol.py
python case3_temizleme.py
python case3_model_egitimi.py
python case3_onnx.py
python case3_shap.py
```

### Senaryolar Arası Değerlendirme

```bash
python bagimsiz_test.py
```

### Kullanıcı Arayüzünü Başlatma

```bash
python -m streamlit run app.py
```

## Jetson Entegrasyonu

Eğitilen modeller, ONNX Runtime kullanılarak uç cihazlarda tahmin gerçekleştirmek üzere hazırlanmıştır.

Jetson üzerinde uyumlu Python ve ARM64 destekli ONNX Runtime ortamı gerekmektedir.

```bash
pip install -r requirements_jetson.txt
```

Model dosyaları, özellik listeleri ve oluşturulan test verileri cihaza aktarıldıktan sonra:

```bash
python jetson_tahmin.py
```

UAV veya GCS modeli seçilerek saldırı tespiti gerçekleştirilebilir.

### Tahmin Demosu Sonuçları

| Metrik                 |      UAV |      GCS |
| ---------------------- | -------: | -------: |
| Test kayıt sayısı      |       10 |       10 |
| Doğru tahmin           |       10 |       10 |
| Demo doğruluğu         |     %100 |     %100 |
| Ortalama tahmin süresi | 0,106 ms | 0,222 ms |

Performans ölçümleri Windows bilgisayarda CPU kullanılarak gerçekleştirilmiştir. Jetson fiziksel cihaz testi yapılmamıştır.

## Sonuç

XGBoost, ONNX ve SHAP teknolojileri bir araya getirilerek açıklanabilir yapay zekâ destekli bir İHA/UAV saldırı tespit sistemi geliştirilmiştir. Modellerin ONNX formatına dönüştürülmesiyle uç cihazlara aktarılabilirliği hedeflenmiş ve kullanıcı arayüzü üzerinden saldırı tespit sonuçlarının görüntülenmesi sağlanmıştır.

##
