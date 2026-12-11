# İHA/UAV için XGBoost + ONNX + SHAP Saldırı Tespit Sistemi

## Projenin Amacı

Bu proje, insansız hava araçlarının (İHA/UAV) ağ trafiğinde meydana gelen siber saldırıların makine öğrenmesi yöntemleriyle tespit edilmesini amaçlamaktadır.

XGBoost algoritması ile saldırı tespiti gerçekleştirilmiş, SHAP yöntemi ile model kararları açıklanmış ve ONNX formatı kullanılarak modelin Jetson gibi uç cihazlara taşınabilirliği hedeflenmiştir.

## Kullanılan Teknolojiler

- Python
- XGBoost
- Scikit-learn
- Pandas ve NumPy
- SHAP
- ONNX ve ONNX Runtime
- Matplotlib

## Veri Seti

Projede gerçek UAV ağ trafiği kayıtları içeren UAV Intrusion Detection Dataset kullanılmıştır.

Veri seti: https://github.com/CyberSaR-KAUST/UAV-Intrusion-Detection-Dataset

- Case 1 toplam kayıt sayısı: 885.384
- Temizleme sonrası kayıt sayısı: 847.967
- Model giriş özellikleri: 30
- Saldırı türü sayısı: 12
- Eğitim kayıt sayısı: 678.412
- Test kayıt sayısı: 169.555

Model ikili sınıflandırma yapmaktadır:

- 0: Normal trafik
- 1: Saldırı trafiği

## Sistem Mimarisi

UAV ağ verisi → Veri ön işleme → XGBoost eğitimi → SHAP analizi → ONNX dönüşümü → Uç cihaz tahmini

## Model Performansı

| Metrik | Sonuç |
|---|---:|
| Accuracy | %99,9965 |
| Macro F1-Score | %99,88 |
| Eğitim süresi | 4,79 saniye |
| Test kayıt sayısı | 169.555 |

## ONNX Performans Karşılaştırması

| Metrik | XGBoost | ONNX |
|---|---:|---:|
| Doğruluk | %99,9965 | %99,9965 |
| Model boyutu | 268,61 KB | 116,97 KB |
| Tahmin süresi | 0,415 sn | 2,790 sn |

ONNX dönüşümü sonrasında sınıflandırma tahminleri %100 uyumlu bulunmuştur. Model boyutu yaklaşık %56,45 küçülmüştür.

Performans ölçümleri Windows bilgisayarda CPU kullanılarak gerçekleştirilmiştir.

## SHAP Analizi

Model kararlarını açıklamak amacıyla 1.000 test kaydı üzerinde SHAP analizi gerçekleştirilmiştir.

En yüksek SHAP önemine sahip sütunlar:

1. udp.length
2. radiotap.channel.flags.cck
3. udp.srcport
4. frame.time_delta_displayed
5. frame.len

Veri setindeki sütun ve değer tutarsızlıkları nedeniyle özelliklerin fiziksel anlamları dikkatli yorumlanmalıdır.

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### SHAP Özellik Önem Grafiği

![SHAP Importance](results/shap_importance.png)

### SHAP Dağılım Grafiği

![SHAP Summary](results/shap_summary.png)

## Bağımsız Senaryo Deneyi

Modelin farklı ağ ortamlarına genelleme potansiyelini araştırmak amacıyla iki ortak özellik kullanan ayrı bir XGBoost modeli oluşturulmuştur.

Case 1 üzerinde eğitilen bu model, Case 2 üzerinde test edilmiştir.

| Metrik | Sonuç |
|---|---:|
| Test kayıt sayısı | 631.356 |
| Accuracy | %78,21 |
| Balanced Accuracy | %52,19 |
| Macro F1 | %50,36 |

Bu deney, farklı ağ ortamlarında normal trafik tespitinin geliştirilmesi gerektiğini göstermektedir. İki özellikli doğrulama modeli, ana modelin doğrudan bağımsız testi değildir.

## Kurulum

Python sanal ortamı oluşturulduktan sonra gerekli kütüphaneler yüklenmelidir.

`pip install -r requirements.txt`

Veri seti boyutları nedeniyle CSV dosyaları GitHub deposuna eklenmemiştir. Veri seti bağlantısından aşağıdaki dosyalar indirilip data klasörüne çıkartılmalıdır:

- UAV-Case1-Label.csv
- Access Point Case2 Label.csv

## Çalıştırma Sırası

1. `python veri_inceleme.py`
2. `python veri_hazirlama.py`
3. `python model_egitimi.py`
4. `python shap_analizi.py`
5. `python onnx_donustur.py`
6. `python onnx_test.py`
7. `python bagimsiz_test.py`
8. `python jetson_tahmin.py`

## Jetson Entegrasyonu

ONNX formatındaki model, uyumlu Python ve ONNX Runtime ortamı bulunan Jetson cihazlarında çalıştırılmak üzere hazırlanmıştır.

Model dosyası, özellik listesi ve oluşturulan test verileri ile jetson_tahmin.py çalıştırılarak tahmin işlemi gerçekleştirilebilir.

Hazırlanan tahmin demosu Windows üzerinde başarıyla test edilmiştir. Fiziksel Jetson cihazında test ve canlı ağ trafiği entegrasyonu henüz gerçekleştirilmemiştir.

## Projenin Sınırlılıkları

- Veri setinde sınıf dengesizliği bulunmaktadır.
- Bazı sütun isimleri ile içerdiği değerler arasında tutarsızlıklar gözlemlenmiştir.
- Ana modelin yüksek doğruluk oranı aynı veri toplama senaryosundaki test sonuçlarına dayanmaktadır.
- Farklı ağ ortamlarına genelleme başarısının geliştirilmesi gerekmektedir.

## Geliştirici

Melek TERZİ

Bilgisayar Mühendisliği