# BMM4111 Makine Öğrenmesi — Dönem Ödevi

**Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme**
Balıkesir Üniversitesi · Bilgisayar Mühendisliği Bölümü

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0Alduin0/bmm4111-ml-odev/blob/main/BMM4111_ML_Donem_Odevi.ipynb)

## Veri kümesi
**Diamonds**: 53.940 pırlanta, 10 sütun (carat, cut, color, clarity, depth, table, price, x, y, z).

- Kaynak: Kaggle, https://www.kaggle.com/datasets/shivam2503/diamonds (ggplot2 R paketiyle yayımlanan açık veri)
- Depodaki kopya: `data/diamonds.csv` (seaborn-data, https://github.com/mwaskom/seaborn-data)

| Görev | Hedef | Özellikler | Modeller |
|---|---|---|---|
| Sınıflandırma | `cut` (5 sınıf) | carat, color, clarity, depth, table, x, y, z | Baseline, Lojistik Regresyon, Random Forest (RandomizedSearchCV), ANN/MLP (GridSearchCV) |
| Regresyon | `price` | carat, color, clarity, depth, table, x, y, z | Baseline, Doğrusal Regresyon, Random Forest, Gradient Boosting (RandomizedSearchCV) |
| Kümeleme | yok | carat, depth, table, x, y, z | K-Means (dirsek + silhouette ile k seçimi) |

Bir görevin hedefi diğer görevlerde özellik olarak kullanılmaz.

## Sonuçların özeti (test kümesi)

| Görev | Baseline | En iyi model | Sonuç |
|---|---|---|---|
| Sınıflandırma | macro F1 0,114 | Random Forest | macro F1 0,784 (ANN 0,764) |
| Regresyon | RMSE 3940 $ | Gradient Boosting | RMSE 543 $, R² 0,981, MAPE %7,9 |
| Kümeleme | — | K-Means, k = 4 | büyüklük ve kesim şekline göre 4 grup |

Ayrıntılı tablolar, karmaşıklık matrisleri, ANN denemeleri ve veri sızıntısı deneyi notebook'un içinde. Grafikler `figures/` klasörüne de kaydediliyor.

## Depo yapısı
```
BMM4111_ML_Donem_Odevi.ipynb   # tüm çalışma (çıktılarıyla birlikte)
data/diamonds.csv              # veri kümesinin sabit kopyası
figures/                       # notebook'un ürettiği grafikler
requirements.txt
```

## Çalıştırma

**Google Colab:** Yukarıdaki "Open in Colab" rozetine tıkla → *Çalışma zamanı → Tümünü çalıştır*. Colab'da `data/` klasörü yoksa veri bu deponun GitHub kopyasından, o da olmazsa seaborn üzerinden otomatik indirilir (aynı veri).

**Yerel:**
```bash
git clone https://github.com/0Alduin0/bmm4111-ml-odev.git
cd bmm4111-ml-odev
pip install -r requirements.txt
jupyter notebook BMM4111_ML_Donem_Odevi.ipynb      # Kernel → Restart & Run All
```
Komut satırından baştan sona çalıştırmak için:
```bash
jupyter nbconvert --to notebook --execute --inplace BMM4111_ML_Donem_Odevi.ipynb
```
Tam çalıştırma, 16 çekirdekli bir makinede ~10 dakika sürüyor (en uzun kısım ANN ve Random Forest hiperparametre aramaları).

## Deney tasarımı ve yeniden üretilebilirlik
- Önce %80/%20 **stratified** eğitim/test bölmesi yapılır; regresyon aynı bölmeyi kullanır.
- Ölçekleme (`StandardScaler`) ve kodlama (`OneHotEncoder`) bir `Pipeline` içindedir; yalnız eğitim verisinden (CV'de her katın eğitim kısmından) öğrenilir.
- Model ve hiperparametre seçimi yalnız eğitim kümesinde 5 katlı CV ile yapılır; test kümesi en sonda bir kez kullanılır.
- Tüm rastgelelik `RANDOM_STATE = 42` ile sabitlenmiştir.

Geliştirme ortamı: Python 3.12, scikit-learn 1.6.1, pandas 2.3.3, numpy 2.2.6, matplotlib 3.9.2, seaborn 0.13.2.
