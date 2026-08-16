# Makine Öğrenmesi Ara Ödevi — Müşteri Ayrılma (Churn) Tahmini

Bu proje, temel bir makine öğrenmesi akışını küçük ve anlaşılır bir sınıflandırma
problemi üzerinde uygular. Amaç, bir müşterinin hizmeti bırakıp bırakmayacağını
(churn) tahmin etmektir.

## Projenin Amacı

Veri oluşturma, veri inceleme, eksik değer işleme, öznitelik üretme, kategorik
değişken dönüştürme, ölçekleme, train/validation/test bölme, model eğitimi ve
sınıflandırma metrikleriyle değerlendirme adımlarını tek bir Python dosyasında
uçtan uca uygulamaktır.

## Veri Seti

Kod içinde otomatik olarak 300 satırlık sentetik bir müşteri veri seti üretilir
(harici dosya gerektirmez) ve `musteri_verisi.csv` olarak diske kaydedilir.

Sütunlar:

- `yas` — müşteri yaşı
- `gelir` — aylık gelir
- `abonelik_suresi` — kaç aydır müşteri
- `destek_talebi_sayisi` — açtığı destek talebi sayısı
- `sehir` — şehir (kategorik)
- `uyelik_tipi` — Basic / Standart / Premium (kategorik)
- `churn` — hedef değişken (0 = kalır, 1 = ayrılır)

Ayrıca kod içinde üç yeni öznitelik üretilir: `gelir_grubu`, `destek_talebi_var_mi`
ve `abonelik_yili`.

## Nasıl Çalıştırılır?

```bash
# 1) Gerekli kütüphaneleri kurun
pip install -r requirements.txt

# 2) Programı çalıştırın
python churn_ara_odev.py
```

Program tüm adımların çıktısını (veri inceleme, eksik değer kontrolü, model
karşılaştırması, test metrikleri ve yorum) terminale yazdırır.

## Kullanılan Yöntemler

- **Ön işleme:** eksik değer doldurma (medyan), One-Hot Encoding, StandardScaler
- **Öznitelik üretme:** gelir grubu, destek talebi var mı, abonelik yılı
- **Modeller:** Logistic Regression, KNN ve bonus olarak Decision Tree
- **Değerlendirme:** validation ile model seçimi; test setinde confusion matrix,
  accuracy, precision, recall ve F1-score

## Kısa Sonuç Yorumu

Üç model validation setinde karşılaştırıldı ve en yüksek F1 skorunu **Logistic
Regression** verdi. Bu model test setinde de değerlendirildiğinde yaklaşık %78
doğruluk elde edildi. Veri setindeki ilişkiler büyük ölçüde doğrusal olduğu için
basit ve kararlı bir model olan Logistic Regression, KNN ve Decision Tree'ye göre
daha iyi sonuç verdi. Sınıflar dengesiz olduğundan değerlendirmede yalnızca
accuracy'e değil, precision/recall/F1 metriklerine birlikte bakıldı.

> Not: Veri rastgele üretildiğinden, farklı çalıştırmalarda küçük sayısal
> farklar görülebilir (tekrarlanabilirlik için sabit `random_state` kullanıldı).
