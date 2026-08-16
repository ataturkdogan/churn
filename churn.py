"""
Makine Öğrenmesi Ara Ödevi - Müşteri Ayrılma (Churn) Tahmini

Amaç:
    Bir müşterinin hizmeti bırakıp bırakmayacağını (churn) tahmin etmek.
    Veri oluşturma, ön işleme, öznitelik üretme, train/validation/test
    bölme, model eğitimi ve sınıflandırma metrikleriyle değerlendirme
    adımlarını tek dosyada uygular.

Kullanılan kütüphaneler:
    pandas, numpy, scikit-learn

Çalıştırma:
    1) pip install -r requirements.txt
    2) python churn_ara_odev.py
    Veri seti kod içinde otomatik üretilir; ayrıca musteri_verisi.csv olarak kaydedilir.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

RASTGELE_TOHUM = 42
np.random.seed(RASTGELE_TOHUM)


def veri_seti_olustur(n=300):
    yas = np.random.randint(18, 70, n)
    gelir = np.random.randint(3000, 30000, n)
    abonelik_suresi = np.random.randint(1, 72, n)
    destek_talebi_sayisi = np.random.poisson(1.5, n)
    sehir = np.random.choice(["Istanbul", "Ankara", "Izmir", "Bursa"], n)
    uyelik_tipi = np.random.choice(["Basic", "Standart", "Premium"], n, p=[0.5, 0.3, 0.2])

    olasilik = (
        0.5
        - 0.010 * abonelik_suresi
        + 0.12 * destek_talebi_sayisi
        - 0.000015 * gelir
        + np.where(uyelik_tipi == "Basic", 0.15, 0.0)
    )
    olasilik = np.clip(olasilik, 0.05, 0.95)
    churn = np.random.binomial(1, olasilik)

    return pd.DataFrame({
        "yas": yas,
        "gelir": gelir,
        "abonelik_suresi": abonelik_suresi,
        "destek_talebi_sayisi": destek_talebi_sayisi,
        "sehir": sehir,
        "uyelik_tipi": uyelik_tipi,
        "churn": churn,
    })


df = veri_seti_olustur(300)

bos_index = np.random.choice(df.index, size=8, replace=False)
df.loc[bos_index, "gelir"] = np.nan
df.to_csv("musteri_verisi.csv", index=False)

print("=" * 60)
print("ADIM 3 - VERI INCELEME")
print("=" * 60)
print("\nIlk 5 satir:")
print(df.head())
print("\nSatir ve sutun sayisi:", df.shape)
print("\nHedef degisken (churn) dagilimi:")
print(df["churn"].value_counts())
print("Churn orani: {:.1%}".format(df["churn"].mean()))

print("\n" + "=" * 60)
print("ADIM 4 - EKSIK DEGER KONTROLU")
print("=" * 60)
print("\nSutun bazinda eksik deger sayisi:")
print(df.isna().sum())
df["gelir"] = df["gelir"].fillna(df["gelir"].median())
print("\nDoldurma sonrasi toplam eksik deger:", df.isna().sum().sum())

print("\n" + "=" * 60)
print("ADIM 7 - OZNITELIK URETME")
print("=" * 60)
df["gelir_grubu"] = pd.cut(df["gelir"], bins=[0, 8000, 16000, np.inf],
                           labels=["Dusuk", "Orta", "Yuksek"])
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(1)
print("Uretilen yeni oznitelikler: gelir_grubu, destek_talebi_var_mi, abonelik_yili")
print(df[["gelir", "gelir_grubu", "destek_talebi_sayisi",
          "destek_talebi_var_mi", "abonelik_suresi", "abonelik_yili"]].head())

print("\n" + "=" * 60)
print("ADIM 5 - ONE-HOT ENCODING")
print("=" * 60)
y = df["churn"]
X = df.drop(columns=["churn"])
kategorik_kolonlar = ["sehir", "uyelik_tipi", "gelir_grubu"]
X = pd.get_dummies(X, columns=kategorik_kolonlar, drop_first=True)
print("Encoding sonrasi oznitelik sayisi:", X.shape[1])
print("Sutunlar:", list(X.columns))

print("\n" + "=" * 60)
print("ADIM 8 - VERIYI BOLME (train / validation / test)")
print("=" * 60)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=RASTGELE_TOHUM, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RASTGELE_TOHUM, stratify=y_temp)
print("Train:", X_train.shape[0], "| Validation:", X_val.shape[0], "| Test:", X_test.shape[0])

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print("\n" + "=" * 60)
print("ADIM 9-10 - MODEL EGITIMI VE VALIDATION KARSILASTIRMASI")
print("=" * 60)
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RASTGELE_TOHUM),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Decision Tree (bonus)": DecisionTreeClassifier(max_depth=4, random_state=RASTGELE_TOHUM),
}
validation_skorlari = {}
for isim, model in modeller.items():
    model.fit(X_train_s, y_train)
    val_pred = model.predict(X_val_s)
    acc = accuracy_score(y_val, val_pred)
    f1 = f1_score(y_val, val_pred)
    validation_skorlari[isim] = f1
    print(f"{isim:25s} -> Validation Accuracy: {acc:.3f} | F1: {f1:.3f}")

en_iyi_isim = max(validation_skorlari, key=validation_skorlari.get)
en_iyi_model = modeller[en_iyi_isim]
print(f"\nSecilen model (en yuksek validation F1): {en_iyi_isim}")

print("\n" + "=" * 60)
print("ADIM 11 - TEST SONUCLARI")
print("=" * 60)
test_pred = en_iyi_model.predict(X_test_s)
print("\nConfusion Matrix (satir = gercek, sutun = tahmin):")
print(confusion_matrix(y_test, test_pred))
print("\nAccuracy :", round(accuracy_score(y_test, test_pred), 3))
print("Precision:", round(precision_score(y_test, test_pred), 3))
print("Recall   :", round(recall_score(y_test, test_pred), 3))
print("F1-score :", round(f1_score(y_test, test_pred), 3))

print("\n" + "=" * 60)
print("ADIM 12 - YORUM")
print("=" * 60)
print(f"""
Validation sonuclarina gore en iyi F1 skorunu '{en_iyi_isim}' modeli verdi
ve bu model test verisinde de degerlendirildi.

Neden bu model daha iyi olabilir?
- Logistic Regression, degiskenlerle churn arasinda buyuk olcude dogrusal bir
  iliski oldugunda guclu ve kararli sonuc verir.
- KNN komsuluga dayali calistigi icin olcekleme ve boyut sayisina duyarlidir;
  az veride performansi dusebilir.
- Decision Tree kurallari kolay yorumlanir ama az veride asiri ogrenmeye yatkindir.

Ozetle: temiz on isleme ve dogru metrik secimi, model karmasikligindan daha
belirleyici oldu. Siniflar dengesiz olabileceginden sadece accuracy'e degil,
precision/recall/F1'e birlikte bakildi.
""")