# MNIST El Yazısı Rakam Tanıma (Yapay Sinir Ağı)

**Ad Soyad:** Semina Kılınç  
**Öğrenci No:** 25019921051  

## Proje Amacı
Bu projede, TensorFlow ve Keras kütüphaneleri kullanılarak klasik **MNIST** el yazısı rakam veri seti üzerinde çok katmanlı bir Yapay Sinir Ağı (YSA) modeli oluşturulmuş, eğitilmiş ve test edilmiştir.

---

## Kullanılan Teknolojiler ve Kütüphaneler
- **Python 3**
- **TensorFlow / Keras** (Model oluşturma, eğitim ve değerlendirme)
- **NumPy** (Sayısal işlemler)
- **Matplotlib** (Veri seti örnekleri, eğitim grafikleri ve tahmin görselleştirmeleri)

---

## Aşamalar ve Model Mimarisi

### 1. Veri Setinin Hazırlanması
- `tensorflow.keras.datasets.mnist` üzerinden veri seti yüklenmiştir:
  - **Eğitim verisi (`x_train`, `y_train`):** 60.000 adet `28x28` piksel gri tonlamalı görüntü ve etiket (0–9)
  - **Test verisi (`x_test`, `y_test`):** 10.000 adet `28x28` piksel gri tonlamalı görüntü ve etiket (0–9)
- Piksel değerleri `0–255` aralığından `0–1` aralığına normalize edilmiştir.

### 2. Yapay Sinir Ağı (YSA) Mimarisi
`Sequential` model yapısı kullanılmıştır:
1. **Giriş Katmanı (`Flatten`):** `28x28` boyutundaki görüntüyü `784` elemanlı tek boyutlu vektöre düzleştirir. (Parametre: `0`)
2. **1. Gizli Katman (`Dense`):** `128` nöron, aktivasyon fonksiyonu `ReLU`. (Parametre: `100.480`)
3. **2. Gizli Katman (`Dense`):** `64` nöron, aktivasyon fonksiyonu `ReLU`. (Parametre: `8.256`)
4. **Çıkış Katmanı (`Dense`):** `10` nöron (0–9 sınıfları), aktivasyon fonksiyonu `Softmax`. (Parametre: `650`)

- **Toplam Parametre Sayısı:** `109.386`

### 3. Modelin Eğitilmesi
- **Optimizasyon Algoritması (Optimizer):** `adam`
- **Kayıp Fonksiyonu (Loss):** `sparse_categorical_crossentropy`
- **Değerlendirme Metriği:** `accuracy`
- **Epoch Sayısı:** `5`
- **Batch Boyutu (`batch_size`):** `64`

---

## Test Sonuçları

`mnist_ysa.py` çalıştırıldığında elde edilen test performansı:

| Metrik | Değer |
| :--- | :--- |
| **Test Doğruluk Oranı (Accuracy)** | **%97.60** |
| **Test Kayıp Değeri (Loss)** | **0.0834** |

---

## Oluşturulan Görseller ve Çıktılar

Kod çalıştırıldığında aşağıdaki 3 görsel dosya proje klasörüne kaydedilir:

1. **`1_ornek_goruntuler.png`** — Eğitim veri setinden ilk 5 örnek görüntü ve gerçek etiketleri.  
   ![Örnek Görüntüler](1_ornek_goruntuler.png)

2. **`2_egitim_grafikleri.png`** — Eğitim ve doğrulama (test) doğruluk ve kayıp grafikleri.  
   ![Eğitim Grafikleri](2_egitim_grafikleri.png)

3. **`3_tahmin_sonuclari.png`** — Test veri setinden 5 örnek görüntü üzerinde modelin tahminleri, güven oranları ve gerçek etiketler.  
   ![Tahmin Sonuçları](3_tahmin_sonuclari.png)

---

## Çalıştırma

Proje klasöründe aşağıdaki komutu çalıştırarak modeli eğitebilir, test sonuçlarını görebilir ve grafikleri yeniden üretebilirsiniz:

```bash
python mnist_ysa.py
```

---

## Aşama 5: Sonuçların Yorumlanması

1. **Görüntüleri neden normalize ettiniz?**  
   Piksel değerlerini `0–255` aralığından `0–1` aralığına ölçeklemek (`x / 255.0`), optimizasyon algoritmasının (`adam`) daha hızlı ve kararlı bir şekilde yakınsamasını sağlar. Büyük giriş değerlerinin ağırlık güncellemelerinde dengesizliğe yol açmasını önler ve gizli/çıkış katmanlarındaki aktivasyon fonksiyonlarının verimli çalışmasına yardımcı olur.

2. **Çıkış katmanında neden 10 nöron kullandınız?**  
   MNIST veri setinde `0`'dan `9`'a kadar toplam **10 farklı rakam sınıfı** bulunmaktadır. Çok sınıflı sınıflandırma probleminde her bir rakam sınıfı için ayrı bir olasılık değeri üretebilmek amacıyla çıkış katmanında sınıf sayısı kadar, yani `10` nöron kullanılmıştır.

3. **Softmax aktivasyon fonksiyonunun görevi nedir?**  
   Çıkış katmanındaki 10 nörondan elde edilen ham çıktıları (logits) `0` ile `1` arasında değerlere ve toplamı `1`'e (`%100`) eşit olan bir **olasılık dağılımına** dönüştürür. Bu sayede her sınıfın tahmin edilme olasılığı doğrudan yorumlanabilir ve en yüksek olasılığa sahip sınıf (`argmax`) nihai tahmin olarak seçilir.

4. **60.000 eğitim örneği, 64 batch size ve 5 epoch için bir epoch içerisindeki ve toplam iterasyon sayısını hesaplayınız.**  
   Son eksik batch'in de işlendiği kabul edildiğinde:
   - **Bir epoch içerisindeki iterasyon sayısı:** `60.000 / 64 = 937.5` $\rightarrow$ **938 iterasyon/epoch**
   - **Toplam iterasyon sayısı (5 epoch):** `938 × 5 =` **4.690 toplam iterasyon**

5. **Modelinizin başarı oranı nedir? Performansı artırmak için neler yapılabilir?**  
   Modelin test veri seti üzerindeki doğruluk oranı **%97.60** (test kayıp değeri: **0.0834**) olarak ölçülmüştür. Performansı daha da artırmak için şunlar yapılabilir:
   - **Evrişimli Sinir Ağı (CNN) kullanımı:** Tam bağlantılı (`Dense`) katmanlar yerine `Conv2D` ve `MaxPooling2D` katmanları kullanarak görüntüdeki uzamsal (mekânsal) özellikleri doğrudan öğrenmek.
   - **Düzenlileştirme (Regularization):** Aşırı öğrenmeyi (overfitting) önlemek için `Dropout` veya `BatchNormalization` katmanları eklemek.
   - **Veri artırma (Data Augmentation):** Eğitim görüntülerine küçük açılı döndürme veya kaydırma uygulayarak modelin genelleme yeteneğini güçlendirmek.
   - **Hiperparametre ayarı:** `EarlyStopping` kullanarak epoch sayısını artırmak, öğrenme oranını (learning rate) veya katman/nöron sayılarını optimize etmek.
