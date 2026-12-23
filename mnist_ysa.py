import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense

# ==========================================
# AŞAMA 1: Veri Setinin Hazırlanması
# ==========================================
print("--- AŞAMA 1: Veri Seti Yükleniyor ---")
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print(f"Eğitim verisi boyutu (x_train): {x_train.shape}")
print(f"Eğitim etiketleri boyutu (y_train): {y_train.shape}")
print(f"Test verisi boyutu (x_test): {x_test.shape}")
print(f"Test etiketleri boyutu (y_test): {y_test.shape}")

# 5 örnek görüntüyü etiketleriyle birlikte kaydetme ve gösterme
plt.figure(figsize=(10, 2.5))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"Etiket: {y_train[i]}")
    plt.axis('off')
plt.tight_layout()
plt.savefig("1_ornek_goruntuler.png")
plt.close() # Sınavda ekranı kilitlememesi için kapatıp dosyaya kaydediyoruz

# Normalizasyon (0-255 aralığını 0-1 aralığına çekme)
x_train = x_train / 255.0
x_test = x_test / 255.0
print("Görüntüler 0-1 aralığına normalize edildi.\n")

# ==========================================
# AŞAMA 2: Yapay Sinir Ağı Modelinin Oluşturulması
# ==========================================
print("--- AŞAMA 2: Model Mimarisi ---")
model = Sequential([
    # Giriş katmanı (28x28 görüntüyü 784 nöronlu tek boyutlu vektöre düzleştirir)
    Flatten(input_shape=(28, 28)),
    # 1. Gizli katman (ReLU)
    Dense(128, activation='relu'),
    # 2. Gizli katman (ReLU)
    Dense(64, activation='relu'),
    # Çıkış katmanı (10 sınıf, Softmax)
    Dense(10, activation='softmax')
])

model.summary()
print("\n")

# ==========================================
# AŞAMA 3: Modelin Eğitilmesi
# ==========================================
print("--- AŞAMA 3: Model Eğitiliyor ---")
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy', # Etiketler tam sayı (0-9) olduğu için
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_data=(x_test, y_test)
)

# ==========================================
# AŞAMA 4: Test Edilmesi ve Görselleştirilmesi
# ==========================================
print("\n--- AŞAMA 4: Test Değerlendirmesi ---")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Kayıp Değeri (Loss): {test_loss:.4f}")
print(f"Test Doğruluk Oranı (Accuracy): %{test_acc * 100:.2f}")

# Doğruluk ve Kayıp Grafikleri
plt.figure(figsize=(12, 4))

# Doğruluk grafiği
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu', marker='o')
plt.plot(history.history['val_accuracy'], label='Doğrulama (Test) Doğruluğu', marker='o')
plt.title('Model Doğruluk Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk (Accuracy)')
plt.legend()
plt.grid(True)

# Kayıp grafiği
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim Kaybı', marker='o')
plt.plot(history.history['val_loss'], label='Doğrulama (Test) Kaybı', marker='o')
plt.title('Model Kayıp Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Kayıp (Loss)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("2_egitim_grafikleri.png")
plt.close()

# Test veri setinden 5 farklı görüntünün tahminleri
predictions = model.predict(x_test[:5])

plt.figure(figsize=(12, 3))
for i in range(5):
    pred_label = np.argmax(predictions[i])
    true_label = y_test[i]
    confidence = np.max(predictions[i]) * 100

    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[i], cmap='gray')
    color = 'green' if pred_label == true_label else 'red'
    plt.title(f"Tahmin: {pred_label} (%{confidence:.1f})\nGerçek: {true_label}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.savefig("3_tahmin_sonuclari.png")
plt.close()

print("\nTüm grafikler klasöre kaydedildi:")
print("1. 1_ornek_goruntuler.png")
print("2. 2_egitim_grafikleri.png")
print("3. 3_tahmin_sonuclari.png")
