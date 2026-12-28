# 📄 Resume Screening (Özgeçmiş Tarama ve Pozisyon Eşleştirme)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-resume-screening.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Repo-yellow)](https://huggingface.co/Anl08By/Resume_Screening_Project)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Resume_Screening_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)

İnsan kaynakları ve işe alım süreçlerini otomatize etmek amacıyla aday özgeçmişlerini (CV) yetkinlik, deneyim ve teknik anahtar kelimelerine göre **25 farklı uzmanlık kategorisine** (**Data Science**, **Testing**, **Automation Testing**, **Java Developer**, **Python Developer**, **DevOps Engineer** vb.) ayıran ve iş ilanı (Job Description) ile özgeçmiş arasındaki uyum skorunu hesaplayan uçtan uca NLP projesidir.

---

## 🔗 Proje Bağlantıları

* 🚀 **Canlı Streamlit Uygulaması:** [https://anil-resume-screening.streamlit.app/](https://anil-resume-screening.streamlit.app/)
* 🤗 **Hugging Face Model Deposu:** [https://huggingface.co/Anl08By/Resume_Screening_Project](https://huggingface.co/Anl08By/Resume_Screening_Project)
* 💻 **GitHub Kaynak Kodları:** [https://github.com/ANIL08BY/Resume_Screening_Project](https://github.com/ANIL08BY/Resume_Screening_Project)
* 📊 **Veri Seti (Kaggle):** [Updated Resume Dataset](https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset)

---

## 📌 Proje İş Akışı ve Metodoloji

1. **Veri Çekme ve Keşifsel Veri Analizi (EDA):**
   * 25 farklı iş kategorisine ait özgeçmiş veri seti `kagglehub` ile otomatik çekilmiş, sınıf dağılımları ve metin yapıları incelenmiştir.
2. **Özellik Mühendisliği (Feature Engineering):**
   * Her özgeçmiş için karakter uzunluğu (`char_count`), kelime sayısı (`word_count`), ortalama kelime uzunluğu (`avg_word_len`) ve büyük harfli teknik kısaltma yoğunluğu (`uppercase_terms` - örn. `SQL`, `AWS`, `API`, `QA`) türetilmiştir.
3. **Aykırı Değer (Outlier) Yönetimi:**
   * 25 meslek kategorisindeki azınlık sınıflardan veri kaybı yaşatmamak adına satır silme yerine sayısal özelliklerde **IQR Baskılama (Clipping)** tekniği uygulanmıştır.
4. **Metin Ön İşleme ve Görselleştirme:**
   * URL bağlantıları, özel semboller ve noktalama işaretleri temizlenmiş; `TextBlob` tabanlı lemmatization (`ekkok`) uygulanmış, WordCloud ve en sık geçen Bigram (`machine learning`, `software testing` vb.) analizleri görselleştirilmiştir.
5. **Klasik ML, Deep Learning ve İlan Eşleştirme:**
   * **Klasik ML (`algo_test`):** `CountVectorizer` ve `TfidfVectorizer` (`sublinear_tf=True`, `ngram_range=(1, 2)`) üzerinde 7 sınıflandırma algoritması (`LinearSVC`, `LogisticRegression`, `SGDClassifier`, `RandomForestClassifier`, `DecisionTreeClassifier`, `MultinomialNB`, `KNeighborsClassifier`) karşılaştırılmıştır.
   * **Deep Learning (ANN):** Keras `Sequential` modeli (`128 -> 64 -> 30 -> 8` ReLU + 25 sınıflı `softmax`) ile derin öğrenme tabanlı pozisyon tahmini yapılmıştır.
   * **İlan Eşleştirme:** `cosine_similarity` kullanılarak iş ilanı metni ile aday özgeçmişleri arasındaki anlamsal/terimsel uyum yüzdesi hesaplanmıştır.

---

## 🏆 Model Performans Özeti

| Yaklaşım | En Başarılı Algoritma / Mimari | Yaklaşık Accuracy | Ağırlıklı (Weighted) F1-Score |
| :--- | :--- | :---: | :---: |
| **Klasik Makine Öğrenmesi** | `TfidfVectorizer` + `LinearSVC` / `LogisticRegression` | ~%98 - %99+ | ~%98 - %99+ |
| **Derin Öğrenme (ANN)** | Keras `Sequential` (`Dense` + `Softmax`) | ~%97 - %99 | ~%97 - %99 |

---

## 🖥️ Canlı Streamlit Uygulaması Özellikleri

* **PDF ve TXT Özgeçmiş Yükleme:** Doğrudan `.pdf` veya `.txt` formatında CV yükleyerek veya hazır örnekleri seçerek anlık meslek tahmini alma.
* **Çift Model Desteği:** Aynı anda hem Klasik ML hem de Keras Deep Learning tahminlerini ve en olası ilk 5 pozisyon olasılığını görüntüleme.
* **İş İlanı - CV Uyum Analizi:** Girilen bir iş ilanı metni (Job Description) ile aday CV'si arasındaki **Kosinüs Benzerliği** uyum oranını hesaplama.

---

## 📂 Proje Dizin Yapısı

```text
Resume_Screening_Project/
├── Resume_Screening_Project_Solution.ipynb  # Veri analizi, model eğitimi ve değerlendirme Notebook'u
├── app.py                                   # PDF okuma ve ilan eşleştirme destekli Streamlit uygulaması
├── requirements.txt                         # Gerekli Python kütüphaneleri
├── .gitignore                               # Git takip dışı bırakılan dosya kuralları
└── README.md                                # Proje dokümantasyonu
```

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ANIL08BY/Resume_Screening_Project.git
cd Resume_Screening_Project

# 2. Gerekli paketleri yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```