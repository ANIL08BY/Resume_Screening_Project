import os
import re
import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from pypdf import PdfReader
from textblob import Word
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from huggingface_hub import hf_hub_download, list_repo_files

st.set_page_config(
    page_title="Resume Screening & Job Matcher",
    page_icon="📄",
    layout="wide"
)

HF_REPO_ID = "Anl08By/Resume_Screening_Project"
LOCAL_MODEL_DIR = "saved_models_resume"


@st.cache_resource
def setup_nltk():
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    return True


setup_nltk()


def get_hf_token():
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    try:
        return st.secrets.get("HF_TOKEN", None)
    except Exception:
        return None


def resolve_artifact(filename, repo_files, token=None):
    for path in [os.path.join(LOCAL_MODEL_DIR, filename), filename]:
        if os.path.exists(path):
            return path

    target_remote = filename
    if repo_files:
        for rf in repo_files:
            if rf == filename or rf.endswith("/" + filename):
                target_remote = rf
                break

    return hf_hub_download(repo_id=HF_REPO_ID, filename=target_remote, token=token)


@st.cache_resource(show_spinner=True)
def load_resume_assets():
    token = get_hf_token()
    try:
        repo_files = list_repo_files(repo_id=HF_REPO_ID, token=token)
    except Exception:
        repo_files = []

    model_path = resolve_artifact("resume_model.pkl", repo_files, token)
    vec_path = resolve_artifact("resume_vectorizer.pkl", repo_files, token)
    le_path = resolve_artifact("label_encoder.pkl", repo_files, token)

    ml_model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    label_encoder = joblib.load(le_path)

    dl_model = None
    dl_vec = None
    try:
        dl_path = resolve_artifact("resume_dl_model.keras", repo_files, token)
        dl_model = tf.keras.models.load_model(dl_path, compile=False)
        # Vektörleştirici TF-IDF ise aynı sözlükle CountVectorizer yeniden oluşturulur (DL eğitim uyumu için)
        if isinstance(vectorizer, TfidfVectorizer):
            dl_vec = CountVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                vocabulary=vectorizer.vocabulary_
            )
        else:
            dl_vec = vectorizer
    except Exception:
        pass

    return ml_model, vectorizer, label_encoder, dl_model, dl_vec


# Notebook ile birebir aynı ön işleme ve özellik mühendisliği fonksiyonları
def ozgecmis_temizle(metin):
    metin = str(metin).lower()
    metin = re.sub(r"http\S+|www\S+", " ", metin)
    metin = re.sub(r"\brt\b|\bcc\b", " ", metin)
    metin = re.sub(r"[^a-z\s]", " ", metin)
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin


def ekkok(metin):
    try:
        kelimeler = [Word(k).lemmatize() for k in metin.split() if len(k) > 2]
    except Exception:
        kelimeler = [k for k in metin.split() if len(k) > 2]
    return " ".join(kelimeler)


def extract_cv_stats(raw_text):
    words = str(raw_text).split()
    char_count = len(str(raw_text))
    word_count = len(words)
    avg_len = (sum(len(w) for w in words) / word_count) if word_count > 0 else 0.0
    upper_terms = sum(1 for w in words if w.isupper() and len(w) >= 2)
    return char_count, word_count, round(avg_len, 2), upper_terms


def read_uploaded_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


with st.sidebar:
    st.header("📄 Proje Bilgileri")
    st.write(
        "25 farklı uzmanlık alanına göre özgeçmişleri (CV) sınıflandırır ve iş ilanı (Job Description) ile "
        "Kosinüs Benzerliği (`cosine_similarity`) uyum skoru hesaplar."
    )
    st.markdown("---")
    st.markdown(f"🤗 [Hugging Face Model Repo](https://huggingface.co/{HF_REPO_ID})")

st.title("📄 Resume Screening (Özgeçmiş Tarama ve Pozisyon Eşleştirme)")

try:
    ml_model, vectorizer, le, dl_model, dl_vec = load_resume_assets()
except Exception as err:
    st.error(f"Model dosyaları yüklenirken hata oluştu: {err}")
    st.stop()

tab1, tab2 = st.tabs(["🎯 Özgeçmiş Meslek Sınıflandırma", "🤝 İş İlanı - CV Uyum Eşleştirme"])

sample_resumes = {
    "Örnek CV 1 - Data Science": (
        "Experienced in Python, Pandas, NumPy, Scikit-Learn, Machine Learning, Deep Learning, "
        "NLP, data analysis, feature engineering, SQL and Streamlit model deployment."
    ),
    "Örnek CV 2 - Testing / QA Engineer": (
        "Software Testing and Quality Assurance Engineer experienced in manual testing, automation testing, "
        "Selenium, Pytest, Playwright, API testing, test cases, bug tracking, JIRA and agile methodologies."
    ),
    "Örnek CV 3 - Java Developer": (
        "Java Developer skilled in Core Java, Spring Boot, Hibernate, Microservices, RESTful APIs, "
        "Maven, MySQL, object oriented programming and enterprise backend development."
    ),
    "Örnek CV 4 - DevOps Engineer": (
        "DevOps Engineer hands-on with Docker, Kubernetes, AWS, Jenkins CI/CD pipelines, Terraform, "
        "Linux administration, Git, cloud infrastructure monitoring and automation."
    )
}

with tab1:
    col_in1, col_in2 = st.columns([2, 1])
    with col_in1:
        chosen_cv = st.selectbox("Hazır Örnek Özgeçmiş Seçin:", list(sample_resumes.keys()))
    with col_in2:
        uploaded_cv = st.file_uploader("Veya Dosya Yükleyin (.pdf / .txt)", type=["pdf", "txt"])

    initial_cv_text = sample_resumes[chosen_cv]
    if uploaded_cv is not None:
        initial_cv_text = read_uploaded_file(uploaded_cv)

    cv_input = st.text_area("Özgeçmiş (CV) Metni:", value=initial_cv_text, height=180)

    if st.button("🚀 Pozisyonu Tahmin Et", type="primary"):
        if not cv_input.strip():
            st.warning("Lütfen geçerli bir özgeçmiş metni girin veya dosya yükleyin.")
        else:
            c_cnt, w_cnt, avg_w, up_cnt = extract_cv_stats(cv_input)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Karakter Sayısı", c_cnt)
            m2.metric("Kelime Sayısı", w_cnt)
            m3.metric("Ort. Kelime Boyu", avg_w)
            m4.metric("Teknik Kısaltma Sayısı", up_cnt)

            cleaned = ekkok(ozgecmis_temizle(cv_input))
            vec_input = vectorizer.transform([cleaned])
            pred_code = ml_model.predict(vec_input)[0]
            pred_label = le.inverse_transform([pred_code])[0]

            r1, r2 = st.columns(2)
            with r1:
                st.subheader("🏆 Klasik ML Tahmini")
                st.success(f"**Tahmin Edilen Pozisyon:** {pred_label}")

            with r2:
                st.subheader("🧠 Deep Learning (Keras ANN) Tahmini")
                if dl_model is not None and dl_vec is not None:
                    x_dl = dl_vec.transform([cleaned]).toarray().astype("float32")
                    probs = dl_model.predict(x_dl, verbose=0)[0]
                    dl_idx = int(np.argmax(probs))
                    dl_label = le.inverse_transform([dl_idx])[0]
                    st.info(f"**DL Tahmin Edilen Pozisyon:** {dl_label} (`%{probs[dl_idx]*100:.1f}`)")

                    top5_idx = np.argsort(probs)[-5:][::-1]
                    top5_df = pd.DataFrame({
                        "Meslek Kategorisi": le.inverse_transform(top5_idx),
                        "Olasılık (%)": np.round(probs[top5_idx] * 100, 2)
                    })
                    st.dataframe(top5_df, use_container_width=True)
                else:
                    st.warning("Deep Learning modeli yüklenemedi.")

with tab2:
    st.write("İş ilanı metni ile özgeçmiş metni arasındaki **TF-IDF / N-Gram Kosinüs Benzerliğini** hesaplar.")
    default_jd = (
        "Looking for a QA Automation Testing Engineer skilled in Selenium, Python, Pytest, "
        "API testing, defect tracking, regression testing and test cases."
    )
    jd_text = st.text_area("İş İlanı Metni (Job Description):", value=default_jd, height=120)
    candidate_cv = st.text_area("Karşılaştırılacak Aday Özgeçmişi (CV):", value=sample_resumes["Örnek CV 2 - Testing / QA Engineer"], height=150)

    if st.button("📊 Uyum Skorunu Hesapla"):
        if not jd_text.strip() or not candidate_cv.strip():
            st.warning("Lütfen hem iş ilanı hem de özgeçmiş alanını doldurun.")
        else:
            clean_jd = ekkok(ozgecmis_temizle(jd_text))
            clean_cand = ekkok(ozgecmis_temizle(candidate_cv))
            v_jd = vectorizer.transform([clean_jd])
            v_cand = vectorizer.transform([clean_cand])

            sim_score = float(cosine_similarity(v_jd, v_cand)[0][0])
            cand_cat = le.inverse_transform([ml_model.predict(v_cand)[0]])[0]

            c1, c2 = st.columns(2)
            c1.metric("Kosinüs Benzerliği Uyum Skoru", f"%{sim_score * 100:.2f}")
            c2.metric("Adayın Tahmini Uzmanlık Kategorisi", cand_cat)
            st.progress(min(max(sim_score, 0.0), 1.0))
