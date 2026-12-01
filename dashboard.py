import streamlit as st
import numpy as np
import re
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# --- 1. PENGATURAN HALAMAN DASHBOARD ---
st.set_page_config(page_title="Dashboard Sentimen Aksi Kamisan", page_icon="⚖️", layout="centered")

# --- 2. FUNGSI UNTUK MEMUAT MODEL & TOKENIZER ---
# Menggunakan @st.cache_resource agar model hanya dimuat sekali (tidak berat)
@st.cache_resource
def load_assets():
    model = load_model('model_hybrid_kamisan.h5')
    with open('tokenizer_kamisan.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    stemmer = StemmerFactory().create_stemmer()
    return model, tokenizer, stemmer

model, tokenizer, stemmer = load_assets()

# --- 3. KAMUS NORMALISASI (SLANG WORD) ---
slang_dict = {
    "yg": "yang", "ga": "tidak", "gak": "tidak", "enggak": "tidak", "g": "tidak",
    "kalo": "kalau", "kl": "kalau", "klo": "kalau", "dgn": "dengan", "dr": "dari",
    "bgt": "banget", "bener": "benar", "udah": "sudah", "udh": "sudah", "sdh": "sudah",
    "gw": "saya", "gue": "saya", "gua": "saya", "lu": "kamu", "lo": "kamu",
    "gpp": "tidak apa apa", "gapapa": "tidak apa apa", "ajg": "anjing", "bgst": "bangsat",
    "wowok": "prabowo", "wowo": "prabowo", "mulyono": "jokowi", "wiwi": "jokowi",
    "krn": "karena", "tp": "tapi", "tpi": "tapi", "trs": "terus", "jd": "jadi",
    "utk": "untuk", "cmn": "cuma", "pd": "pada", "jg": "juga", "sm": "sama",
    "hr": "hari", "rame": "ramai"
}

# --- 4. FUNGSI PREPROCESSING TEKS ---
def preprocess_text(text):
    # a. Case Folding
    text = str(text).lower()
    # b. Cleaning
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    # c. Normalisasi Slang
    words = text.split()
    normalized_words = [slang_dict.get(word, word) for word in words]
    text = ' '.join(normalized_words)
    # d. Stemming
    text = stemmer.stem(text)
    return text

# --- 5. TAMPILAN ANTARMUKA (UI) DASHBOARD ---
st.title("⚖️ Analisis Sentimen Isu Aksi Kamisan")
st.markdown("""
Aplikasi ini menggunakan **Hybrid Deep Learning (CNN-BiLSTM)** untuk menganalisis opini publik secara otomatis.
Silakan masukkan teks opini (tweet) di bawah ini untuk melihat hasil klasifikasi sentimennya.
""")

st.divider()

# Kotak input teks
user_input = st.text_area("Masukkan opini atau cuitan tentang Aksi Kamisan:", height=150, placeholder="Ketik di sini...")

# Tombol untuk menganalisis
if st.button("🔍 Analisis Sentimen", type="primary"):
    if user_input.strip() == "":
        st.warning("⚠️ Harap masukkan teks opini terlebih dahulu.")
    else:
        with st.spinner("Mesin sedang memproses dan menganalisis teks..."):
            # 1. Bersihkan teks inputan user
            cleaned_text = preprocess_text(user_input)
            
            # 2. Ubah teks menjadi angka (Tokenisasi & Padding)
            # Ingat: Model kita kemarin menggunakan max_length = 50
            seq = tokenizer.texts_to_sequences([cleaned_text])
            padded = pad_sequences(seq, maxlen=50, padding='post')
            
            # 3. Lakukan Prediksi
            prediction = model.predict(padded)
            # Urutan kelas Keras kita kemarin: [Negatif(0), Netral(1), Positif(2)]
            class_idx = np.argmax(prediction[0])
            
            # 4. Tampilkan Hasil
            st.divider()
            st.subheader("Hasil Analisis:")
            
            if class_idx == 2:
                st.success(f"🟢 **SENTIMEN POSITIF** (Keyakinan: {prediction[0][2]*100:.2f}%)")
                st.markdown("*Teks ini terdeteksi sebagai bentuk dukungan, apresiasi, atau kritik konstruktif terkait perjuangan HAM.*")
            elif class_idx == 1:
                st.info(f"🔵 **SENTIMEN NETRAL** (Keyakinan: {prediction[0][1]*100:.2f}%)")
                st.markdown("*Teks ini terdeteksi sebagai informasi faktual, berita, atau pernyataan tanpa emosi yang memihak.*")
            else:
                st.error(f"🔴 **SENTIMEN NEGATIF** (Keyakinan: {prediction[0][0]*100:.2f}%)")
                st.markdown("*Teks ini terdeteksi sebagai bentuk penolakan, cibiran, sarkasme, atau ketidaksetujuan terhadap aksi.*")
            
            # Fitur Tambahan: Tampilkan teks yang sudah dibersihkan ke pengguna
            with st.expander("Klik untuk melihat proses di belakang layar (Preprocessing)"):
                st.write("**Teks Asli:**", user_input)
                st.write("**Teks Setelah Dicuci & Di-stemming:**", cleaned_text)
                st.write("**Matriks Vektor (Pad Sequences):**", str(padded))

st.caption("© 2026 | Dikembangkan oleh Refy Fadlurohman - Fakultas Ilmu Komputer, Universitas Kuningan")