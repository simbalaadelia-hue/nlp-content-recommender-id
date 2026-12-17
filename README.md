# Sistem Rekomendasi Konten Artikel Berita Bahasa Indonesia Berbasis NLP (Content-Based Filtering)

Project Akhir Mata Kuliah **Text Mining dan Natural Language Processing** (Program Studi Teknik Informatika, Semester Ganjil 2026/2027) — **Topik 10: Rekomendasi Konten Berbasis NLP**.

## 1. Deskripsi Singkat
Sistem ini merekomendasikan artikel berita berbahasa Indonesia yang relevan berdasarkan kemiripan konten teks (`title` + `content`). Sistem membandingkan dua pendekatan representasi fitur dan pemodelan:
1. **Model Baseline (Leksikal):** Pembobotan **TF-IDF** + **Cosine Similarity**.
2. **Model Lanjutan (Semantik):** **Latent Semantic Dense Embeddings (Truncated SVD 32-dimensi)** + **Cosine Similarity** (serta opsi dukungan *IndoBERT Sentence Embeddings* via Hugging Face).

## 2. Struktur Direktori Repository
```text
├── data/
│   └── berita_indonesia_clean.csv      # Dataset bersih hasil preprocessing (600 artikel, 5 kategori)
├── models/
│   └── recommender_artifacts.pkl       # Matriks vektor TF-IDF & Embeddings terlatih
├── notebooks/
│   └── NLP_Content_Recommender.ipynb   # Notebook end-to-end reproducible (EDA, Modeling, Evaluasi)
├── src/
│   ├── preprocessing.py                # Modul cleaning, tokenisasi, stopword removal, stemming
│   ├── recommender.py                  # Kelas ContentBasedRecommender (TF-IDF & Embeddings)
│   └── app_streamlit.py                # Antarmuka demo interaktif berbasis Streamlit
├── requirements.txt                    # Daftar dependensi library Python
└── README.md                           # Dokumentasi utama project
```

## 3. Cara Menjalankan Project
1. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan pipeline pemodelan & evaluasi:
   ```bash
   python src/recommender.py
   ```
3. Jalankan antarmuka demo aplikasi secara lokal:
   ```bash
   streamlit run src/app_streamlit.py
   ```

## 4. Ringkasan Hasil Evaluasi (Top-5 Recommendation)
| Model | Precision@5 | MRR@5 | NDCG@5 | Intra-Category Sim |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Cosine Similarity (Baseline)** | 100.0% | 100.0% | 100.0% | 0.1670 |
| **Latent Semantic Embeddings SVD-32 (Lanjutan)** | 100.0% | 100.0% | 100.0% | 0.2775 |

## 5. Identitas Kelompok
* **Anggota 1:** [Nama Anggota 1] — [Alifka Adelia Simbala (23210078)]
* **Anggota 2:** [Nama Anggota 2] — [Intan Nirmalasari Toding (23210083)]
* **Anggota 3:** [Nama Anggota 3] — [Mei Nurani Malau (23210042)]
* **Anggota 4:** [Nama Anggota 3] — [Marshanda Sri Amelia br. Sirait (23210040)]

