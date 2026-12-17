import sys
import os
import pickle
import streamlit as st
import pandas as pd

# Pastikan folder src terbaca agar class ContentBasedRecommender dikenali oleh pickle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from recommender import ContentBasedRecommender

st.set_page_config(page_title="Rekomendasi Berita NLP", layout="wide")
st.title("Sistem Rekomendasi Artikel Berita Berbasis NLP")
st.caption("Content-Based Filtering menggunakan TF-IDF & Latent Semantic Embeddings (Cosine Similarity)")

@st.cache_resource
def load_model():
    with open("models/recommender_artifacts.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()
df = model.df

col1, col2 = st.columns([2, 1])
with col1:
    selected_title = st.selectbox("Pilih Artikel Referensi:", df["title"].tolist())
with col2:
    method = st.radio("Metode Representasi:", ["embeddings", "tfidf"], horizontal=True)
    top_k = st.slider("Jumlah Rekomendasi (Top-K):", min_value=3, max_value=10, value=5)

selected_row = df[df["title"] == selected_title].iloc[0]
st.info(f"**Kategori:** {selected_row['category']} | **ID:** {selected_row['doc_id']}\n\n{selected_row['content']}")

if st.button("Tampilkan Rekomendasi Serupa", type="primary"):
    recs = model.recommend(selected_row["doc_id"], top_k=top_k, method=method)
    st.subheader(f"Top-{top_k} Artikel Paling Mirip ({method.upper()})")
    st.dataframe(recs, use_container_width=True, hide_index=True)
