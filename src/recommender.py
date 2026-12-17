import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import clean_and_tokenize


class ContentBasedRecommender:
    """Sistem Rekomendasi Artikel Berita Berbasis TF-IDF dan Latent Semantic Embeddings."""

    def __init__(self, n_components: int = 32):
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.df = None
        self.tfidf_matrix = None
        self.emb_matrix = None

    def fit(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True).copy()
        if "clean_text" not in self.df.columns:
            combined = self.df["title"] + " " + self.df["content"]
            self.df["clean_text"] = combined.apply(lambda x: " ".join(clean_and_tokenize(x)))

        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["clean_text"])
        raw_emb = self.svd.fit_transform(self.tfidf_matrix)
        self.emb_matrix = normalize(raw_emb)
        return self

    def recommend(self, doc_id: str, top_k: int = 5, method: str = "embeddings") -> pd.DataFrame:
        matches = self.df.index[self.df["doc_id"] == doc_id].tolist()
        if not matches:
            raise ValueError(f"Dokumen {doc_id} tidak ditemukan.")
        idx = matches[0]

        if method == "tfidf":
            sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        else:
            sims = cosine_similarity(self.emb_matrix[idx : idx + 1], self.emb_matrix).flatten()

        sims[idx] = -1.0
        top_indices = np.argsort(sims)[::-1][:top_k]

        res = self.df.loc[top_indices, ["doc_id", "title", "category"]].copy()
        res["similarity_score"] = np.round(sims[top_indices], 4)
        res.insert(0, "rank", range(1, top_k + 1))
        return res

    def save(self, filepath: str):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)


if __name__ == "__main__":
    df_news = pd.read_csv("data/berita_indonesia_clean.csv")
    model = ContentBasedRecommender(n_components=32).fit(df_news)
    model.save("models/recommender_artifacts.pkl")
    print("Model berhasil dilatih dan disimpan ke models/recommender_artifacts.pkl")
    print(model.recommend("ART-0001", top_k=5, method="embeddings").to_string(index=False))
