import re

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "dalam", "untuk", "dengan", "pada", "adalah",
    "ini", "itu", "juga", "akan", "terus", "menjadi", "karena", "mampu", "seiring",
    "menurut", "berdasarkan", "sebagai", "bagian", "secara", "oleh", "para", "selain",
    "dapat", "telah", "saat", "hingga", "antara", "agar", "serta", "atau", "bahwa",
    "guna", "upaya", "strategi", "optimalisasi", "pengembangan", "prioritas",
    "terbukti", "evaluasi", "berkala", "dilakukan", "memastikan", "program", "berjalan",
    "efektif", "memberi", "dampak", "terukur", "bagi", "publik", "kebijakan", "turut",
    "bersinggungan", "isu", "sedang", "berkembang"
}

def simple_stem_id(word: str) -> str:
    """Stemming ringan afiks Bahasa Indonesia (dapat diganti Sastrawi StemmerFactory)."""
    for suf in ["kannya", "annya", "lah", "kah", "nya", "kan", "an", "i"]:
        if len(word) > len(suf) + 4 and word.endswith(suf):
            word = word[:-len(suf)]
            break
    for pref in ["meng", "meny", "men", "mem", "me", "peng", "peny", "pen", "pem", "ber", "ter", "per", "di", "ke", "se"]:
        if len(word) > len(pref) + 4 and word.startswith(pref):
            word = word[len(pref):]
            break
    return word

def clean_and_tokenize(text: str, use_stemming: bool = True) -> list[str]:
    """Melakukan case folding, cleaning regex, tokenisasi, stopword removal, dan stemming."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 2 and t not in STOPWORDS_ID]
    if use_stemming:
        tokens = [simple_stem_id(t) for t in tokens]
    return tokens
