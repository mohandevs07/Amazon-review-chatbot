"""
csv -> pick columns -> clean -> chunk -> "product + review" -> embed -> Chroma
"""
import re
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# ---------------- CONFIG
CSV_PATH = "reviews.csv"
PRODUCT_COL = "name"            # product name column
REVIEW_COL = "reviews.text"     # review text column
RATING_COL = "reviews.rating"
MAX_ROWS = 5000

CHUNK_SIZE = 500             # characters per chunk
CHUNK_OVERLAP = 50         # characters shared between neighbouring chunks

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = "chroma_db"
COLLECTION = "amazon_reviews"
# -------------------------------------------------------------------


def clean(text):
    text = re.sub(r"<[^>]+>", " ", str(text))   # remove html tags
    text = re.sub(r"\s+", " ", text)            # fix whitespace/newlines
    return text.strip()


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if len(text) <= size:
        return [text]
    chunks, step = [], size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + size]
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


def main():
    # 1. load only the needed columns
    cols = [PRODUCT_COL, REVIEW_COL, RATING_COL]
    df = pd.read_csv(CSV_PATH, usecols=cols)
    df = df.dropna(subset=[PRODUCT_COL, REVIEW_COL, RATING_COL]).drop_duplicates(subset=[PRODUCT_COL, REVIEW_COL, RATING_COL])
    if MAX_ROWS:
        df = df.head(MAX_ROWS)
    print(f"Rows after cleaning: {len(df)}")

    # 2. clean + chunk + prepend product name
    texts, metas = [], []
    for _, row in df.iterrows():
        product = clean(row[PRODUCT_COL])
        review = clean(row[REVIEW_COL])
        if not review:
            continue
        for chunk in chunk_text(review):
            texts.append(f"Product: {product}. Review: {chunk}")   # <- this is what gets embedded
            metas.append({
                "product": product,
                "rating": str(row[RATING_COL]) if RATING_COL else "NA",
            })
    print(f"Total chunks: {len(texts)}")

    # 3. embed with HuggingFace model
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True,
                              normalize_embeddings=True)

    # 4. store in Chroma (cosine similarity)
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    B = 500
    for i in range(0, len(texts), B):
        col.add(
            ids=[str(j) for j in range(i, min(i + B, len(texts)))],
            documents=texts[i:i + B],
            embeddings=embeddings[i:i + B].tolist(),
            metadatas=metas[i:i + B],
        )
    print(f"Done. Stored {col.count()} chunks in '{DB_PATH}'")


if __name__ == "__main__":
    main()
