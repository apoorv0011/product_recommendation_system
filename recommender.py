import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from sentence_transformers import SentenceTransformer
import difflib

# NOTE: Do NOT use streamlit UI calls here (no st.*). Keep this module pure logic.


def _detect_name_column(df: pd.DataFrame):
    """Return the best product-name column present in df."""
    candidates = [
        "Product Name", "ProductTitle", "Product Title", "name", "Name", "product_name"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: try any column that looks like 'product' + 'name'
    for c in df.columns:
        if "product" in c.lower() and "name" in c.lower():
            return c
    return None


def load_data(data_path: str = os.path.join("data", "marketing_sample.tsv")) -> pd.DataFrame:
    """Load dataset and normalize columns. Returns DataFrame with a guaranteed 'name' column."""
    df = pd.read_csv(data_path, sep="\t", on_bad_lines="skip", dtype=str)
    df.columns = [c.strip() for c in df.columns]

    # If there's a Product Name or similar, use it; otherwise try Title, name, etc.
    name_col = _detect_name_column(df)
    if name_col is None:
        # create a fallback name column
        df["name"] = df.iloc[:, 0].astype(str).fillna("Unknown Product")
    else:
        df["name"] = df[name_col].astype(str).fillna("Unknown Product")

    # Description column detection
    desc_candidates = ["Product Description", "ProductDescription", "description", "Description"]
    desc_col = next((c for c in desc_candidates if c in df.columns), None)
    df["description"] = df[desc_col].astype(str).fillna("") if desc_col else ""

    # Brand, rating, category (optional)
    df["brand"] = df.get("Product Brand", df.get("Brand", df.get("product_brand", pd.Series("", index=df.index))))
    df["category"] = df.get("Product Category", df.get("category", ""))
    df["rating"] = df.get("Rating", df.get("rating", 0))

    # Safe conversions
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0)

    # Sentiment (cheap)
    df["sentiment"] = df["description"].apply(lambda x: TextBlob(str(x)).sentiment.polarity if pd.notna(x) else 0.0)

    # Combined text for TF-IDF / semantic embeddings
    df["combined_text"] = df["name"].fillna("") + " " + df["description"].fillna("") + " " + df["brand"].fillna("")

    # Add lowercase helper for matching
    df["name_lower"] = df["name"].str.lower()

    # Reset index to ensure integer index continuity
    df = df.reset_index(drop=True)
    return df


# Cache embeddings in memory for repeated calls (simple memoization)
_embeddings_cache = {"model_name": None, "model": None, "embeddings": None}


def build_embeddings(df: pd.DataFrame, model_name: str = "all-MiniLM-L6-v2"):
    """Build or reuse SentenceTransformer embeddings (returns model, embeddings np.array)."""
    # If already cached and same model_name, reuse
    if _embeddings_cache["model_name"] == model_name and _embeddings_cache["embeddings"] is not None:
        return _embeddings_cache["model"], _embeddings_cache["embeddings"]

    model = SentenceTransformer(model_name)
    emb = model.encode(df["combined_text"].tolist(), show_progress_bar=True, convert_to_numpy=True)
    _embeddings_cache.update({"model_name": model_name, "model": model, "embeddings": emb})
    return model, emb


def _find_best_match(df: pd.DataFrame, query: str, cutoff_substring=True, fuzzy_cutoff=0.6):
    """Return the best matching product name (exact -> substring -> difflib)."""
    if not query or not isinstance(query, str):
        return None

    q = query.strip().lower()
    if q == "":
        return None

    # exact match
    exact_mask = df["name_lower"] == q
    if exact_mask.any():
        return df.loc[exact_mask.index[exact_mask].tolist()[0], "name"]

    # substring match (contains)
    if cutoff_substring:
        contains_mask = df["name_lower"].str.contains(q, na=False)
        if contains_mask.any():
            # return the first matched product (could improve by popularity/score)
            return df.loc[contains_mask.idxmax(), "name"]

    # fuzzy match using difflib on name list
    choices = df["name"].dropna().astype(str).tolist()
    close = difflib.get_close_matches(query, choices, n=1, cutoff=fuzzy_cutoff)
    return close[0] if close else None


def recommend_products(product_query: str,
                       df: pd.DataFrame = None,
                       num_recommendations: int = 5,
                       sort_by: str = "similarity",
                       use_semantic: bool = False):
    """
    Return a DataFrame of recommended products similar to the product_query.
    - product_query: free-text (case-insensitive, substring or fuzzy).
    - df: optional preloaded dataframe (if None, function loads it from default path).
    """
    if df is None:
        df = load_data()

    if not isinstance(product_query, str) or product_query.strip() == "":
        # return empty DataFrame if no query provided
        return pd.DataFrame()

    # find best match in the dataset
    best_name = _find_best_match(df, product_query)
    if best_name is None:
        # no match
        return pd.DataFrame()

    # compute similarity matrix (semantic or tfidf)
    if use_semantic:
        _, embeddings = build_embeddings(df)
        cosine_sim = cosine_similarity(embeddings, embeddings)
    else:
        tfidf = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(df["combined_text"])
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # map name -> index (first occurrence)
    indices = pd.Series(df.index, index=df["name"]).drop_duplicates()
    if best_name not in indices.index:
        return pd.DataFrame()
    idx = int(indices[best_name])

    # get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # skip the first one (itself) and take top-k
    top_scores = sim_scores[1:num_recommendations + 1]
    rec_indices = [i for i, s in top_scores]

    recs = df.loc[rec_indices].copy()
    recs["similarity"] = [s for _, s in top_scores]

    # sort by user's preference
    if sort_by == "sentiment" and "sentiment" in recs.columns:
        recs = recs.sort_values(by="sentiment", ascending=False)
    elif sort_by == "rating" and "rating" in recs.columns:
        recs = recs.sort_values(by="rating", ascending=False)
    else:
        recs = recs.sort_values(by="similarity", ascending=False)

    # return only useful columns to the UI (but keep others present)
    return recs.reset_index(drop=True)
