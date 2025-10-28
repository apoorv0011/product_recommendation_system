import streamlit as st
from recommender import load_data, recommend_products

st.set_page_config(page_title="🛍️ Smart Product Recommender", layout="wide")

st.title("🛍️ Smart Product Recommender")
st.markdown("Find products similar to what you love — powered by ML, Sentiment, and Semantic Matching.")

# -------------------------
# Load data once
# -------------------------
with st.spinner("Loading dataset..."):
    df = load_data()
st.success(f"Loaded dataset with {len(df)} rows")

# -------------------------
# Sidebar controls
# -------------------------
st.sidebar.header("Options")
num_recs = st.sidebar.slider("Number of Recommendations", 1, 10, 5)
sort_by = st.sidebar.selectbox("Sort By", ["similarity", "rating", "sentiment"])
use_semantic = st.sidebar.checkbox("Use Semantic Embeddings (Sentence Transformers)")

# -------------------------
# Product search / dropdown
# -------------------------
st.markdown("### 🔍 Search or select a product")

# Use the 'name' column we created in recommender.load_data()
if "name" not in df.columns or df["name"].isna().all():
    st.error("No product name column found or it is empty. Please check your dataset.")
    st.stop()

# Build suggestions list (unique, sane strings)
product_list = sorted(df["name"].dropna().astype(str).unique().tolist())

# Streamlit selectbox supports typing to filter automatically. Ensure options is not empty.
selected = st.selectbox("Start typing or pick a product:", options=[""] + product_list, index=0)

# Immediately run recommendations on selection (no button required)
if selected:
    with st.spinner("Generating recommendations..."):
        recs = recommend_products(selected, df=df, num_recommendations=num_recs, sort_by=sort_by, use_semantic=use_semantic)

    if recs is None or recs.empty:
        st.warning("No recommendations found for that query. Try a different product or a more specific name.")
    else:
        st.success(f"Top {len(recs)} recommendations similar to **{selected}**")
        for _, row in recs.iterrows():
            # Display a compact card-like output
            st.markdown(f"### {row.get('name', 'Unknown')}")
            brand = row.get("brand", row.get("Product Brand", "N/A"))
            category = row.get("category", "N/A")
            rating = row.get("rating", "N/A")
            sentiment = row.get("sentiment", 0.0)
            similarity = row.get("similarity", 0.0)
            st.write(f"**Brand:** {brand}  |  **Category:** {category}")
            st.write(f"⭐ Rating: {rating}  |  💬 Sentiment: {sentiment:.2f}  |  📈 Similarity: {similarity:.3f}")
            desc = row.get("description", "")
            if isinstance(desc, str):
                st.caption(desc[:300] + ("..." if len(desc) > 300 else ""))
            st.divider()

else:
    st.info("Select a product from the dropdown above. The box filters as you type — click inside and start typing to see suggestions.")
