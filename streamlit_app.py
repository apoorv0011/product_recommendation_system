import streamlit as st
from recommender import load_data, build_tfidf_matrix, recommend_products

st.set_page_config(page_title="Walmart Product Recommender", layout="wide")

# Load data
df = load_data()
tfidf, tfidf_matrix = build_tfidf_matrix(df)

# UI
st.title("🛒 Walmart Product Recommendation System")
st.markdown("#### Find similar products based on your interest")

# Search bar
product_names = df["Product Name"].dropna().unique().tolist()
selected_product = st.selectbox("Select a product to get recommendations", product_names)

if st.button("Get Recommendations"):
    recommendations = recommend_products(selected_product, df, tfidf, tfidf_matrix)
    st.markdown("### 🧠 Recommended Products")
    for _, row in recommendations.iterrows():
        st.image(row["Product Image Url"], width=150)
        st.write(f"**{row['Product Name']}**")
        st.caption(f"Brand: {row['Product Brand']} | ⭐ {row['Product Rating']}")
