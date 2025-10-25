# app.py
import streamlit as st
from recommender import load_data, build_tfidf_matrix, recommend_products

# 🌙 Page Config
st.set_page_config(page_title="Smart Product Recommender", page_icon="🛒", layout="wide")

# 💅 Custom CSS for beautiful design
st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #1a1a1a, #000000);
        color: white;
        font-family: 'Poppins', sans-serif;
    }
    .product-card {
        border-radius: 15px;
        background-color: #222;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 12px rgba(255,255,255,0.1);
    }
    .product-card:hover {
        box-shadow: 0 6px 18px rgba(255,255,255,0.2);
        transform: scale(1.02);
    }
    </style>
""", unsafe_allow_html=True)

# 🔄 Load Data & Build Matrix
st.sidebar.success("🔄 Loading data...")
df = load_data()
tfidf, matrix = build_tfidf_matrix(df)

# 🧠 Prepare suggestions
suggestions = sorted(df['Product Name'].dropna().unique()[:50])  # top 50 names

# 🏷️ Title
st.markdown("<h1 style='text-align:center;'>🛍️ Smart Product Recommender</h1>", unsafe_allow_html=True)

# 🔍 Search bar with suggestions
selected = st.selectbox("Type or select a product to search:", suggestions, index=None, placeholder="Search a product...")

if selected:
    st.subheader(f"Recommendations for **{selected}**:")
    results = recommend_products(selected, df, tfidf, matrix, top_n=5)
    for _, row in results.iterrows():
        st.markdown(f"""
        <div class="product-card">
            <img src="{row['Product Image Url']}" width="100%">
            <h4>{row['Product Name']}</h4>
            <p>🧾 Brand: {row['Product Brand']}</p>
            <p>⭐ Rating: {row['Product Rating']}</p>
        </div>
        """, unsafe_allow_html=True)
