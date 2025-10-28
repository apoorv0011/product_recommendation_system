# app.py
import streamlit as st
import pandas as pd
from recommender import load_data, build_tfidf_matrix, recommend_products

# 🌙 Page Config
st.set_page_config(page_title="Smart Product Recommender", page_icon="🛒", layout="wide")

# 💅 Custom CSS for elegant dark design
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
        margin: 15px 0;
        box-shadow: 0 4px 12px rgba(255,255,255,0.1);
        transition: all 0.2s ease-in-out;
    }
    .product-card:hover {
        box-shadow: 0 6px 18px rgba(255,255,255,0.2);
        transform: scale(1.02);
    }
    .product-image {
        width: 100%;
        height: 200px;
        object-fit: contain;
        border-radius: 10px;
        background-color: #fff;
    }
    </style>
""", unsafe_allow_html=True)

# 🔄 Load Data & Build Matrix
st.sidebar.success("✅ Data loaded successfully!")
df = load_data()
tfidf, matrix = build_tfidf_matrix(df)

# 🧠 Prepare full suggestions list
product_names = sorted(df['Product Name'].dropna().unique())

# 🏷️ Title
st.markdown("<h1 style='text-align:center;'>🛍️ Smart Product Recommender</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Find products similar to what you love — powered by TF-IDF & Machine Learning.</p>", unsafe_allow_html=True)

# 🔍 Search or select product
st.markdown("### 🔍 Search or select a product:")

search_query = st.text_input("Start typing a product name...", "")

# Dynamically filter product suggestions
if search_query:
    filtered = [p for p in product_names if search_query.lower() in p.lower()]
else:
    filtered = product_names[:20]  # show first 20 when empty

selected = st.selectbox("Or pick from suggestions:", filtered, index=None, placeholder="Choose a product...")

# 🧾 Display recommendations
if selected:
    st.subheader(f"🧠 Recommendations for **{selected}**:")
    results = recommend_products(selected, df, tfidf, matrix, top_n=5)

    # Show selected product image
    selected_row = df[df['Product Name'] == selected].iloc[0]
    if 'Product Image Url' in selected_row and pd.notna(selected_row['Product Image Url']):
        st.image(selected_row['Product Image Url'], caption=selected, use_container_width=True)

    # Show recommendation cards
    for _, row in results.iterrows():
        print(row)
        st.markdown(f"""
        <div class="product-card">
            # <img src="{row['Product Image Url']}" class="product-image">
            <h4>{row['Product Name']}</h4>
            <p>🧾 <b>Brand:</b> {row.get('Product Brand', 'N/A')}</p>
            <p>⭐ <b>Rating:</b> {row.get('Product Rating', 'N/A')}</p>
        </div>
        """, unsafe_allow_html=True)
