# recommender.py
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_resource
def load_data():
    df = pd.read_csv("marketing_sample.tsv", sep="\t")
    df = df[['Uniq Id', 'Product Id', 'Product Rating', 'Product Reviews Count',
             'Product Category', 'Product Brand', 'Product Name', 
             'Product Image Url', 'Product Description', 'Product Tags']]
    df.dropna(subset=["Product Name", "Product Description"], inplace=True)
    return df

@st.cache_resource
def build_tfidf_matrix(df):
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    matrix = tfidf.fit_transform(df['Product Description'])
    return tfidf, matrix

def recommend_products(query, df, tfidf, matrix, top_n=5):
    query_vec = tfidf.transform([query])
    similarity = cosine_similarity(query_vec, matrix).flatten()
    indices = similarity.argsort()[-top_n:][::-1]
    return df.iloc[indices][['Product Name', 'Product Brand', 'Product Image Url', 'Product Rating']]
