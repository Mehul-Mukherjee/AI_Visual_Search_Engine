import streamlit as st
import numpy as np
from PIL import Image
import os

from feature_extractor import extract_features
from search import search

# Load embeddings
features = np.load("embeddings/features.npy")
filenames = np.load("embeddings/filenames.npy", allow_pickle=True)

st.title("🔍 AI Image Search Engine (Caltech-101)")

uploaded_file = st.file_uploader("Upload Query Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    # Show query image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Query Image", width=300)

    # Save temp file
    temp_path = "temp.jpg"
    image.save(temp_path)

    # Extract features
    query_feature = extract_features(temp_path)

    # Search
    results = search(query_feature, features, filenames)

    st.subheader("Top Matches:")

    for path, score in results:
        st.image(path, width=200)
        st.write(f"Similarity: {score:.4f}")