import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def search(query_feature, features, filenames, top_k=5):

    query_feature = np.array(query_feature)

    # FIX SHAPE ISSUES
    if query_feature.ndim == 1:
        query_feature = query_feature.reshape(1, -1)

    if features.ndim == 1:
        features = features.reshape(1, -1)

    similarities = cosine_similarity(query_feature, features)[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    results = [(filenames[i], similarities[i]) for i in top_indices]

    return results