import os
import numpy as np
from tqdm import tqdm
from feature_extractor import extract_features

DATASET_PATH = "data/caltech-101"
SAVE_PATH = "embeddings"

features = []
filenames = []

print("Building embeddings...")

for root, dirs, files in os.walk(DATASET_PATH):
    for file in tqdm(files):
        if file.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(root, file)

            try:
                feat = extract_features(path)
                features.append(feat)
                filenames.append(path)
            except:
                continue

features = np.array(features)

os.makedirs(SAVE_PATH, exist_ok=True)

np.save(os.path.join(SAVE_PATH, "features.npy"), features)
np.save(os.path.join(SAVE_PATH, "filenames.npy"), filenames)

print("Done! Embeddings saved.")
print("Total images:", len(filenames))