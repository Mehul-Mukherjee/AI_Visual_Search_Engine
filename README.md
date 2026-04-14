

# 📌 README.md


# 🔍 AI Image Search Engine (Streamlit + Deep Learning)

A content-based image retrieval system built using **PyTorch (ResNet18 feature extraction)** and **cosine similarity search**, deployed with a **Streamlit UI**.  
This project enables users to upload an image and retrieve visually similar images from the Caltech-101 dataset.

---

## 🚀 Demo

Upload an image → get top visually similar images ranked by similarity score.

---

## 🧠 Tech Stack

- Python 3.10+
- PyTorch (ResNet18 pretrained model)
- Torchvision
- NumPy
- Scikit-learn
- Streamlit
- PIL (Pillow)

---

## 📂 Dataset

This project uses the **Caltech-101 dataset**:

- 101 object categories
- ~9,000 images
- Common benchmark dataset for image classification and retrieval

📌 Dataset source:  
https://www.kaggle.com/datasets?search=caltech+101

---

## ⚙️ How It Works

### 1. Feature Extraction
Each image is passed through a pretrained **ResNet18 model** (without classification layer) to generate a high-dimensional feature vector.

### 2. Embedding Indexing
All dataset images are converted into feature vectors and stored as NumPy arrays.

### 3. Similarity Search
Given a query image:
- Extract features
- Compute **cosine similarity**
- Retrieve top-K most similar images

---

## 📁 Project Structure

```text
AI_Visual_Search_Engine/
│
├── app.py                  # Streamlit UI
├── index.py                # Build embeddings from dataset
├── search.py               # Cosine similarity search logic
├── feature_extractor.py    # ResNet18 feature extractor
│
├── embeddings/             # (ignored in Git)
│   ├── features.npy
│   └── filenames.npy
│
├── data/                   # Dataset (ignored in Git)
│   └── caltech-101/
│
└── .gitignore
````

---

## 🧪 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/image-search-engine.git
cd image-search-engine
```

---

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

### Step 1: Build embeddings

```bash
python index.py
```

### Step 2: Launch Streamlit app

```bash
streamlit run app.py
```

---

## 📌 Features

* 🧠 Deep learning-based image embeddings (ResNet18)
* 🔍 Fast similarity search using cosine similarity
* 📤 Image upload via Streamlit UI
* 🖼️ Top-K visually similar image retrieval
* 📦 Offline embedding generation for efficiency

---

## 📊 Example Output

Upload a query image → system returns:

* Most visually similar images
* Similarity scores for each result

---

## ⚠️ Important Notes

* The dataset (`caltech-101`) is NOT included in the repository due to size.
* Embedding files (`.npy`) are also excluded from GitHub.
* Run `index.py` first before launching the app.

---

## 🧱 Future Improvements

* Upgrade to CLIP-based semantic search (text + image)
* Use FAISS for faster large-scale retrieval
* Deploy on Streamlit Cloud / HuggingFace Spaces
* Add bounding box visualization for similarity regions

---

## 👨‍💻 Author

**Mehul Mukherjee**

---

## 📜 License

This project is licensed under the MIT License.

```

