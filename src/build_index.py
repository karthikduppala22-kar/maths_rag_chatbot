import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Path to PDFs
pdf_folder = "../pdfs"

print("🔹 Extracting text from PDFs...")

all_text = ""

for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(pdf_folder, filename)
        print(f"Reading {filename}...")
        reader = PdfReader(pdf_path)

        for page in reader.pages:
            text = page.extract_text()
            if text:
                all_text += text + "\n"

print("✅ Text extraction complete.")

# ----------- Manual Chunking -----------

print("🔹 Splitting text into chunks...")

chunk_size = 500
chunk_overlap = 100

chunks = []
start = 0

while start < len(all_text):
    end = start + chunk_size
    chunk = all_text[start:end]
    chunks.append(chunk)
    start = end - chunk_overlap

print(f"✅ Total chunks created: {len(chunks)}")

# ----------- Embeddings -----------

print("🔹 Creating embeddings...")

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)

# ----------- FAISS Index -----------

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

print("✅ FAISS index created.")

# ----------- Save Index -----------

os.makedirs("../vector_store", exist_ok=True)

faiss.write_index(index, "../vector_store/faiss_index.index")

with open("../vector_store/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("🎉 Index building complete and saved.")
