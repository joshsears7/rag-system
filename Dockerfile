# Pinned to the digest of the image the verified build (2026-12-29) used: the bare tag
# moves underneath an idle Space and changes it on its next rebuild.
FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

# System deps for PDF/DOCX processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (cached layer — split so model download layer is separate)
# Full hashed lock (uv pip compile hf_space/requirements.txt): unpinned sub-dependencies
# drifted between rebuilds and broke the live demo (pyarrow vs NumPy).
COPY hf_space/requirements.lock ./requirements.lock
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

# Pre-download models into the image so cold starts don't re-download them.
# These layers are cached by Docker and reused on every container restart.
RUN python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
# The Space runs bge-large (EMBEDDING_MODEL); baked in so a cold start never depends on a
# 1.3 GB download from the Hub succeeding.
RUN python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5')"
RUN python3 -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Copy application code (after model download so code changes don't invalidate model cache)
COPY . .

# Create data directories
RUN mkdir -p /app/data/chroma_db /app/data

# HF Spaces requires port 7860
# Per-visitor collections, Second Brain and chat history (demo.py); local runs stay shared.
ENV PUBLIC_DEMO=1
EXPOSE 7860

CMD ["streamlit", "run", "hf_space/app.py", "--server.port", "7860", "--server.address", "0.0.0.0"]
