# Quest 2: Embeddings & Semantic Similarity Demo

A small Python demo that converts 6 sentences about Notion and technology into embeddings using `all-MiniLM-L6-v2`, reduces them to 2D with PCA, and plots them to show how semantically similar sentences cluster together.

## How to Run
```bash
pip install sentence-transformers scikit-learn matplotlib
python demo.py
