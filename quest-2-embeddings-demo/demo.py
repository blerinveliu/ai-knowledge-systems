import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

# 1. Ngarkojmë modelin për embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Lista e fjalive (3 çifte me kuptim të ngjashëm)
sentences = [
    "Notion AI helps you write and summarize notes faster.",
    "Use artificial intelligence inside your workspace to automate writing.",
    "Build a company wiki to organize team knowledge.",
    "Centralize all internal documentation in one shared place.",
    "Buy a lightweight laptop for programming and design.",
    "Fast portable computer with long battery life.",
]

# 3. Kthimi në embeddings
embeddings = model.encode(sentences)

# 4. Ulja e dimensioneve në 2D
pca = PCA(n_components=2)
coords = pca.fit_transform(embeddings)

# 5. Vizatimi dhe ruajtja e grafikut
plt.figure(figsize=(10, 6))
colors = ["blue", "blue", "green", "green", "red", "red"]

for i, sentence in enumerate(sentences):
    x, y = coords[i]
    plt.scatter(x, y, color=colors[i], s=150)
    plt.text(x + 0.02, y + 0.02, f"S{i + 1}: {sentence[:35]}...", fontsize=9)

plt.title("Demo e Embeddings: Fjalitë me kuptim të ngjashëm rrinë afër")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("embeddings_plot.png", dpi=200)
plt.show()