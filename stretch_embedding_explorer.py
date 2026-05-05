"""
Module 6 Week B — Stretch: Embedding Space Explorer

Creates 2D visualizations for:
1. Word-level GloVe embeddings
2. Document-level DistilBERT embeddings
"""

import os 
import re 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModel
import torch

def load_glove(filepath):
    """Load GloVe vectors into dictionaty."""
    embeddings = {}

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) < 2:
                continue
            word = parts[0]
            vector = np.array(parts[1:], dtype=np.float32)
            embeddings[word] = vector
    
    return embeddings

def get_word_categories():
    """Return 200 words grouped into 5 semantic categories."""
    categories = {
        "countries": [
            "jordan", "egypt", "syria", "lebanon", "iraq", "saudi", "qatar", "kuwait",
            "bahrain", "oman", "yemen", "turkey", "iran", "france", "germany", "italy",
            "spain", "china", "japan", "india", "pakistan", "canada", "america", "mexico",
            "brazil", "argentina", "russia", "ukraine", "poland", "sweden", "norway",
            "finland", "australia", "korea", "thailand", "malaysia", "indonesia",
            "morocco", "tunisia", "algeria"
        ],
        "sports": [
            "football", "basketball", "tennis", "cricket", "rugby", "golf", "boxing",
            "swimming", "running", "cycling", "baseball", "volleyball", "hockey",
            "skiing", "wrestling", "athletics", "marathon", "stadium", "coach",
            "player", "team", "match", "goal", "score", "league", "tournament",
            "champion", "medal", "race", "winner", "referee", "fans", "defender",
            "striker", "goalkeeper", "training", "fitness", "competition", "season",
            "olympics"
        ],
        "business": [
            "money", "bank", "market", "finance", "stocks", "shares", "trade", "profit",
            "loss", "company", "business", "economy", "economic", "investment",
            "investor", "growth", "revenue", "sales", "price", "cost", "budget",
            "tax", "debt", "loan", "credit", "currency", "dollar", "euro", "inflation",
            "interest", "capital", "industry", "jobs", "wages", "retail", "customer",
            "management", "strategy", "contract", "merger"
        ],
        "technology": [
            "computer", "software", "hardware", "internet", "website", "network",
            "data", "database", "server", "cloud", "mobile", "phone", "device",
            "application", "app", "digital", "robot", "algorithm", "python", "java",
            "code", "program", "programming", "machine", "learning", "artificial",
            "intelligence", "email", "security", "password", "encryption", "browser",
            "search", "engine", "chip", "processor", "screen", "keyboard", "camera",
            "technology"
        ],
        "emotions": [
            "happy", "sad", "angry", "afraid", "fear", "joy", "love", "hate",
            "excited", "nervous", "calm", "peaceful", "worried", "anxious",
            "proud", "ashamed", "guilty", "hopeful", "lonely", "confident",
            "confused", "surprised", "bored", "tired", "relaxed", "stress",
            "grief", "pain", "pleasure", "trust", "doubt", "jealous", "kind",
            "cruel", "friendly", "upset", "satisfied", "disappointed", "brave",
            "weak"
        ]
    }

    return categories

def collect_word_vectors(glove, word_categories):
    """Collect GloVe vectors for selected categorized words."""
    words = []
    labels = []
    vectors = []

    for category, category_words in word_categories.items():
        for word in category_words:
            if word in glove:
                words.append(word)
                labels.append(category)
                vectors.append(glove[word])
    
    return words, labels, np.array(vectors)

def reduce_to_2d(vectors, method="tsne", random_state=42):
    """Reduce high-dimensional vectors to 2D using t-SNE or PCA."""
    if method == "tsne":
        n_samples = vectors.shape[0]

        if n_samples <= 20:
            perplexity = 5
        else:
            perplexity = 30

        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=random_state,
            init="pca",
            learning_rate="auto"
        )

        return reducer.fit_transform(vectors)

    if method == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
        return reducer.fit_transform(vectors)

    raise ValueError("method must be either 'tsne' or 'pca'")


def plot_word_embeddings(points_2d, words, labels, output_path):
    """Create a 2D scatter plot of word embeddings."""
    plt.figure(figsize=(12, 9))

    unique_labels = sorted(set(labels))

    for label in unique_labels:
        x_values = []
        y_values = []

        for i, word_label, in enumerate(labels):
            if word_label == label:
                x_values.append(points_2d[i, 0])
                y_values.append(points_2d[i, 1])
        plt.scatter(x_values, y_values, label=label, alpha=0.75)

    # Annotate at least 10 notable words
    notable_words = [
        "jordan", "france", "football", "tennis", "money",
        "market", "computer", "internet", "happy", "angry"
    ]

    for i, word in enumerate(words):
        if word in notable_words:
            plt.annotate(word, (points_2d[i, 0], points_2d[i, 1]), fontsize=9)

    plt.title("2D Visualization of 200 GloVe Word Embeddings using t-SNE")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

def select_bbc_articles(df, per_category=4):
    """Select articles from each BBC category."""
    selected_df = df.groupby("category").head(per_category).copy()
    selected_df = selected_df.reset_index(drop=True)
        
    return selected_df

def extract_bert_embedding(text, tokenizer, model):
    """Extract a DistilBERT document embedding using mean pooling."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)
    
    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    
    summed_embeddings = masked_embeddings.sum(dim=1)
    token_counts = mask.sum(dim=1)

    mean_embedding = summed_embeddings / token_counts

    return mean_embedding.squeeze().numpy()

def build_document_embeddings(texts, tokenizer, model):
    """Build DistilBERT embeddings for a list of texts."""
    embeddings = []

    for text in texts:
        embedding = extract_bert_embedding(text, tokenizer, model)
        embeddings.append(embedding)
    
    return np.array(embeddings)

def plot_document_embeddings(points_2d, selected_df, output_path):
    """Create a 2D scatter plot of BBC article embeddings."""
    plt.figure(figsize=(12, 9))

    categories = selected_df["category"].tolist()
    texts = selected_df["text"].tolist()
    unique_categories = sorted(set(categories))

    for category in unique_categories:
        x_values = []
        y_values = []

        for i, article_category in enumerate(categories):
            if article_category == category:
                x_values.append(points_2d[i, 0])
                y_values.append(points_2d[i, 1])
        plt.scatter(x_values, y_values, label=category, alpha=0.8)
    
    # Annotate each point with category + short text
    for i, text in enumerate(texts):
        short_label = categories[i] + ": " + text[:25]
        plt.annotate(short_label, (points_2d[i, 0], points_2d[i, 1]), fontsize=7)
    
    plt.title("2D Visualization of 20 BBC Article DistilBERT Embeddings using t-SNE")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    print("Loading GloVe vectors...")
    glove = load_glove("data/glove_50k_50d.txt")
    print(f"Loaded {len(glove)} GloVe vectors")

    print("\nPreparing word categories...")
    word_categories = get_word_categories()
    words, word_labels, word_vectors = collect_word_vectors(glove, word_categories)

    print(f"Collected {len(words)} word vectors")

    print("\nReducing word vectors to 2D using t-SNE...")
    word_points_2d = reduce_to_2d(word_vectors, method="tsne")

    word_plot_path = "outputs/stretch_glove_words_tsne.png"
    plot_word_embeddings(word_points_2d, words, word_labels, word_plot_path)
    print(f"Saved word embedding plot to {word_plot_path}")

    print("\nLoading BBC News data...")
    df = pd.read_csv("data/bbc_news.csv")
    selected_df = select_bbc_articles(df, per_category=4)

    print("Selected articles by category:")
    print(selected_df["category"].value_counts())

    print("\nLoading DistilBERT...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    print("\nBuilding document embeddings...")
    document_texts = selected_df["text"].tolist()
    document_vectors = build_document_embeddings(document_texts, tokenizer, model)

    print("\nReducing document embeddings to 2D using t-SNE...")
    document_points_2d = reduce_to_2d(document_vectors, method="tsne")

    document_plot_path = "outputs/stretch_bert_documents_tsne.png"
    plot_document_embeddings(document_points_2d, selected_df, document_plot_path)
    print(f"Saved document embedding plot to {document_plot_path}")

    print("\nDone.")