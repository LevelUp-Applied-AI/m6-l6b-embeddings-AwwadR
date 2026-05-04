"""
Module 6 Week B — Lab: Embeddings Comparison

Compare three text representation methods — TF-IDF, GloVe, and
DistilBERT — on the BBC News corpus (5 categories).
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine


def build_tfidf(texts):
    """Build TF-IDF representations for a list of texts.

    Returns (tfidf_matrix, vectorizer).
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    return tfidf_matrix, vectorizer

def compute_tfidf_similarity(tfidf_matrix):
    """Compute pairwise cosine similarity from a TF-IDF matrix.

    Returns a numpy array of shape (n, n).
    """
    return sklearn_cosine(tfidf_matrix)


def load_glove(filepath):
    """Load pre-trained GloVe vectors from a text file.

    Returns a dict mapping each word to a numpy array.
    """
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


def text_to_glove(text, embeddings):
    """Compute the average GloVe embedding for a text.

    Skip out-of-vocabulary words. If every word is OOV, return a zero
    vector of shape (50,).
    """
    words = re.findall(r"\b\w+\b", text.lower())

    vectors = []
    
    for word in words:
        if word in embeddings:
            vectors.append(embeddings[word])
    
    if len(vectors) == 0:
        return np.zeros(50, dtype=np.float32)
    
    return np.mean(vectors, axis=0)


def extract_bert_embedding(text, tokenizer, model):
    """Extract a sentence embedding from DistilBERT.

    Returns a numpy array of shape (768,).
    """
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]

    # Mean pooling while ignoring padding tokens
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask

    summed_embeddings = masked_embeddings.sum(dim=1)
    token_counts = mask.sum(dim=1)

    mean_embedding = summed_embeddings / token_counts

    return mean_embedding.squeeze().numpy()



def compare_similarities(texts, queries, tfidf_sim, glove_embeddings,
                         bert_model, bert_tokenizer):
    """Compare similarity rankings across TF-IDF, GloVe, and BERT.

    For each query, find the top-3 most similar texts under each method,
    excluding the query itself. Return:

        {query_text: {"tfidf": [(text, score), ...],
                      "glove": [(text, score), ...],
                      "bert":  [(text, score), ...]}}
    """
    results = {}

    glove_dict = glove_embeddings

    # Convert all texts to Glove vectors
    all_glove_vectors = np.array([text_to_glove(text, glove_dict) for text in texts])

    # Convert all texts to BERT vectors
    all_bert_vectors = np.array([extract_bert_embedding(text, bert_tokenizer, bert_model) for text in texts])

    for query in queries:
        query_index = texts.index(query)

        # ---------- TF-IDF ----------
        tfidf_scores = tfidf_sim[query_index]

        tfidf_ranked = []
        for index, score in enumerate(tfidf_scores):
            if index != query_index:
                tfidf_ranked.append((index, score))
        
        tfidf_ranked.sort(key=lambda x:x[1], reverse=True)

        tfidf_top3 = []
        for index, score in tfidf_ranked[:3]:
            tfidf_top3.append((texts[index], float(score)))
        
        # ---------- Glove ----------
        query_glove_vector = all_glove_vectors[query_index].reshape(1, -1)
        glove_scores = sklearn_cosine(query_glove_vector, all_glove_vectors).flatten()

        glove_ranked = []
        for index, score in enumerate(glove_scores):
            if index != query_index:
                glove_ranked.append((index, score))
        
        glove_ranked.sort(key=lambda x: x[1], reverse=True)

        glove_top3 = []
        for index, score in glove_ranked[:3]:
            glove_top3.append((texts[index], float(score)))
        
        # ---------- BERT ----------
        query_bert_vector = all_bert_vectors[query_index].reshape(1, -1)
        bert_scores = sklearn_cosine(query_bert_vector, all_bert_vectors).flatten()

        bert_ranked = []
        for index, score in enumerate(bert_scores):
            if index != query_index:
                bert_ranked.append((index, score))
        
        bert_ranked.sort(key=lambda x: x[1], reverse=True)

        bert_top3 = []
        for index, score in bert_ranked[:3]:
            bert_top3.append((texts[index], float(score)))

        results[query] = {
            "tfidf": tfidf_top3, "glove": glove_top3, "bert": bert_top3 
        }

    return results

if __name__ == "__main__":
    import torch
    from transformers import AutoTokenizer, AutoModel

    # Load data
    df = pd.read_csv("data/bbc_news.csv")
    texts = df["text"].tolist()
    print(f"Loaded {len(texts)} texts")

    # Task 1: TF-IDF
    result = build_tfidf(texts)
    if result:
        tfidf_matrix, vectorizer = result
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        tfidf_sim = compute_tfidf_similarity(tfidf_matrix)
        if tfidf_sim is not None:
            print(f"TF-IDF similarity matrix shape: {tfidf_sim.shape}")

    # Task 2: GloVe
    glove = load_glove("data/glove_50k_50d.txt")
    if glove:
        print(f"Loaded {len(glove)} GloVe vectors")
        sample_emb = text_to_glove(texts[0], glove)
        if sample_emb is not None:
            print(f"Sample GloVe text embedding shape: {sample_emb.shape}")

    # Task 3: DistilBERT
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    sample_bert = extract_bert_embedding(texts[0], tokenizer, model)
    if sample_bert is not None:
        print(f"Sample BERT embedding shape: {sample_bert.shape}")

    # Task 4: Compare — pick one query per category so the cross-method
    # ranking comparison is not degenerate (the CSV is sorted by category,
    # so texts[:5] would all be from the same one).
    if result and glove and tfidf_sim is not None:
        queries = [df[df["category"] == cat]["text"].iloc[0]
                   for cat in df["category"].unique()]
        comparison = compare_similarities(
            texts, queries, tfidf_sim, glove, model, tokenizer
        )
        if comparison:
            for q in list(comparison.keys())[:2]:
                print(f"\nQuery: {q[:80]}...")
                for method in ["tfidf", "glove", "bert"]:
                    top = comparison[q].get(method, [])
                    print(f"  {method}: {[t[:40] for t, _ in top[:3]]}")
