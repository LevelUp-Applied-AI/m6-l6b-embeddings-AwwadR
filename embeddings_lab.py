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

def l2_normalize(matrix):
    """
    L2-normalize a matrix row by row.

    Each row becomes length 1. If a row is all zeros, keep it as zeros.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    # Avoid division by zero
    norms[norms == 0] = 1

    return matrix / norms

def euclidean_distances(query_vector, all_vectors):
    """Compute Euclidean distance from one query vector to all vectors."""
    distances = np.linalg.norm(all_vectors - query_vector, axis=1)
    return distances

def top_3_by_distance(texts, distances, query_index):
    """Return top-3 closest texts by Euclidean distance."""
    ranked = []

    for index, distance in enumerate(distances):
        if index != query_index:
            ranked.append((index, distance))
    
    ranked.sort(key=lambda x: x[1])

    top_results = []

    for index, distance in ranked[:3]:
        top_results.append((texts[index], float(distance)))
    
    return top_results

def compare_normalized_rankings(texts, queries, tfidf_matrix, glove_dict, bert_model, bert_tokenizer):
    """Compare cosine similarity and Euclidean distance rankings after L2 normalization."""
    results = {}

    # Convert TF-IDF sparse matrix to dense array
    tfidf_vectors = tfidf_matrix.toarray()

    # Build Glove vectors
    glove_vectors = np.array([text_to_glove(text, glove_dict) for text in texts])

    # Build Bert vectors
    bert_vectors = np.array([extract_bert_embedding(text, bert_tokenizer, bert_model) for text in texts])

    # L2 normalize all representations
    tfidf_norm = l2_normalize(tfidf_vectors)
    glove_norm = l2_normalize(glove_vectors)
    bert_norm = l2_normalize(bert_vectors)

    representations = {
        "tfidf": tfidf_norm, "glove": glove_norm, "bert": bert_norm
    }

    for query in queries:
        query_index = texts.index(query)
        results[query] = {}

        for method_name, vectors in representations.items():
            query_vector = vectors[query_index].reshape(1, -1)

            # Cosine similarity ranking
            cosine_scores = sklearn_cosine(query_vector, vectors).flatten()
            
            cosine_ranked = []
            for index, score in enumerate(cosine_scores):
                if index != query_index:
                    cosine_ranked.append((index, score))
            
            cosine_ranked.sort(key=lambda x: x[1], reverse=True)

            cosine_top3 = []
            for index, score in cosine_ranked[:3]:
                cosine_top3.append((texts[index], float(score)))
            
            # Euclidean distance ranking
            query_vector_flat = vectors[query_index]
            distances = euclidean_distances(query_vector_flat, vectors)
            distance_top3 = top_3_by_distance(texts, distances, query_index)

            results[query][method_name] = {"cosine": cosine_top3, "euclidean": distance_top3}

    return results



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

def get_ranked_indices(scores, query_index):
    """Return document indices ranked by score, excluding the query itself."""
    ranked = []

    for index, score in enumerate(scores):
        if index != query_index:
            ranked.append((index, score))
    
    ranked.sort(key=lambda x: x[1], reverse=True)

    return [index for index, score in ranked]

def precision_at_k(ranked_indices, relevant_indices, k):
    """Compute Precision@K."""
    top_k = ranked_indices[:k]

    if k == 0:
        return 0.0
    
    relevant_set = set(relevant_indices)

    hits = 0
    for index in top_k:
        if index in relevant_set:
            hits += 1
    return hits / k

def mean_reciprocal_rank(ranked_indices, relevant_indices):
    """Compute Reciprocal Rank for one query."""
    relevant_set = set(relevant_indices)

    for rank, index in enumerate(ranked_indices, start=1):
        if index in relevant_set:
            return 1 / rank
        
    return 0.0

def build_relevance_pairs(df, num_queries=10):
    """Build simple relevance labels using same-category documents.

    Each query is one document, and relevant documents are other documents
    from the same category.
    """
    relevance_pairs = []

    selected_indices = df.groupby("category").head(2).index.tolist()

    for query_index in selected_indices[:num_queries]:
        query_category = df.loc[query_index, "category"]

        relevant_indices = df[
            (df["category"] == query_category) &
            (df.index != query_index)
        ].index.tolist()

        relevance_pairs.append({
            "query_index": query_index,
            "query_text": df.loc[query_index, "text"],
            "category": query_category,
            "relevant_indices": relevant_indices
        })

    return relevance_pairs

def evaluate_retrieval_methods(texts, relevance_pairs, tfidf_sim,
                               glove_dict, bert_model, bert_tokenizer):
    """Evaluate TF-IDF, GloVe, and BERT using MRR, P@3, and P@5."""
    rows = []

    # Build GloVe document vectors
    glove_vectors = np.array([
        text_to_glove(text, glove_dict)
        for text in texts
    ])

    # Build BERT document vectors
    bert_vectors = np.array([
        extract_bert_embedding(text, bert_tokenizer, bert_model)
        for text in texts
    ])

    for pair in relevance_pairs:
        query_index = pair["query_index"]
        relevant_indices = pair["relevant_indices"]
        category = pair["category"]

        # ---------- TF-IDF ----------
        tfidf_scores = tfidf_sim[query_index]
        tfidf_ranked = get_ranked_indices(tfidf_scores, query_index)

        rows.append({
            "method": "tfidf",
            "query_index": query_index,
            "category": category,
            "mrr": mean_reciprocal_rank(tfidf_ranked, relevant_indices),
            "p_at_3": precision_at_k(tfidf_ranked, relevant_indices, 3),
            "p_at_5": precision_at_k(tfidf_ranked, relevant_indices, 5)
        })

        # ---------- GloVe ----------
        query_glove = glove_vectors[query_index].reshape(1, -1)
        glove_scores = sklearn_cosine(query_glove, glove_vectors).flatten()
        glove_ranked = get_ranked_indices(glove_scores, query_index)

        rows.append({
            "method": "glove",
            "query_index": query_index,
            "category": category,
            "mrr": mean_reciprocal_rank(glove_ranked, relevant_indices),
            "p_at_3": precision_at_k(glove_ranked, relevant_indices, 3),
            "p_at_5": precision_at_k(glove_ranked, relevant_indices, 5)
        })

        # ---------- BERT ----------
        query_bert = bert_vectors[query_index].reshape(1, -1)
        bert_scores = sklearn_cosine(query_bert, bert_vectors).flatten()
        bert_ranked = get_ranked_indices(bert_scores, query_index)

        rows.append({
            "method": "bert",
            "query_index": query_index,
            "category": category,
            "mrr": mean_reciprocal_rank(bert_ranked, relevant_indices),
            "p_at_3": precision_at_k(bert_ranked, relevant_indices, 3),
            "p_at_5": precision_at_k(bert_ranked, relevant_indices, 5)
        })

    results_df = pd.DataFrame(rows)

    summary_df = results_df.groupby("method")[["mrr", "p_at_3", "p_at_5"]].mean()
    summary_df = summary_df.reset_index()

    return results_df, summary_df

def simple_word_tokenize(text):
    """Tokenize text using a simple word-based approach similar to GloVe."""
    return re.findall(r"\b\w+\b", text.lower())


def analyze_subword_tokenization(texts, tokenizer):
    """
    Compare simple word tokenization with BERT WordPiece tokenization.

    Returns:
        average_ratios: list of average subword tokens per word for each text
        split_word_counts: dict of words that were split by BERT and their counts
    """
    average_ratios = []
    split_word_counts = {}

    for text in texts:
        words = simple_word_tokenize(text)

        if len(words) == 0:
            average_ratios.append(0)
            continue

        total_subwords = 0

        for word in words:
            subwords = tokenizer.tokenize(word)
            total_subwords += len(subwords)

            # If BERT splits one word into more than one piece, count it
            if len(subwords) > 1:
                split_word_counts[word] = split_word_counts.get(word, 0) + 1

        average_ratio = total_subwords / len(words)
        average_ratios.append(average_ratio)

    return average_ratios, split_word_counts


def get_top_split_words(split_word_counts, top_n=10):
    """Return the most frequently split words by BERT."""
    sorted_words = sorted(
        split_word_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return sorted_words[:top_n]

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
    
        # Tier 1: Normalization comparison
        print("\n--- Tier 1: Normalized Cosine vs Euclidean Rankings ---")

        tier1_results = compare_normalized_rankings(
            texts,
            queries,
            tfidf_matrix,
            glove,
            model,
            tokenizer
        )

        for query, methods in list(tier1_results.items()):
            print(f"\nQuery: {query[:80]}...")

            for method_name, rankings in methods.items():
                cosine_titles = [text[:40] for text, _ in rankings["cosine"]]
                euclidean_titles = [text[:40] for text, _ in rankings["euclidean"]]

                print(f"\n{method_name.upper()}")
                print(f"  Cosine:    {cosine_titles}")
                print(f"  Euclidean: {euclidean_titles}")

        # Tier 2: Subword Tokenization Analysis
        print("\n--- Tier 2: Subword Tokenization Analysis ---")

        average_ratios, split_word_counts = analyze_subword_tokenization(
            texts,
            tokenizer
        )

        corpus_average_ratio = np.mean(average_ratios)
        top_split_words = get_top_split_words(split_word_counts, top_n=10)

        print(f"Average subword tokens per whitespace word: {corpus_average_ratio:.4f}")

        print("\nTop 10 words most frequently split by BERT:")
        for word, count in top_split_words:
            pieces = tokenizer.tokenize(word)
            print(f"{word}: {count} times -> {pieces}")
    
        # Tier 3: Retrieval Evaluation Harness
        print("\n--- Tier 3: Retrieval Evaluation Harness ---")

        relevance_pairs = build_relevance_pairs(df, num_queries=10)

        retrieval_results, retrieval_summary = evaluate_retrieval_methods(
            texts,
            relevance_pairs,
            tfidf_sim,
            glove,
            model,
            tokenizer
        )

        print("\nPer-query retrieval results:")
        print(retrieval_results)

        print("\nAverage retrieval metrics by method:")
        print(retrieval_summary)

        retrieval_results.to_csv("tier3_retrieval_results.csv", index=False)
        retrieval_summary.to_csv("tier3_retrieval_summary.csv", index=False)

        print("\nSaved Tier 3 results to:")
        print("tier3_retrieval_results.csv")
        print("tier3_retrieval_summary.csv")