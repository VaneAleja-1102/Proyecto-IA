from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import numpy as np
from typing import List

def detect_patterns(messages: List[str], n_clusters: int = 5) -> List[dict]:
    if len(messages) < n_clusters:
        n_clusters = max(1, len(messages) // 2)

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = vectorizer.fit_transform(messages)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(X)
    labels = km.labels_

    clusters = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(messages[idx])

    results = []
    for label, group in clusters.items():
        centroid = km.cluster_centers_[label]
        group_vectors = vectorizer.transform(group)
        distances = np.linalg.norm(group_vectors.toarray() - centroid, axis=1)
        representative = group[int(np.argmin(distances))]
        results.append({
            "cluster_id": label,
            "count": len(group),
            "representative_question": representative,
            "sample_messages": group[:3]
        })

    results.sort(key=lambda x: x["count"], reverse=True)
    return results

def suggest_faqs(clusters: List[dict]) -> List[dict]:
    return [{
        "suggested_question": c["representative_question"],
        "suggested_answer": "",
        "frequency": c["count"],
        "based_on": c["sample_messages"],
        "approved": False
    } for c in clusters]