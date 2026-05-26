from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import numpy as np
from typing import List
import re

def limpiar_mensaje(texto: str) -> str:
    return texto.strip()

def es_valido(texto: str) -> bool:
    palabras = texto.strip().split()
    if len(palabras) < 3:
        return False
    return True

def es_spam(texto: str) -> bool:
    """Filtra mensajes que no son preguntas útiles."""
    texto = texto.strip()
    # Números de teléfono
    if re.match(r'^\+?\d[\d\s\-]{6,}$', texto):
        return True
    # Solo números
    if re.match(r'^[\d\s\+\-\.]+$', texto):
        return True
    # Muy corto
    if len(texto) < 10:
        return True
    # Solo emojis o caracteres especiales
    if re.match(r'^[\W\d_]+$', texto):
        return True
    return False

def detect_patterns(messages: List[str], n_clusters: int = 5) -> List[dict]:
    # Filtrar spam antes de clustering
    messages = [m for m in messages if es_valido(m) and not es_spam(m)]

    if len(messages) < 2:
        return []

    if len(messages) < n_clusters:
        n_clusters = max(1, len(messages) // 2)

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = vectorizer.fit_transform(messages)

    # Sin random_state para que varíe cada vez
    km = KMeans(n_clusters=n_clusters, n_init=10)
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

        sorted_indices = np.argsort(distances)
        sorted_messages = [group[i] for i in sorted_indices]

        representative = sorted_messages[0]
        for msg in sorted_messages:
            if es_valido(msg) and not es_spam(msg):
                representative = msg
                break

        results.append({
            "cluster_id": label,
            "count": len(group),
            "representative_question": representative,
        })

    results.sort(key=lambda x: x["count"], reverse=True)
    return results

def suggest_faqs(clusters: List[dict]) -> List[dict]:
    return [{
        "suggested_question": c["representative_question"],
        "suggested_answer": "",
        "frequency": c["count"],
        "approved": False
    } for c in clusters]