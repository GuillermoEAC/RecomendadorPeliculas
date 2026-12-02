"""
Evaluación offline del motor TF-IDF + Rocchio mediante Precision@K y NDCG@K.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.catalog import MovieCatalog
from src.recommender import MovieRecommender


def precision_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for mid in top_k if mid in relevant_ids)
    return hits / k


def ndcg_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    top_k = recommended_ids[:k]
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, mid in enumerate(top_k)
        if mid in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0


def main() -> None:
    catalog = MovieCatalog()
    recommender = MovieRecommender(catalog.movies)
    k = 5

    print(
        f"=== Evaluación Offline CineIA (Catálogo: {len(catalog.movies)} películas, "
        f"Vocabulario: {recommender.get_vocabulary_size()} términos) ===\n"
    )
    precisions: List[float] = []
    ndcgs: List[float] = []

    for genre in catalog.get_all_genres():
        genre_movies = [
            int(m["id"]) for m in catalog.movies if genre in m.get("generos", [])
        ]
        if len(genre_movies) < 6:
            continue

        mid_point = len(genre_movies) // 2
        train_likes = set(genre_movies[:mid_point])
        test_relevant = set(genre_movies[mid_point:])

        recs = recommender.recommend(
            genre="Todos",
            liked_ids=train_likes,
            top_n=k,
            strict_genre=False,
            exclude_liked=True,
        )
        rec_ids = [int(r.movie["id"]) for r in recs]

        p_k = precision_at_k(rec_ids, test_relevant, k)
        n_k = ndcg_at_k(rec_ids, test_relevant, k)
        precisions.append(p_k)
        ndcgs.append(n_k)

        print(
            f"Perfil '{genre:<16}' (Likes={len(train_likes)}, Test={len(test_relevant)}) "
            f"-> Precision@{k}: {p_k:.2f} | NDCG@{k}: {n_k:.2f}"
        )

    if precisions:
        print("\n--------------------------------------------------------------")
        print(f"Promedio Global Precision@{k}: {sum(precisions) / len(precisions):.3f}")
        print(f"Promedio Global NDCG@{k}:      {sum(ndcgs) / len(ndcgs):.3f}")


if __name__ == "__main__":
    main()
