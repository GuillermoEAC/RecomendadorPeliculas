"""
Motor de Recomendación de Películas basado en Machine Learning (Filtrado Basado en Contenido).
Utiliza vectorización TF-IDF (Term Frequency - Inverse Document Frequency) y
Similitud del Coseno (scikit-learn) combinando:
1. Género seleccionado por el usuario.
2. Preferencias explícitas de actor y país de origen.
3. Perfil vectorial histórico estilo Rocchio (centroide positivo de "Me gusta" y rechazo de "No me gusta").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SPANISH_STOPWORDS: Set[str] = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "dos", "el",
    "ella", "ellas", "ellos", "en", "entre", "era", "esa", "esas", "ese",
    "eso", "esos", "esta", "estaba", "estado", "estas", "este", "esto",
    "estos", "fue", "ha", "hace", "hacia", "hasta", "hay", "la", "las", "le",
    "les", "lo", "los", "mas", "me", "mi", "mis", "mucho", "muy", "nada",
    "ni", "no", "nos", "nosotros", "nuestra", "nuestro", "o", "otra", "otras",
    "otro", "otros", "para", "pero", "poco", "por", "porque", "que", "quien",
    "quienes", "se", "sea", "segun", "ser", "si", "sin", "sobre", "solo",
    "su", "sus", "tambien", "tanto", "te", "tiene", "todo", "todos", "tras",
    "tu", "tus", "un", "una", "unas", "uno", "unos", "y", "ya",
}

COMBINED_STOPWORDS: Set[str] = SPANISH_STOPWORDS | {w.lower() for w in ENGLISH_STOP_WORDS}


def normalize_text(text: str) -> str:
    """Elimina acentos, convierte a minúsculas y limpia caracteres especiales."""
    if not text:
        return ""
    nfkd = unicodedata.normalize("NFKD", text.lower().strip())
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9\s]", " ", ascii_str)


def make_entity_token(prefix: str, value: str) -> str:
    """Convierte una entidad (ej. 'Leonardo DiCaprio') en un token único ('actor_leonardo_dicaprio')."""
    clean = "_".join(normalize_text(value).split())
    return f"{prefix}_{clean}" if clean else ""


def clean_free_text(text: str) -> str:
    """Normaliza texto libre (sinopsis/keywords) removiendo palabras vacías en español e inglés."""
    words = normalize_text(text).split()
    filtered = [w for w in words if len(w) > 2 and w not in COMBINED_STOPWORDS]
    return " ".join(filtered)


@dataclass
class RecommendationResult:
    """Representa una película recomendada junto con sus métricas ML y explicación."""

    movie: Dict[str, Any]
    affinity_score: float  # Puntaje combinado normalizado [0.0, 1.0]
    cosine_query: float  # Similitud del coseno respecto a los filtros elegidos
    cosine_likes: float  # Similitud del coseno respecto al perfil de "Me gusta"
    reasons: List[str] = field(default_factory=list)
    most_similar_liked: Optional[Tuple[str, float]] = None
    cosine_dislikes: float = 0.0  # Similitud del coseno respecto a películas rechazadas

    @property
    def percentage(self) -> int:
        """Porcentaje amigable de compatibilidad para mostrar en la interfaz."""
        pct = int(round(min(max(self.affinity_score, 0.05), 0.99) * 100))
        return pct


class MovieRecommender:
    """Motor de Filtrado Basado en Contenido con TF-IDF y Similitud del Coseno."""

    def __init__(self, movies: Sequence[Dict[str, Any]]) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )
        self.movies: List[Dict[str, Any]] = []
        self._id_to_index: Dict[int, int] = {}
        self.tfidf_matrix = None
        self.item_similarity_matrix: Optional[np.ndarray] = None

        self.fit(movies)

    def _build_movie_document(self, movie: Dict[str, Any]) -> str:
        """Construye el documento de características ponderadas de una película para TF-IDF."""
        tokens: List[str] = []

        # 1. Géneros (peso alto: 3 repeticiones de entidad + texto natural)
        for genre in movie.get("generos", []):
            g_tok = make_entity_token("genero", genre)
            if g_tok:
                tokens.extend([g_tok] * 3)
            tokens.append(normalize_text(genre))

        # 2. Actores principales (peso alto: 3 repeticiones de entidad + nombres sueltos para búsqueda parcial)
        for actor in movie.get("actores", []):
            a_tok = make_entity_token("actor", actor)
            if a_tok:
                tokens.extend([a_tok] * 3)
            tokens.extend(normalize_text(actor).split() * 2)

        # 3. País de origen (peso alto: 3 repeticiones de entidad + nombre)
        pais = movie.get("pais", "")
        if pais:
            p_tok = make_entity_token("pais", pais)
            if p_tok:
                tokens.extend([p_tok] * 3)
            tokens.append(normalize_text(pais))

        # 4. Director (peso medio: 2 repeticiones)
        director = movie.get("director", "")
        if director:
            d_tok = make_entity_token("director", director)
            if d_tok:
                tokens.extend([d_tok] * 2)
            tokens.append(normalize_text(director))

        # 5. Palabras clave temáticas (peso medio: 2 repeticiones)
        for kw in movie.get("keywords", []):
            cleaned_kw = clean_free_text(kw)
            if cleaned_kw:
                tokens.extend([cleaned_kw] * 2)

        # 6. Sinopsis limpia de stopwords
        synopsis_clean = clean_free_text(movie.get("sinopsis", ""))
        if synopsis_clean:
            tokens.append(synopsis_clean)

        return " ".join(tokens)

    def _build_query_document(
        self,
        genre: str = "",
        actor: str = "",
        country: str = "",
    ) -> str:
        """Construye el documento vectorial de consulta a partir de las preferencias actuales."""
        tokens: List[str] = []

        if genre and genre.lower() not in ("todos", "cualquiera"):
            g_tok = make_entity_token("genero", genre)
            tokens.extend([g_tok] * 4)
            tokens.append(normalize_text(genre))

        if actor and actor.lower() not in ("todos", "cualquiera"):
            a_tok = make_entity_token("actor", actor)
            tokens.extend([a_tok] * 5)
            tokens.extend(normalize_text(actor).split() * 3)

        if country and country.lower() not in ("todos", "cualquiera"):
            p_tok = make_entity_token("pais", country)
            tokens.extend([p_tok] * 4)
            tokens.append(normalize_text(country))

        return " ".join(tokens)

    def fit(self, movies: Sequence[Dict[str, Any]]) -> None:
        """Entrena el vectorizador TF-IDF y calcula la matriz de similitud del coseno."""
        self.movies = list(movies)
        self._id_to_index = {
            int(m["id"]): idx for idx, m in enumerate(self.movies)
        }

        if not self.movies:
            self.tfidf_matrix = None
            self.item_similarity_matrix = None
            return

        corpus = [self._build_movie_document(m) for m in self.movies]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.item_similarity_matrix = cosine_similarity(
            self.tfidf_matrix, self.tfidf_matrix
        )

    def get_vocabulary_size(self) -> int:
        """Retorna el tamaño del vocabulario TF-IDF aprendido."""
        if not hasattr(self.vectorizer, "vocabulary_"):
            return 0
        return len(self.vectorizer.vocabulary_)

    def get_similar_movies(
        self, movie_id: int, top_n: int = 3
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Devuelve las top_n películas más similares por coseno TF-IDF excluyendo la propia película."""
        if self.item_similarity_matrix is None or int(movie_id) not in self._id_to_index:
            return []

        idx = self._id_to_index[int(movie_id)]
        sims = self.item_similarity_matrix[idx]
        ranked_indices = np.argsort(sims)[::-1]

        results: List[Tuple[Dict[str, Any], float]] = []
        for other_idx in ranked_indices:
            if int(other_idx) == idx:
                continue
            results.append((self.movies[int(other_idx)], float(sims[other_idx])))
            if len(results) >= top_n:
                break
        return results

    def recommend(
        self,
        genre: str = "",
        actor: str = "",
        country: str = "",
        liked_ids: Optional[Set[int]] = None,
        disliked_ids: Optional[Set[int]] = None,
        top_n: int = 10,
        strict_genre: bool = True,
        strict_filters: bool = False,
        exclude_liked: bool = True,
        exclude_disliked: bool = True,
    ) -> List[RecommendationResult]:
        """
        Genera una lista ordenada de recomendaciones usando TF-IDF y Similitud del Coseno.

        Parámetros:
            genre: Género seleccionado por el usuario (ej. 'Ciencia Ficción').
            actor: Actor preferido seleccionado o escrito (opcional).
            country: País de origen preferido (opcional).
            liked_ids: IDs de películas previamente marcadas con 'Me gusta'.
            disliked_ids: IDs de películas marcadas con 'No me gusta' (penalización Rocchio).
            top_n: Número máximo de películas a recomendar.
            strict_genre: Si es True y se eligió un género concreto, filtra a películas de ese género.
            strict_filters: Si es True, exige además coincidencia estricta en país/actor cuando se indiquen.
            exclude_liked: Si es True, no repite en recomendaciones las películas ya marcadas con 'Me gusta'.
            exclude_disliked: Si es True, excluye directamente las películas marcadas con 'No me gusta'.
        """
        if not self.movies or self.tfidf_matrix is None:
            return []

        liked_set = {int(i) for i in (liked_ids or set()) if int(i) in self._id_to_index}
        disliked_set = {
            int(i)
            for i in (disliked_ids or set())
            if int(i) in self._id_to_index and int(i) not in liked_set
        }

        genre_clean = genre.strip() if genre else ""
        if genre_clean.lower() in ("todos", "cualquiera"):
            genre_clean = ""

        actor_clean = actor.strip() if actor else ""
        if actor_clean.lower() in ("todos", "cualquiera"):
            actor_clean = ""

        country_clean = country.strip() if country else ""
        if country_clean.lower() in ("todos", "cualquiera"):
            country_clean = ""

        # 1. Similitud del coseno contra la consulta explícita del usuario
        query_doc = self._build_query_document(
            genre=genre_clean, actor=actor_clean, country=country_clean
        )
        has_explicit_query = bool(query_doc.strip())
        if has_explicit_query:
            query_vec = self.vectorizer.transform([query_doc])
            query_sims = cosine_similarity(self.tfidf_matrix, query_vec).ravel()
        else:
            query_sims = np.zeros(len(self.movies), dtype=float)

        # 2. Similitud del coseno contra el centroide histórico de "Me gusta" (Rocchio positivo)
        liked_indices = [self._id_to_index[mid] for mid in sorted(liked_set)]
        has_likes = len(liked_indices) > 0
        if has_likes:
            liked_vectors = self.tfidf_matrix[liked_indices]
            centroid = np.asarray(liked_vectors.mean(axis=0))
            likes_sims = cosine_similarity(self.tfidf_matrix, centroid).ravel()
        else:
            likes_sims = np.zeros(len(self.movies), dtype=float)

        # 3. Similitud del coseno contra el centroide de "No me gusta" (Rocchio negativo)
        disliked_indices = [self._id_to_index[mid] for mid in sorted(disliked_set)]
        has_dislikes = len(disliked_indices) > 0
        if has_dislikes:
            disliked_vectors = self.tfidf_matrix[disliked_indices]
            neg_centroid = np.asarray(disliked_vectors.mean(axis=0))
            dislikes_sims = cosine_similarity(self.tfidf_matrix, neg_centroid).ravel()
        else:
            dislikes_sims = np.zeros(len(self.movies), dtype=float)

        # Pesos adaptativos según qué información proporcionó el usuario
        has_specific_prefs = bool(actor_clean or country_clean)
        if has_explicit_query and has_likes:
            if has_specific_prefs:
                w_query, w_likes = 0.62, 0.38
            else:
                w_query, w_likes = 0.40, 0.60
        elif has_explicit_query:
            w_query, w_likes = 1.0, 0.0
        elif has_likes:
            w_query, w_likes = 0.0, 1.0
        else:
            w_query, w_likes = 0.0, 0.0

        # Conjuntos auxiliares del historial del usuario para enriquecer explicaciones
        liked_actors: Dict[str, str] = {}
        liked_countries: Dict[str, str] = {}
        liked_directors: Dict[str, str] = {}
        for idx in liked_indices:
            lm = self.movies[idx]
            ltitle = lm.get("titulo", "")
            for a in lm.get("actores", []):
                liked_actors.setdefault(normalize_text(a), ltitle)
            if lm.get("pais"):
                liked_countries.setdefault(normalize_text(lm["pais"]), ltitle)
            if lm.get("director"):
                liked_directors.setdefault(normalize_text(lm["director"]), ltitle)

        actor_norm_query = normalize_text(actor_clean)
        country_norm_query = normalize_text(country_clean)
        genre_norm_query = normalize_text(genre_clean)

        candidates: List[RecommendationResult] = []

        for idx, movie in enumerate(self.movies):
            mid = int(movie["id"])
            if exclude_liked and mid in liked_set:
                continue
            if exclude_disliked and mid in disliked_set:
                continue

            movie_genres_norm = [normalize_text(g) for g in movie.get("generos", [])]
            movie_country_norm = normalize_text(movie.get("pais", ""))
            movie_actors_norm = [normalize_text(a) for a in movie.get("actores", [])]

            genre_match = bool(genre_norm_query and genre_norm_query in movie_genres_norm)
            if strict_genre and genre_norm_query and not genre_match:
                continue

            actor_match_name: Optional[str] = None
            if actor_norm_query:
                for orig_actor, norm_actor in zip(movie.get("actores", []), movie_actors_norm):
                    if actor_norm_query in norm_actor or norm_actor in actor_norm_query:
                        actor_match_name = orig_actor
                        break

            country_match = bool(
                country_norm_query and movie_country_norm == country_norm_query
            )

            if strict_filters:
                if actor_norm_query and not actor_match_name:
                    continue
                if country_norm_query and not country_match:
                    continue

            cos_q = float(query_sims[idx])

            # Evitar fuga de similitud (data leakage) cuando exclude_liked=False
            if has_likes and not exclude_liked and mid in liked_set:
                other_liked = [i for i in liked_indices if i != idx]
                if other_liked:
                    loo_centroid = np.asarray(self.tfidf_matrix[other_liked].mean(axis=0))
                    cos_l = float(
                        cosine_similarity(self.tfidf_matrix[idx], loo_centroid).ravel()[0]
                    )
                else:
                    cos_l = 0.0
            else:
                cos_l = float(likes_sims[idx])

            cos_dis = float(dislikes_sims[idx]) if has_dislikes else 0.0
            raw_ml = (w_query * cos_q) + (w_likes * cos_l)

            # Bonificaciones calibradas (techo máximo 0.22 para no saturar el score ML)
            bonus = 0.0
            reasons: List[str] = []

            if genre_match:
                reasons.append(f"Género seleccionado: {genre_clean}")
                bonus += 0.04

            if actor_match_name:
                reasons.append(f"Actúa tu actor elegido: {actor_match_name}")
                bonus += 0.09

            if country_match:
                reasons.append(f"País elegido: {movie.get('pais')}")
                bonus += 0.06

            # Encontrar la película marcada con "Me gusta" más parecida según similitud del coseno
            best_liked_info: Optional[Tuple[str, float]] = None
            if has_likes and self.item_similarity_matrix is not None:
                best_sim = -1.0
                best_title = ""
                for l_idx in liked_indices:
                    if l_idx == idx:
                        continue
                    sim_val = float(self.item_similarity_matrix[idx, l_idx])
                    if sim_val > best_sim:
                        best_sim = sim_val
                        best_title = self.movies[l_idx].get("titulo", "")
                if best_sim > 0.05 and best_title:
                    best_liked_info = (best_title, best_sim)

            # Explicaciones basadas en el historial previo de "Me gusta"
            if has_likes:
                shared_liked_actors = [
                    orig_a
                    for orig_a, norm_a in zip(movie.get("actores", []), movie_actors_norm)
                    if norm_a in liked_actors and orig_a != actor_match_name
                ]
                if shared_liked_actors:
                    reasons.append(
                        f"Actor de tus favoritas: {shared_liked_actors[0]}"
                    )
                    bonus += 0.04

                if (
                    not country_match
                    and movie_country_norm in liked_countries
                ):
                    reasons.append(
                        f"País afín a tus gustos: {movie.get('pais')}"
                    )
                    bonus += 0.02

                dir_norm = normalize_text(movie.get("director", ""))
                if dir_norm and dir_norm in liked_directors:
                    reasons.append(
                        f"Mismo director que te gustó: {movie.get('director')}"
                    )
                    bonus += 0.03

                if best_liked_info and best_liked_info[1] >= 0.12:
                    reasons.append(
                        f"Similar a «{best_liked_info[0]}» (coseno: {best_liked_info[1]:.2f})"
                    )

            bonus = min(bonus, 0.22)
            rating = float(movie.get("puntuacion", 7.0) or 7.0)
            rating_tiebreaker = (rating / 10.0) * 0.04

            # Penalización Rocchio si el candidato se parece a películas marcadas con "No me gusta"
            dislike_penalty = 0.22 * cos_dis if has_dislikes else 0.0
            if has_dislikes and cos_dis >= 0.25:
                reasons.append(f"Penalizada por similitud con rechazadas (-{dislike_penalty:.2f})")

            # Escalamiento del score para reflejar compatibilidad intuitiva manteniendo el orden ML
            if not has_explicit_query and not has_likes:
                base_score = (rating / 10.0) - dislike_penalty
                final_score = min(0.99, max(0.05, base_score))
                reasons.append(f"Destacada del catálogo (★ {rating:.1f})")
            else:
                scaled_ml = min(raw_ml * 1.45, 0.76)
                raw_final = scaled_ml + bonus + rating_tiebreaker - dislike_penalty
                final_score = min(0.99, max(0.05, raw_final))
                if not reasons:
                    reasons.append(
                        f"Afinidad temática TF-IDF (coseno: {max(cos_q, cos_l):.2f})"
                    )

            candidates.append(
                RecommendationResult(
                    movie=movie,
                    affinity_score=final_score,
                    cosine_query=cos_q,
                    cosine_likes=cos_l,
                    reasons=reasons,
                    most_similar_liked=best_liked_info,
                    cosine_dislikes=cos_dis,
                )
            )

        candidates.sort(
            key=lambda r: (
                r.affinity_score,
                r.cosine_query + r.cosine_likes - r.cosine_dislikes,
                float(r.movie.get("puntuacion", 0)),
            ),
            reverse=True,
        )

        return candidates[:top_n]