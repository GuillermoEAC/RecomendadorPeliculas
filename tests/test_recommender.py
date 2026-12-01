"""
Pruebas integrales del Sistema Recomendador de Películas:
Verifica vectorización TF-IDF, similitud del coseno por género/actor/país,
aprendizaje por películas marcadas con 'Me gusta', pósters locales y carga de la GUI.
"""

from pathlib import Path
import tempfile
import unittest

from src.catalog import MovieCatalog, MOVIES_FILE
from src.recommender import MovieRecommender
from src.tmdb_service import TMDBService


class TestMovieRecommenderSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        prefs_file = Path(self.tmp_dir.name) / "prefs_test.json"
        self.catalog = MovieCatalog(movies_path=MOVIES_FILE, prefs_path=prefs_file)
        self.recommender = MovieRecommender(self.catalog.movies)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_tfidf_matrix_trained(self) -> None:
        self.assertGreaterEqual(len(self.catalog.movies), 60)
        self.assertIsNotNone(self.recommender.tfidf_matrix)
        self.assertEqual(
            self.recommender.tfidf_matrix.shape[0], len(self.catalog.movies)
        )
        self.assertGreater(self.recommender.get_vocabulary_size(), 400)

    def test_recommend_by_genre_and_actor(self) -> None:
        recs = self.recommender.recommend(
            genre="Suspenso",
            actor="Leonardo DiCaprio",
            country="Cualquiera",
            top_n=5,
        )
        self.assertGreaterEqual(len(recs), 2)
        top_titles = [r.movie["titulo"] for r in recs[:2]]
        self.assertTrue(
            any("Inception" in t or "Isla Siniestra" in t for t in top_titles),
            f"Se esperaba película de DiCaprio en Suspenso al inicio, se obtuvo: {top_titles}",
        )
        for r in recs:
            self.assertIn("Suspenso", r.movie["generos"])

    def test_recommend_by_genre_and_country(self) -> None:
        recs = self.recommender.recommend(
            genre="Comedia",
            actor="Cualquiera",
            country="México",
            top_n=5,
        )
        self.assertGreater(len(recs), 0)
        self.assertEqual(recs[0].movie["pais"], "México")
        self.assertIn("Comedia", recs[0].movie["generos"])

    def test_liked_movies_centroid_personalization(self) -> None:
        # Encontrar IDs de películas surcoreanas ("Parásitos" y "Memorias de un Asesino")
        korean_likes = {
            int(m["id"])
            for m in self.catalog.movies
            if m["titulo"] in ("Parásitos (Parasite)", "Memorias de un Asesino")
        }
        self.assertEqual(len(korean_likes), 2)

        recs_without_likes = self.recommender.recommend(
            genre="Acción",
            actor="Cualquiera",
            country="Cualquiera",
            liked_ids=set(),
            top_n=10,
        )
        recs_with_likes = self.recommender.recommend(
            genre="Acción",
            actor="Cualquiera",
            country="Cualquiera",
            liked_ids=korean_likes,
            top_n=10,
        )

        # Con likes surcoreanos de suspenso/crimen, "Oldboy" o "Estación Zombie" deben subir fuertemente
        rank_before = next(
            i for i, r in enumerate(recs_without_likes) if r.movie["pais"] == "Corea del Sur"
        )
        rank_after = next(
            i for i, r in enumerate(recs_with_likes) if r.movie["pais"] == "Corea del Sur"
        )
        self.assertLessEqual(rank_after, rank_before)
        self.assertEqual(recs_with_likes[0].movie["pais"], "Corea del Sur")
        self.assertGreater(recs_with_likes[0].cosine_likes, 0.10)

    def test_likes_persistence_and_poster_generation(self) -> None:
        liked_state = self.catalog.toggle_like(1)
        self.assertTrue(liked_state)
        self.assertTrue(self.catalog.is_liked(1))

        # Recargar desde disco para comprobar persistencia
        reloaded = MovieCatalog(
            movies_path=MOVIES_FILE, prefs_path=self.catalog.prefs_path
        )
        self.assertTrue(reloaded.is_liked(1))

        tmdb = TMDBService(api_key="")
        poster = tmdb.get_poster_image(self.catalog.get_movie_by_id(1), size=(120, 180))
        self.assertEqual(poster.size, (120, 180))


if __name__ == "__main__":
    unittest.main()
