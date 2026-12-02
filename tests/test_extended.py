import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.catalog import MOVIES_FILE, MovieCatalog
from src.recommender import MovieRecommender
from src.tmdb_service import TMDBService


class TestExtendedCineIA(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.movies_copy = self.tmp_path / "peliculas.json"
        self.prefs_copy = self.tmp_path / "preferencias_usuario.json"
        self.movies_copy.write_text(
            MOVIES_FILE.read_text(encoding="utf-8"), encoding="utf-8"
        )
        self.catalog = MovieCatalog(
            movies_path=self.movies_copy, prefs_path=self.prefs_copy
        )
        self.recommender = MovieRecommender(self.catalog.movies)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_catalog_like_dislike_mutual_exclusion_and_watchlist(self) -> None:
        self.assertTrue(self.catalog.toggle_like(1))
        self.assertTrue(self.catalog.is_liked(1))

        self.assertTrue(self.catalog.toggle_dislike(1))
        self.assertTrue(self.catalog.is_disliked(1))
        self.assertFalse(self.catalog.is_liked(1))

        self.assertTrue(self.catalog.toggle_watchlist(2))
        self.assertEqual([m["id"] for m in self.catalog.get_watchlist_movies()], [2])

        reloaded = MovieCatalog(
            movies_path=self.movies_copy, prefs_path=self.prefs_copy
        )
        self.assertIn(1, reloaded.disliked_ids)
        self.assertNotIn(1, reloaded.liked_ids)
        self.assertIn(2, reloaded.watchlist_ids)

    def test_catalog_add_or_update_and_search(self) -> None:
        new_movie = {
            "titulo": "Película Prueba IA",
            "titulo_original": "AI Test Movie",
            "anio": 2026,
            "generos": ["Ciencia Ficción"],
            "actores": ["Actor Demo"],
            "director": "Directora Demo",
            "pais": "México",
            "puntuacion": 8.9,
            "duracion_min": 115,
            "sinopsis": "Un experimento de aprendizaje automático aplicado al cine.",
            "keywords": ["inteligencia artificial", "algoritmo"],
        }
        added = self.catalog.add_or_update_movie(new_movie)
        self.assertEqual(added["id"], 65)

        found = self.catalog.search_movies(text="Prueba IA", country="México")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["id"], 65)

    def test_recommender_negative_feedback_and_strict_filters(self) -> None:
        strict_res = self.recommender.recommend(
            genre="Ciencia Ficción",
            country="Japón",
            strict_genre=True,
            strict_filters=True,
            top_n=10,
        )
        self.assertTrue(len(strict_res) >= 1)
        for r in strict_res:
            self.assertEqual(r.movie["pais"], "Japón")

        base_recs = self.recommender.recommend(
            genre="Ciencia Ficción", top_n=10, exclude_disliked=False
        )
        target_id = base_recs[0].movie["id"]
        score_before = base_recs[0].affinity_score

        penalized_recs = self.recommender.recommend(
            genre="Ciencia Ficción",
            disliked_ids={target_id},
            top_n=64,
            exclude_disliked=False,
        )
        score_after = next(
            r.affinity_score for r in penalized_recs if r.movie["id"] == target_id
        )
        self.assertLess(score_after, score_before)

    def test_no_self_similarity_leakage_when_exclude_liked_false(self) -> None:
        recs = self.recommender.recommend(
            genre="Todos",
            liked_ids={1},
            exclude_liked=False,
            strict_genre=False,
            top_n=64,
        )
        movie_1_rec = next(r for r in recs if r.movie["id"] == 1)
        self.assertEqual(movie_1_rec.cosine_likes, 0.0)

    @patch("src.tmdb_service.requests.get")
    def test_tmdb_service_mocked_verify_and_search(self, mock_get: MagicMock) -> None:
        service = TMDBService(api_key="fake_v3_key", cache_dir=self.tmp_path / "cache")

        mock_get.return_value = MagicMock(status_code=200)
        valid, _ = service.verify_api_key()
        self.assertTrue(valid)

        search_resp = MagicMock(
            status_code=200,
            json=lambda: {"results": [{"id": 999, "title": "Dune"}]},
        )
        detail_resp = MagicMock(
            status_code=200,
            json=lambda: {
                "id": 999,
                "title": "Duna",
                "original_title": "Dune",
                "release_date": "2021-10-22",
                "genres": [{"name": "Science Fiction"}],
                "origin_country": ["US"],
                "vote_average": 8.0,
                "runtime": 155,
                "overview": "Viaje épico en Arrakis.",
                "poster_path": "",
                "credits": {
                    "cast": [{"name": "Timothée Chalamet"}],
                    "crew": [{"job": "Director", "name": "Denis Villeneuve"}],
                },
                "keywords": {"keywords": [{"name": "desert"}]},
            },
        )
        mock_get.side_effect = [search_resp, detail_resp]
        movies = service.search_movies_on_tmdb("Dune", max_results=1)
        self.assertEqual(len(movies), 1)
        self.assertEqual(movies[0]["titulo"], "Duna")
        self.assertEqual(movies[0]["pais"], "Estados Unidos")
        self.assertIn("Ciencia Ficción", movies[0]["generos"])


if __name__ == "__main__":
    unittest.main()
