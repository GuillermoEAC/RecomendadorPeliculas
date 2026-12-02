"""
Módulo de gestión del catálogo local de películas y persistencia de preferencias del usuario.
Maneja la carga/guardado de películas, filtros disponibles, "Me gusta", "No me gusta" y lista "Por ver".
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MOVIES_FILE = DATA_DIR / "peliculas.json"
PREFS_FILE = DATA_DIR / "preferencias_usuario.json"
POSTERS_CACHE_DIR = DATA_DIR / "cache_posters"


class MovieCatalog:
    """Gestiona el catálogo de películas y las preferencias persistentes del usuario."""

    def __init__(
        self,
        movies_path: Path = MOVIES_FILE,
        prefs_path: Path = PREFS_FILE,
    ) -> None:
        self.movies_path = Path(movies_path)
        self.prefs_path = Path(prefs_path)
        POSTERS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        self.movies: List[Dict[str, Any]] = []
        self._movies_by_id: Dict[int, Dict[str, Any]] = {}
        self.liked_ids: Set[int] = set()
        self.disliked_ids: Set[int] = set()
        self.watchlist_ids: Set[int] = set()
        self.tmdb_api_key: str = os.environ.get("TMDB_API_KEY", "").strip()

        self.load_movies()
        self.load_preferences()

    def load_movies(self) -> List[Dict[str, Any]]:
        """Carga las películas desde el archivo JSON local."""
        if not self.movies_path.exists():
            self.movies = []
            self._movies_by_id = {}
            return self.movies

        with open(self.movies_path, "r", encoding="utf-8") as f:
            self.movies = json.load(f)

        self._movies_by_id = {int(m["id"]): m for m in self.movies}
        return self.movies

    def save_movies(self) -> None:
        """Guarda el catálogo actual en el archivo JSON local."""
        self.movies_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.movies_path, "w", encoding="utf-8") as f:
            json.dump(self.movies, f, ensure_ascii=False, indent=2)

    def load_preferences(self) -> None:
        """Carga el historial de 'Me gusta', 'No me gusta', lista 'Por ver' y ajustes."""
        if not self.prefs_path.exists():
            self.save_preferences()
            return

        try:
            with open(self.prefs_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_likes = data.get("liked_ids", [])
            self.liked_ids = {
                int(mid) for mid in raw_likes if int(mid) in self._movies_by_id
            }
            raw_dislikes = data.get("disliked_ids", [])
            self.disliked_ids = {
                int(mid)
                for mid in raw_dislikes
                if int(mid) in self._movies_by_id and int(mid) not in self.liked_ids
            }
            raw_watchlist = data.get("watchlist_ids", [])
            self.watchlist_ids = {
                int(mid) for mid in raw_watchlist if int(mid) in self._movies_by_id
            }
            saved_key = str(data.get("tmdb_api_key", "")).strip()
            if saved_key and not self.tmdb_api_key:
                self.tmdb_api_key = saved_key
        except (json.JSONDecodeError, OSError, ValueError):
            self.liked_ids = set()
            self.disliked_ids = set()
            self.watchlist_ids = set()

    def save_preferences(self) -> None:
        """Guarda las preferencias del usuario en disco."""
        self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "liked_ids": sorted(self.liked_ids),
            "disliked_ids": sorted(self.disliked_ids),
            "watchlist_ids": sorted(self.watchlist_ids),
            "tmdb_api_key": self.tmdb_api_key,
        }
        with open(self.prefs_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def get_movie_by_id(self, movie_id: int) -> Optional[Dict[str, Any]]:
        """Obtiene una película por su ID."""
        return self._movies_by_id.get(int(movie_id))

    def is_liked(self, movie_id: int) -> bool:
        """Indica si el usuario marcó esta película con 'Me gusta'."""
        return int(movie_id) in self.liked_ids

    def toggle_like(self, movie_id: int) -> bool:
        """Alterna el estado 'Me gusta' de una película y persiste el cambio.
        Si se activa 'Me gusta', se remueve automáticamente de 'No me gusta'.
        """
        mid = int(movie_id)
        if mid in self.liked_ids:
            self.liked_ids.remove(mid)
            liked = False
        else:
            if mid in self._movies_by_id:
                self.liked_ids.add(mid)
                self.disliked_ids.discard(mid)
                liked = True
            else:
                liked = False
        self.save_preferences()
        return liked

    def clear_likes(self) -> None:
        """Limpia todas las películas marcadas con 'Me gusta'."""
        self.liked_ids.clear()
        self.save_preferences()

    def is_disliked(self, movie_id: int) -> bool:
        """Indica si el usuario marcó esta película con 'No me gusta'."""
        return int(movie_id) in self.disliked_ids

    def toggle_dislike(self, movie_id: int) -> bool:
        """Alterna el estado 'No me gusta' y lo mantiene mutuamente excluyente con 'Me gusta'."""
        mid = int(movie_id)
        if mid in self.disliked_ids:
            self.disliked_ids.remove(mid)
            disliked = False
        else:
            if mid in self._movies_by_id:
                self.disliked_ids.add(mid)
                self.liked_ids.discard(mid)
                disliked = True
            else:
                disliked = False
        self.save_preferences()
        return disliked

    def clear_dislikes(self) -> None:
        """Limpia todas las películas marcadas con 'No me gusta'."""
        self.disliked_ids.clear()
        self.save_preferences()

    def is_in_watchlist(self, movie_id: int) -> bool:
        """Indica si la película está en la lista 'Por ver'."""
        return int(movie_id) in self.watchlist_ids

    def toggle_watchlist(self, movie_id: int) -> bool:
        """Alterna la presencia de una película en la lista 'Por ver'."""
        mid = int(movie_id)
        if mid in self.watchlist_ids:
            self.watchlist_ids.remove(mid)
            added = False
        else:
            if mid in self._movies_by_id:
                self.watchlist_ids.add(mid)
                added = True
            else:
                added = False
        self.save_preferences()
        return added

    def get_watchlist_movies(self) -> List[Dict[str, Any]]:
        """Devuelve las películas guardadas en la lista 'Por ver'."""
        return [
            self._movies_by_id[mid]
            for mid in sorted(self.watchlist_ids)
            if mid in self._movies_by_id
        ]

    def get_liked_movies(self) -> List[Dict[str, Any]]:
        """Devuelve la lista de objetos de películas marcadas con 'Me gusta'."""
        return [
            self._movies_by_id[mid]
            for mid in sorted(self.liked_ids)
            if mid in self._movies_by_id
        ]

    def set_tmdb_api_key(self, api_key: str) -> None:
        """Actualiza y guarda la API Key de TMDB."""
        self.tmdb_api_key = api_key.strip()
        self.save_preferences()

    def get_all_genres(self) -> List[str]:
        """Devuelve la lista ordenada de todos los géneros únicos en el catálogo."""
        genres = {g.strip() for m in self.movies for g in m.get("generos", []) if g.strip()}
        return sorted(genres)

    def get_all_countries(self) -> List[str]:
        """Devuelve la lista ordenada de todos los países de origen únicos."""
        countries = {
            m.get("pais", "").strip()
            for m in self.movies
            if m.get("pais", "").strip()
        }
        return sorted(countries)

    def get_all_actors(self) -> List[str]:
        """Devuelve la lista ordenada de todos los actores registrados en el catálogo."""
        actors = {
            a.strip()
            for m in self.movies
            for a in m.get("actores", [])
            if a.strip()
        }
        return sorted(actors)

    def search_movies(
        self,
        text: str = "",
        genre: str = "",
        country: str = "",
        only_liked: bool = False,
        only_watchlist: bool = False,
    ) -> List[Dict[str, Any]]:
        """Busca películas en el catálogo aplicando filtros rápidos."""
        q = text.strip().lower()
        g_filter = genre.strip().lower()
        c_filter = country.strip().lower()

        results: List[Dict[str, Any]] = []
        for movie in self.movies:
            mid = int(movie["id"])
            if only_liked and mid not in self.liked_ids:
                continue
            if only_watchlist and mid not in self.watchlist_ids:
                continue

            if g_filter and g_filter not in ("todos", "cualquiera"):
                movie_genres = [g.lower() for g in movie.get("generos", [])]
                if g_filter not in movie_genres:
                    continue

            if c_filter and c_filter not in ("todos", "cualquiera"):
                if movie.get("pais", "").lower() != c_filter:
                    continue

            if q:
                haystack = " ".join(
                    [
                        movie.get("titulo", ""),
                        movie.get("titulo_original", ""),
                        movie.get("director", ""),
                        movie.get("pais", ""),
                        " ".join(movie.get("actores", [])),
                        " ".join(movie.get("generos", [])),
                    ]
                ).lower()
                if q not in haystack:
                    continue

            results.append(movie)

        return results

    def add_or_update_movie(self, movie_data: Dict[str, Any]) -> Dict[str, Any]:
        """Agrega una película nueva (por ejemplo desde TMDB) o actualiza si ya existe por título y año."""
        title_norm = movie_data.get("titulo", "").strip().lower()
        orig_norm = movie_data.get("titulo_original", "").strip().lower()
        year = int(movie_data.get("anio", 0) or 0)

        for existing in self.movies:
            same_title = (
                existing.get("titulo", "").strip().lower() == title_norm
                or (
                    orig_norm
                    and existing.get("titulo_original", "").strip().lower() == orig_norm
                )
            )
            if same_title and (not year or int(existing.get("anio", 0)) == year):
                existing.update(
                    {k: v for k, v in movie_data.items() if k != "id" and v}
                )
                self.save_movies()
                return existing

        next_id = max(self._movies_by_id.keys(), default=0) + 1
        new_movie = {"id": next_id, **movie_data}
        self.movies.append(new_movie)
        self._movies_by_id[next_id] = new_movie
        self.save_movies()
        return new_movie