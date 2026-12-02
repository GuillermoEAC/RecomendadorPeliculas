"""
Servicio opcional de integración con la API de TMDB (The Movie Database)
y generador local de pósters artísticos con Pillow cuando se trabaja sin conexión o sin API Key.
"""

from __future__ import annotations

import hashlib
import io
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image, ImageDraw, ImageFont

from .catalog import POSTERS_CACHE_DIR


TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w342"

# Mapeo de países ISO-3166-1 y nombres en inglés a español consistente con el catálogo
COUNTRY_MAP_ES: Dict[str, str] = {
    "US": "Estados Unidos",
    "MX": "México",
    "ES": "España",
    "KR": "Corea del Sur",
    "JP": "Japón",
    "FR": "Francia",
    "GB": "Reino Unido",
    "AR": "Argentina",
    "IT": "Italia",
    "DE": "Alemania",
    "BR": "Brasil",
    "CA": "Canadá",
    "CN": "China",
    "IN": "India",
    "AU": "Australia",
    "SE": "Suecia",
    "DK": "Dinamarca",
    "CO": "Colombia",
    "CL": "Chile",
}

# Homologación de géneros de TMDB (es-MX / es-ES) con los géneros del catálogo
GENRE_NORMALIZATION: Dict[str, str] = {
    "acción": "Acción",
    "action": "Acción",
    "aventura": "Aventura",
    "adventure": "Aventura",
    "animación": "Animación",
    "animation": "Animación",
    "comedia": "Comedia",
    "comedy": "Comedia",
    "crimen": "Crimen",
    "crime": "Crimen",
    "drama": "Drama",
    "fantasía": "Fantasía",
    "fantasy": "Fantasía",
    "terror": "Terror",
    "horror": "Terror",
    "misterio": "Misterio",
    "mystery": "Misterio",
    "romance": "Romance",
    "ciencia ficción": "Ciencia Ficción",
    "science fiction": "Ciencia Ficción",
    "suspense": "Suspenso",
    "suspenso": "Suspenso",
    "thriller": "Suspenso",
    "bélica": "Acción",
    "historia": "Drama",
    "familia": "Aventura",
}

GENRE_PALETTES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "Ciencia Ficción": ((15, 32, 67), (52, 17, 94)),
    "Acción": ((68, 18, 24), (24, 24, 38)),
    "Suspenso": ((20, 36, 48), (12, 14, 24)),
    "Drama": ((42, 27, 61), (20, 24, 42)),
    "Comedia": ((66, 45, 16), (34, 22, 44)),
    "Terror": ((45, 10, 18), (10, 10, 14)),
    "Romance": ((72, 22, 52), (28, 18, 46)),
    "Animación": ((18, 58, 72), (38, 24, 74)),
    "Fantasía": ((32, 22, 74), (14, 52, 58)),
    "Crimen": ((38, 30, 34), (15, 17, 24)),
    "Aventura": ((22, 54, 44), (24, 30, 58)),
}


class TMDBService:
    """Cliente opcional para enriquecer pósters e importar películas desde TMDB."""

    def __init__(self, api_key: str = "", cache_dir: Path = POSTERS_CACHE_DIR) -> None:
        self.api_key = api_key.strip()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: Dict[Tuple[int, int, int], Image.Image] = {}

    @staticmethod
    def _load_font(
        bold: bool = False, size: int = 24
    ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        """Carga fuentes TrueType disponibles en Windows, Linux o macOS con fallback seguro."""
        candidates = (
            [
                "segoeuib.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
            if bold
            else [
                "segoeui.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
        for path in candidates:
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    def set_api_key(self, api_key: str) -> None:
        """Actualiza la clave o token de TMDB y limpia caché de memoria para recargar pósters."""
        self.api_key = api_key.strip()
        self._memory_cache.clear()

    @property
    def is_configured(self) -> bool:
        """Indica si el usuario configuró una API Key de TMDB."""
        return bool(self.api_key)

    def _build_auth(self) -> Tuple[Dict[str, str], Dict[str, Any]]:
        """Soporta tanto API Key v3 (query param) como Read Access Token v4 (Bearer)."""
        headers = {"Accept": "application/json"}
        params: Dict[str, Any] = {}
        if self.api_key.startswith("eyJ") or len(self.api_key) > 45:
            headers["Authorization"] = f"Bearer {self.api_key}"
        else:
            params["api_key"] = self.api_key
        return headers, params

    def verify_api_key(self, test_key: Optional[str] = None) -> Tuple[bool, str]:
        """Verifica si una API Key / Token de TMDB es válida."""
        key = (test_key if test_key is not None else self.api_key).strip()
        if not key:
            return False, "No se ingresó ninguna API Key."

        old_key = self.api_key
        self.api_key = key
        try:
            headers, params = self._build_auth()
            resp = requests.get(
                f"{TMDB_BASE_URL}/configuration",
                headers=headers,
                params=params,
                timeout=6,
            )
            if resp.status_code == 200:
                return True, "Conexión exitosa con TMDB API."
            return False, f"TMDB rechazó la clave (código HTTP {resp.status_code})."
        except requests.RequestException as exc:
            return False, f"Error de red al conectar con TMDB: {exc}"
        finally:
            self.api_key = old_key

    def _cache_path_for(self, movie: Dict[str, Any]) -> Path:
        raw_key = f"{movie.get('id', 0)}_{movie.get('titulo_original') or movie.get('titulo', '')}_{movie.get('anio', '')}"
        digest = hashlib.md5(raw_key.encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"poster_{movie.get('id', 'x')}_{digest}.jpg"

    def get_poster_image(
        self,
        movie: Dict[str, Any],
        size: Tuple[int, int] = (140, 210),
        allow_network: bool = True,
    ) -> Image.Image:
        """
        Obtiene la imagen del póster de una película:
        1. Revisa caché en RAM y en disco (`data/cache_posters/`).
        2. Si hay API Key de TMDB y `allow_network=True`, descarga y guarda el póster real.
        3. Si no hay API Key o no hay internet, genera un póster artístico local con Pillow.
        """
        mid = int(movie.get("id", 0))
        mem_key = (mid, size[0], size[1])
        if mem_key in self._memory_cache:
            return self._memory_cache[mem_key]

        disk_path = self._cache_path_for(movie)
        if disk_path.exists():
            try:
                with Image.open(disk_path) as img:
                    resized = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
                self._memory_cache[mem_key] = resized
                return resized
            except OSError:
                pass

        if self.is_configured and allow_network:
            downloaded = self._download_poster_from_tmdb(movie, disk_path)
            if downloaded is not None:
                resized = downloaded.resize(size, Image.Resampling.LANCZOS)
                self._memory_cache[mem_key] = resized
                return resized

        generated = self.generate_stylized_poster(movie, size=size)
        if not self.is_configured:
            self._memory_cache[mem_key] = generated
        return generated

    def _download_poster_from_tmdb(
        self, movie: Dict[str, Any], save_path: Path
    ) -> Optional[Image.Image]:
        """Busca el póster oficial en TMDB y lo guarda en la caché local."""
        try:
            poster_path = movie.get("poster_path", "")
            headers, base_params = self._build_auth()

            if not poster_path:
                query = movie.get("titulo_original") or movie.get("titulo", "")
                if not query:
                    return None
                search_params = {
                    **base_params,
                    "query": query,
                    "language": "es-MX",
                }
                year = movie.get("anio")
                if year:
                    search_params["year"] = year

                resp = requests.get(
                    f"{TMDB_BASE_URL}/search/movie",
                    headers=headers,
                    params=search_params,
                    timeout=5,
                )
                if resp.status_code != 200:
                    return None
                results = resp.json().get("results", [])
                if not results and year:
                    # Reintentar sin año por diferencias de estreno internacional
                    search_params.pop("year", None)
                    resp = requests.get(
                        f"{TMDB_BASE_URL}/search/movie",
                        headers=headers,
                        params=search_params,
                        timeout=5,
                    )
                    results = resp.json().get("results", []) if resp.status_code == 200 else []

                if not results:
                    return None
                poster_path = results[0].get("poster_path") or ""

            if not poster_path:
                return None

            img_resp = requests.get(f"{TMDB_IMAGE_BASE}{poster_path}", timeout=6)
            if img_resp.status_code != 200:
                return None

            img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
            img.save(save_path, format="JPEG", quality=88)
            return img
        except (requests.RequestException, OSError, ValueError):
            return None

    def generate_stylized_poster(
        self, movie: Dict[str, Any], size: Tuple[int, int] = (140, 210)
    ) -> Image.Image:
        """Genera un póster elegante con gradiente, género, país y calificación usando Pillow."""
        w, h = size
        genres = movie.get("generos", [])
        primary_genre = genres[0] if genres else "Drama"
        c_top, c_bot = GENRE_PALETTES.get(primary_genre, ((28, 35, 58), (14, 18, 30)))

        img = Image.new("RGB", (w, h), c_bot)
        draw = ImageDraw.Draw(img)

        # Fondo en gradiente vertical suave
        for y in range(h):
            ratio = y / max(h - 1, 1)
            r = int(c_top[0] * (1 - ratio) + c_bot[0] * ratio)
            g = int(c_top[1] * (1 - ratio) + c_bot[1] * ratio)
            b = int(c_top[2] * (1 - ratio) + c_bot[2] * ratio)
            draw.line([(0, y), (w, y)], fill=(r, g, b))

        # Marco decorativo sutil
        draw.rectangle([5, 5, w - 6, h - 6], outline=(255, 255, 255, 45), width=1)

        font_title = self._load_font(bold=True, size=max(12, int(w * 0.095)))
        font_small = self._load_font(bold=False, size=max(10, int(w * 0.072)))
        font_badge = self._load_font(bold=True, size=max(10, int(w * 0.075)))

        # Etiqueta superior de género y puntuación
        rating = float(movie.get("puntuacion", 0) or 0)
        draw.rounded_rectangle(
            [10, 10, w - 10, 30], radius=6, fill=(10, 12, 20)
        )
        draw.text(
            (15, 13),
            f"{primary_genre[:12]}",
            fill=(180, 205, 255),
            font=font_small,
        )
        if rating > 0:
            draw.text(
                (w - 46, 13),
                f"★ {rating:.1f}",
                fill=(255, 209, 102),
                font=font_badge,
            )

        # Título centrado envuelto en varias líneas
        title = movie.get("titulo", "Película")
        max_chars = max(12, int(w / 8.5))
        wrapped = textwrap.wrap(title, width=max_chars)[:4]
        line_height = max(15, int(w * 0.115))
        total_text_h = len(wrapped) * line_height
        start_y = max(44, (h - total_text_h) // 2 - 6)

        for idx, line in enumerate(wrapped):
            bbox = draw.textbbox((0, 0), line, font=font_title)
            tw = bbox[2] - bbox[0]
            tx = max(10, (w - tw) // 2)
            ty = start_y + idx * line_height
            draw.text((tx + 1, ty + 1), line, fill=(0, 0, 0), font=font_title)
            draw.text((tx, ty), line, fill=(245, 247, 252), font=font_title)

        # Pie del póster con país y año
        country = movie.get("pais", "")
        year = movie.get("anio", "")
        footer = f"{country} · {year}" if country and year else f"{country}{year}"
        bbox_f = draw.textbbox((0, 0), footer[:22], font=font_small)
        fw = bbox_f[2] - bbox_f[0]
        draw.text(
            (max(10, (w - fw) // 2), h - 26),
            footer[:22],
            fill=(195, 202, 220),
            font=font_small,
        )

        return img

    def search_movies_on_tmdb(
        self, query: str, max_results: int = 6
    ) -> List[Dict[str, Any]]:
        """
        Busca películas en la API de TMDB y obtiene sus metadatos completos
        (géneros, actores, país de origen, director, sinopsis) listos para agregar al catálogo.
        """
        if not self.is_configured or not query.strip():
            return []

        headers, base_params = self._build_auth()
        resp = requests.get(
            f"{TMDB_BASE_URL}/search/movie",
            headers=headers,
            params={**base_params, "query": query.strip(), "language": "es-MX"},
            timeout=7,
        )
        resp.raise_for_status()
        raw_items = resp.json().get("results", [])[:max_results]

        enriched: List[Dict[str, Any]] = []
        for item in raw_items:
            tmdb_id = item.get("id")
            if not tmdb_id:
                continue
            try:
                detail_resp = requests.get(
                    f"{TMDB_BASE_URL}/movie/{tmdb_id}",
                    headers=headers,
                    params={
                        **base_params,
                        "language": "es-MX",
                        "append_to_response": "credits,keywords",
                    },
                    timeout=7,
                )
            except requests.RequestException:
                continue

            if detail_resp.status_code != 200:
                continue

            d = detail_resp.json()
            release_date = d.get("release_date") or ""
            year = int(release_date[:4]) if len(release_date) >= 4 and release_date[:4].isdigit() else 2024

            # Normalizar géneros
            genres_es: List[str] = []
            for g_obj in d.get("genres", []):
                g_name = g_obj.get("name", "").strip()
                mapped = GENRE_NORMALIZATION.get(g_name.lower(), g_name)
                if mapped and mapped not in genres_es:
                    genres_es.append(mapped)
            if not genres_es:
                genres_es = ["Drama"]

            # Extraer top 5 actores y director
            credits = d.get("credits", {})
            cast = [
                c.get("name", "").strip()
                for c in credits.get("cast", [])[:5]
                if c.get("name")
            ]
            directors = [
                c.get("name", "").strip()
                for c in credits.get("crew", [])
                if c.get("job") == "Director" and c.get("name")
            ]
            director = directors[0] if directors else "Desconocido"

            # País de origen principal
            origin_countries = d.get("origin_country") or []
            prod_countries = d.get("production_countries") or []
            iso_code = ""
            if origin_countries:
                iso_code = origin_countries[0]
            elif prod_countries:
                iso_code = prod_countries[0].get("iso_3166_1", "")
            pais = COUNTRY_MAP_ES.get(
                iso_code.upper(),
                prod_countries[0].get("name", "Estados Unidos")
                if prod_countries
                else "Estados Unidos",
            )

            kw_block = d.get("keywords", {})
            raw_kw = kw_block.get("keywords") or kw_block.get("results") or []
            kw_list = [
                k.get("name", "")
                for k in raw_kw[:8]
                if k.get("name")
            ]

            enriched.append(
                {
                    "titulo": d.get("title") or item.get("title") or "Sin título",
                    "titulo_original": d.get("original_title") or d.get("title") or "",
                    "anio": year,
                    "generos": genres_es,
                    "actores": cast,
                    "director": director,
                    "pais": pais,
                    "puntuacion": round(float(d.get("vote_average") or 7.0), 1),
                    "duracion_min": int(d.get("runtime") or 110),
                    "sinopsis": d.get("overview") or "Sin sinopsis disponible en TMDB.",
                    "keywords": kw_list,
                    "poster_path": d.get("poster_path") or "",
                }
            )

        return enriched