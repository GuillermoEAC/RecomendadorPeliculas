"""
Interfaz Gráfica de Escritorio (CustomTkinter) para el Sistema Recomendador de Películas.
Permite seleccionar género, actor, país de origen, gestionar el historial de películas
marcadas con "Me gusta" e interactuar opcionalmente con la API de TMDB.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox
from typing import Any, Callable, Dict, List, Optional

import customtkinter as ctk

from ..catalog import MovieCatalog
from ..recommender import MovieRecommender, RecommendationResult
from ..tmdb_service import TMDBService


# Configuración global de apariencia
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Paleta visual estilo plataforma de streaming moderna
BG_MAIN = "#0f111a"
BG_SIDEBAR = "#161925"
BG_CARD = "#1c2030"
BG_CARD_HOVER = "#23283c"
BG_REASON = "#141824"
ACCENT_PRIMARY = "#3b82f6"
ACCENT_HOVER = "#2563eb"
LIKE_ACTIVE = "#e11d48"
LIKE_HOVER = "#be123c"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
BADGE_HIGH = "#10b981"
BADGE_MID = "#f59e0b"


class MovieRecommenderApp(ctk.CTk):
    """Ventana principal de escritorio del Recomendador Inteligente de Películas."""

    def __init__(self) -> None:
        super().__init__(fg_color=BG_MAIN)

        self.title("CineIA · Recomendador de Películas con Machine Learning")
        self.geometry("1260x800")
        self.minsize(1040, 680)

        # Inicializar capas de datos, ML y TMDB
        self.catalog = MovieCatalog()
        self.recommender = MovieRecommender(self.catalog.movies)
        self.tmdb = TMDBService(api_key=self.catalog.tmdb_api_key)

        # Mantener referencias a CTkImage para evitar recolección de basura en Tkinter
        self._image_refs: Dict[str, List[ctk.CTkImage]] = {
            "recs": [],
            "catalog": [],
            "favs": [],
            "modal": [],
        }
        self._search_after_id: Optional[str] = None

        # Variables de control en el panel lateral
        genres = self.catalog.get_all_genres()
        default_genre = "Ciencia Ficción" if "Ciencia Ficción" in genres else (genres[0] if genres else "Todos")
        self.var_genre = ctk.StringVar(value=default_genre)
        self.var_actor = ctk.StringVar(value="Cualquiera")
        self.var_country = ctk.StringVar(value="Cualquiera")
        self.var_strict_genre = ctk.BooleanVar(value=True)
        self.var_exclude_liked = ctk.BooleanVar(value=True)
        self.var_strict_filters = ctk.BooleanVar(value=False)
        self.var_top_n = ctk.StringVar(value="8")

        # Variables del explorador de catálogo
        self.var_search_text = ctk.StringVar(value="")
        self.var_catalog_genre = ctk.StringVar(value="Todos")

        self._build_layout()
        self.refresh_recommendations()
        self.refresh_catalog_view()
        self.refresh_favorites_view()

    # ------------------------------------------------------------------
    # Construcción de la Interfaz
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_sidebar()
        self._build_main_tabs()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color=BG_SIDEBAR, corner_radius=0, height=68)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.grid(row=0, column=0, padx=22, pady=12, sticky="w")

        ctk.CTkLabel(
            title_box,
            text="🎬 CineIA · Sistema Recomendador de Películas",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_box,
            text="Machine Learning · Filtrado Basado en Contenido (TF-IDF + Similitud del Coseno)",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).pack(anchor="w")

        actions_box = ctk.CTkFrame(header, fg_color="transparent")
        actions_box.grid(row=0, column=1, padx=20, pady=12, sticky="e")

        self.btn_likes_badge = ctk.CTkButton(
            actions_box,
            text=self._likes_badge_text(),
            fg_color="#281a2d",
            hover_color="#3b2142",
            border_width=1,
            border_color=LIKE_ACTIVE,
            text_color="#fda4af",
            width=165,
            height=36,
            command=lambda: self.tabview.set("❤️ Mis Favoritas"),
        )
        self.btn_likes_badge.pack(side="left", padx=(0, 10))

        self.btn_tmdb = ctk.CTkButton(
            actions_box,
            text=self._tmdb_button_text(),
            fg_color="#1e293b",
            hover_color="#334155",
            border_width=1,
            border_color="#475569",
            width=185,
            height=36,
            command=self._open_tmdb_dialog,
        )
        self.btn_tmdb.pack(side="left")

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(self, fg_color=BG_SIDEBAR, width=310, corner_radius=12)
        sidebar.grid(row=1, column=0, padx=(16, 8), pady=14, sticky="nsew")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="🎯 Tus Preferencias",
            font=ctk.CTkFont(size=17, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", padx=18, pady=(16, 4))

        ctk.CTkLabel(
            sidebar,
            text="Elige un género y personaliza tu búsqueda\npor actor, país o películas que te gustaron.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        # 1. Género
        ctk.CTkLabel(
            sidebar,
            text="1. Género de la película:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", padx=18, pady=(4, 4))

        self.cmb_genre = ctk.CTkOptionMenu(
            sidebar,
            variable=self.var_genre,
            values=self.catalog.get_all_genres() + ["Todos"],
            fg_color="#252b3d",
            button_color=ACCENT_PRIMARY,
            button_hover_color=ACCENT_HOVER,
            height=34,
            command=lambda _: self.refresh_recommendations(),
        )
        self.cmb_genre.pack(fill="x", padx=18, pady=(0, 12))

        # 2. Actor (ComboBox editable para elegir de la lista o escribir cualquier nombre)
        ctk.CTkLabel(
            sidebar,
            text="2. Actor o actriz preferido (opcional):",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", padx=18, pady=(2, 4))

        self.cmb_actor = ctk.CTkComboBox(
            sidebar,
            variable=self.var_actor,
            values=["Cualquiera"] + self.catalog.get_all_actors(),
            fg_color="#252b3d",
            border_color="#334155",
            button_color="#334155",
            button_hover_color="#475569",
            height=34,
            command=lambda _: self.refresh_recommendations(),
        )
        self.cmb_actor.pack(fill="x", padx=18, pady=(0, 12))
        self.cmb_actor.bind("<Return>", lambda _: self.refresh_recommendations())

        # 3. País de origen
        ctk.CTkLabel(
            sidebar,
            text="3. País de origen (opcional):",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", padx=18, pady=(2, 4))

        self.cmb_country = ctk.CTkOptionMenu(
            sidebar,
            variable=self.var_country,
            values=["Cualquiera"] + self.catalog.get_all_countries(),
            fg_color="#252b3d",
            button_color="#334155",
            button_hover_color="#475569",
            height=34,
            command=lambda _: self.refresh_recommendations(),
        )
        self.cmb_country.pack(fill="x", padx=18, pady=(0, 14))

        # 4. Ajustes del motor ML
        opts_frame = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=10)
        opts_frame.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkSwitch(
            opts_frame,
            text="Solo del género seleccionado",
            variable=self.var_strict_genre,
            progress_color=ACCENT_PRIMARY,
            font=ctk.CTkFont(size=12),
            command=self.refresh_recommendations,
        ).pack(anchor="w", padx=12, pady=(10, 6))

        ctk.CTkSwitch(
            opts_frame,
            text="Exigir actor/país exactos (estricto)",
            variable=self.var_strict_filters,
            progress_color=ACCENT_PRIMARY,
            font=ctk.CTkFont(size=12),
            command=self.refresh_recommendations,
        ).pack(anchor="w", padx=12, pady=(2, 6))

        ctk.CTkSwitch(
            opts_frame,
            text="Ocultar ya marcadas con Me gusta",
            variable=self.var_exclude_liked,
            progress_color=ACCENT_PRIMARY,
            font=ctk.CTkFont(size=12),
            command=self.refresh_recommendations,
        ).pack(anchor="w", padx=12, pady=(2, 8))

        topn_row = ctk.CTkFrame(opts_frame, fg_color="transparent")
        topn_row.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkLabel(
            topn_row,
            text="Resultados a mostrar:",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).pack(side="left")
        ctk.CTkOptionMenu(
            topn_row,
            variable=self.var_top_n,
            values=["5", "8", "12", "16"],
            width=72,
            height=28,
            fg_color="#252b3d",
            command=lambda _: self.refresh_recommendations(),
        ).pack(side="right")

        # Botones de acción
        ctk.CTkButton(
            sidebar,
            text="✨ Recomendar Películas",
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            height=42,
            command=self._on_click_recommend,
        ).pack(fill="x", padx=18, pady=(2, 8))

        ctk.CTkButton(
            sidebar,
            text="🔄 Restablecer Filtros",
            font=ctk.CTkFont(size=12),
            fg_color="#252b3d",
            hover_color="#334155",
            height=32,
            command=self._reset_filters,
        ).pack(fill="x", padx=18, pady=(0, 14))

        # Tarjeta de estado técnico del modelo TF-IDF
        stats_card = ctk.CTkFrame(sidebar, fg_color=BG_REASON, corner_radius=10)
        stats_card.pack(fill="x", side="bottom", padx=16, pady=14)

        ctk.CTkLabel(
            stats_card,
            text="🧠 Estado del Motor IA",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#93c5fd",
        ).pack(anchor="w", padx=12, pady=(8, 2))

        self.lbl_model_stats = ctk.CTkLabel(
            stats_card,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
            justify="left",
        )
        self.lbl_model_stats.pack(anchor="w", padx=12, pady=(0, 8))
        self._update_model_stats_label()

    def _build_main_tabs(self) -> None:
        self.tabview = ctk.CTkTabview(
            self,
            fg_color=BG_SIDEBAR,
            segmented_button_fg_color="#0f111a",
            segmented_button_selected_color=ACCENT_PRIMARY,
            segmented_button_selected_hover_color=ACCENT_HOVER,
            corner_radius=12,
        )
        self.tabview.grid(row=1, column=1, padx=(8, 16), pady=14, sticky="nsew")

        tab_rec = self.tabview.add("🎯 Recomendaciones")
        tab_cat = self.tabview.add("📚 Catálogo Completo")
        tab_fav = self.tabview.add("❤️ Mis Favoritas")

        # --- Pestaña 1: Recomendaciones ---
        tab_rec.grid_columnconfigure(0, weight=1)
        tab_rec.grid_rowconfigure(1, weight=1)

        self.lbl_rec_summary = ctk.CTkLabel(
            tab_rec,
            text="",
            font=ctk.CTkFont(size=13),
            text_color="#cbd5e1",
            anchor="w",
            justify="left",
        )
        self.lbl_rec_summary.grid(row=0, column=0, padx=14, pady=(6, 8), sticky="ew")

        self.scroll_recs = ctk.CTkScrollableFrame(
            tab_rec, fg_color=BG_MAIN, corner_radius=10
        )
        self.scroll_recs.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.scroll_recs.grid_columnconfigure(0, weight=1)

        # --- Pestaña 2: Catálogo Completo (para explorar y marcar "Me gusta") ---
        tab_cat.grid_columnconfigure(0, weight=1)
        tab_cat.grid_rowconfigure(1, weight=1)

        filter_bar = ctk.CTkFrame(tab_cat, fg_color=BG_CARD, corner_radius=10)
        filter_bar.grid(row=0, column=0, padx=8, pady=(6, 8), sticky="ew")

        ctk.CTkLabel(
            filter_bar,
            text="🔎 Buscar por título, actor o país:",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left", padx=(14, 8), pady=10)

        entry_search = ctk.CTkEntry(
            filter_bar,
            textvariable=self.var_search_text,
            placeholder_text="Ej. DiCaprio, México, Parásitos, Corea...",
            width=260,
            height=32,
        )
        entry_search.pack(side="left", padx=(0, 10), pady=10)
        entry_search.bind("<KeyRelease>", self._on_catalog_search_key)

        ctk.CTkLabel(
            filter_bar,
            text="Género:",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).pack(side="left", padx=(6, 6))

        self.cmb_cat_genre = ctk.CTkOptionMenu(
            filter_bar,
            variable=self.var_catalog_genre,
            values=["Todos"] + self.catalog.get_all_genres(),
            width=155,
            height=32,
            fg_color="#252b3d",
            command=lambda _: self.refresh_catalog_view(),
        )
        self.cmb_cat_genre.pack(side="left", padx=(0, 10), pady=10)

        ctk.CTkLabel(
            filter_bar,
            text="💡 Marca películas con «Me gusta» para entrenar tu perfil",
            font=ctk.CTkFont(size=11),
            text_color="#93c5fd",
        ).pack(side="right", padx=14)

        self.scroll_catalog = ctk.CTkScrollableFrame(
            tab_cat, fg_color=BG_MAIN, corner_radius=10
        )
        self.scroll_catalog.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.scroll_catalog.grid_columnconfigure(0, weight=1)

        # --- Pestaña 3: Mis Favoritas ("Me gusta") ---
        tab_fav.grid_columnconfigure(0, weight=1)
        tab_fav.grid_rowconfigure(1, weight=1)

        fav_top = ctk.CTkFrame(tab_fav, fg_color=BG_CARD, corner_radius=10)
        fav_top.grid(row=0, column=0, padx=8, pady=(6, 8), sticky="ew")

        self.lbl_fav_profile = ctk.CTkLabel(
            fav_top,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1",
            justify="left",
        )
        self.lbl_fav_profile.pack(side="left", padx=14, pady=10)

        ctk.CTkButton(
            fav_top,
            text="🗑️ Limpiar mis Me gusta",
            fg_color="#3f1d28",
            hover_color="#5c2335",
            text_color="#fda4af",
            width=160,
            height=32,
            command=self._confirm_clear_likes,
        ).pack(side="right", padx=12, pady=10)

        ctk.CTkButton(
            fav_top,
            text="✨ Ver recomendaciones",
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            width=165,
            height=32,
            command=self._on_click_recommend,
        ).pack(side="right", padx=(0, 8), pady=10)

        self.scroll_favs = ctk.CTkScrollableFrame(
            tab_fav, fg_color=BG_MAIN, corner_radius=10
        )
        self.scroll_favs.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.scroll_favs.grid_columnconfigure(0, weight=1)

    # ------------------------------------------------------------------
    # Lógica de Actualización y Recomendaciones
    # ------------------------------------------------------------------
    def _likes_badge_text(self) -> str:
        count = len(self.catalog.liked_ids)
        return f"❤️ Mis Me gusta: {count}"

    def _tmdb_button_text(self) -> str:
        if self.tmdb.is_configured:
            return "🟢 TMDB Conectado"
        return "🌐 Conectar API TMDB"

    def _update_model_stats_label(self) -> None:
        n_movies = len(self.catalog.movies)
        vocab = self.recommender.get_vocabulary_size()
        n_likes = len(self.catalog.liked_ids)
        self.lbl_model_stats.configure(
            text=(
                f"• Catálogo activo: {n_movies} películas\n"
                f"• Vocabulario TF-IDF: {vocab} términos\n"
                f"• Películas en tu historial: {n_likes}"
            )
        )

    def _on_click_recommend(self) -> None:
        self.tabview.set("🎯 Recomendaciones")
        self.refresh_recommendations()

    def _reset_filters(self) -> None:
        genres = self.catalog.get_all_genres()
        self.var_genre.set("Ciencia Ficción" if "Ciencia Ficción" in genres else (genres[0] if genres else "Todos"))
        self.var_actor.set("Cualquiera")
        self.var_country.set("Cualquiera")
        self.var_strict_genre.set(True)
        self.var_strict_filters.set(False)
        self.var_exclude_liked.set(True)
        self.refresh_recommendations()

    def _on_catalog_search_key(self, _event=None) -> None:
        if self._search_after_id is not None:
            self.after_cancel(self._search_after_id)
        self._search_after_id = self.after(250, self.refresh_catalog_view)

    def _handle_toggle_like(self, movie_id: int) -> None:
        self.catalog.toggle_like(movie_id)
        self.btn_likes_badge.configure(text=self._likes_badge_text())
        self._update_model_stats_label()
        self.refresh_recommendations()
        self.refresh_catalog_view()
        self.refresh_favorites_view()

    def _handle_toggle_dislike(self, movie_id: int) -> None:
        self.catalog.toggle_dislike(movie_id)
        self.btn_likes_badge.configure(text=self._likes_badge_text())
        self._update_model_stats_label()
        self.refresh_recommendations()
        self.refresh_catalog_view()
        self.refresh_favorites_view()

    def _confirm_clear_likes(self) -> None:
        if not self.catalog.liked_ids:
            return
        if messagebox.askyesno(
            "Limpiar historial",
            "¿Deseas borrar todas las películas marcadas con 'Me gusta'?",
            parent=self,
        ):
            self.catalog.clear_likes()
            self.btn_likes_badge.configure(text=self._likes_badge_text())
            self._update_model_stats_label()
            self.refresh_recommendations()
            self.refresh_catalog_view()
            self.refresh_favorites_view()

    def refresh_recommendations(self) -> None:
        """Ejecuta el motor TF-IDF + Similitud del Coseno y renderiza las tarjetas."""
        self._image_refs["recs"].clear()
        for child in self.scroll_recs.winfo_children():
            child.destroy()

        genre = self.var_genre.get().strip()
        actor = self.cmb_actor.get().strip()
        country = self.var_country.get().strip()
        top_n = int(self.var_top_n.get() or 8)
        strict_genre = bool(self.var_strict_genre.get())
        strict_filters = bool(self.var_strict_filters.get())
        exclude_liked = bool(self.var_exclude_liked.get())

        results = self.recommender.recommend(
            genre=genre,
            actor=actor,
            country=country,
            liked_ids=self.catalog.liked_ids,
            disliked_ids=self.catalog.disliked_ids,
            top_n=top_n,
            strict_genre=strict_genre,
            strict_filters=strict_filters,
            exclude_liked=exclude_liked,
        )

        # Resumen explicativo superior
        parts = [f"Género: {genre}"]
        if actor and actor.lower() != "cualquiera":
            parts.append(f"Actor preferido: {actor}")
        if country and country.lower() != "cualquiera":
            parts.append(f"País: {country}")
        n_likes = len(self.catalog.liked_ids)
        if n_likes > 0:
            parts.append(f"Historial activo: {n_likes} película(s) con 'Me gusta'")
        else:
            parts.append("Sin historial aún (marca películas con ❤️ para personalizar más)")

        self.lbl_rec_summary.configure(text="  |  ".join(parts))

        if not results:
            empty = ctk.CTkFrame(self.scroll_recs, fg_color=BG_CARD, corner_radius=12)
            empty.grid(row=0, column=0, padx=12, pady=24, sticky="ew")
            ctk.CTkLabel(
                empty,
                text=(
                    "No quedaron películas disponibles con esa combinación exacta "
                    "(puede que ya hayas marcado todas las de ese género como 'Me gusta').\n"
                    "Prueba desactivar «Ocultar ya marcadas con Me gusta» o cambiar de género."
                ),
                font=ctk.CTkFont(size=13),
                text_color=TEXT_MUTED,
                justify="center",
            ).pack(padx=24, pady=28)
            return

        for rank, rec in enumerate(results, start=1):
            card = self._create_recommendation_card(self.scroll_recs, rank, rec)
            card.grid(row=rank - 1, column=0, padx=8, pady=7, sticky="ew")

    def refresh_catalog_view(self) -> None:
        """Renderiza el explorador del catálogo completo filtrado por búsqueda."""
        self._image_refs["catalog"].clear()
        for child in self.scroll_catalog.winfo_children():
            child.destroy()

        movies = self.catalog.search_movies(
            text=self.var_search_text.get(),
            genre=self.var_catalog_genre.get(),
        )

        if not movies:
            ctk.CTkLabel(
                self.scroll_catalog,
                text="No se encontraron películas que coincidan con tu búsqueda.",
                font=ctk.CTkFont(size=13),
                text_color=TEXT_MUTED,
            ).grid(row=0, column=0, pady=30)
            return

        for idx, movie in enumerate(movies):
            row_card = self._create_compact_movie_card(self.scroll_catalog, movie)
            row_card.grid(row=idx, column=0, padx=8, pady=5, sticky="ew")

    def refresh_favorites_view(self) -> None:
        """Renderiza las películas marcadas con 'Me gusta' y el resumen de gustos aprendidos."""
        self._image_refs["favs"].clear()
        for child in self.scroll_favs.winfo_children():
            child.destroy()

        liked_movies = self.catalog.get_liked_movies()
        if not liked_movies:
            self.lbl_fav_profile.configure(
                text="Aún no has marcado películas con 'Me gusta'. Explora el catálogo o las recomendaciones y pulsa «🤍 Me gusta»."
            )
            ctk.CTkLabel(
                self.scroll_favs,
                text="❤️ Tus películas favoritas aparecerán aquí y entrenarán automáticamente tu vector de preferencias.",
                font=ctk.CTkFont(size=13),
                text_color=TEXT_MUTED,
            ).grid(row=0, column=0, pady=36)
            return

        # Analizar patrones frecuentes en el historial del usuario
        genre_counts: Dict[str, int] = {}
        country_counts: Dict[str, int] = {}
        actor_counts: Dict[str, int] = {}
        for m in liked_movies:
            for g in m.get("generos", []):
                genre_counts[g] = genre_counts.get(g, 0) + 1
            if m.get("pais"):
                c = m["pais"]
                country_counts[c] = country_counts.get(c, 0) + 1
            for a in m.get("actores", []):
                actor_counts[a] = actor_counts.get(a, 0) + 1

        top_genres = ", ".join(
            k for k, _ in sorted(genre_counts.items(), key=lambda x: -x[1])[:3]
        )
        top_countries = ", ".join(
            k for k, _ in sorted(country_counts.items(), key=lambda x: -x[1])[:2]
        )
        top_actors = ", ".join(
            k for k, _ in sorted(actor_counts.items(), key=lambda x: -x[1])[:2]
        )

        self.lbl_fav_profile.configure(
            text=(
                f"Perfil aprendido ({len(liked_movies)} películas)  ·  "
                f"Géneros frecuentes: {top_genres}  ·  "
                f"Países afines: {top_countries}  ·  Actores: {top_actors}"
            )
        )

        for idx, movie in enumerate(liked_movies):
            row_card = self._create_compact_movie_card(self.scroll_favs, movie)
            row_card.grid(row=idx, column=0, padx=8, pady=5, sticky="ew")

    # ------------------------------------------------------------------
    # Componentes Visuales (Tarjetas y Pósters Asíncronos)
    # ------------------------------------------------------------------
    def _attach_poster(
        self,
        label: ctk.CTkLabel,
        movie: Dict[str, Any],
        size: tuple[int, int],
        bucket: str = "recs",
    ) -> None:
        """Asigna póster inmediato desde caché/Pillow y descarga de TMDB en segundo plano si aplica."""
        pil_img = self.tmdb.get_poster_image(movie, size=size, allow_network=False)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=size)
        self._image_refs.setdefault(bucket, []).append(ctk_img)
        label.configure(image=ctk_img, text="")

        if self.tmdb.is_configured and not self.tmdb._cache_path_for(movie).exists():
            def _worker() -> None:
                fetched = self.tmdb.get_poster_image(movie, size=size, allow_network=True)
                def _apply() -> None:
                    if label.winfo_exists():
                        new_ctk = ctk.CTkImage(light_image=fetched, dark_image=fetched, size=size)
                        self._image_refs.setdefault(bucket, []).append(new_ctk)
                        label.configure(image=new_ctk)
                self.after(0, _apply)

            threading.Thread(target=_worker, daemon=True).start()

    def _create_recommendation_card(
        self, parent: ctk.CTkFrame, rank: int, rec: RecommendationResult
    ) -> ctk.CTkFrame:
        movie = rec.movie
        mid = int(movie["id"])
        liked = self.catalog.is_liked(mid)

        card = ctk.CTkFrame(
            parent,
            fg_color=BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color="#2a3147",
        )
        card.grid_columnconfigure(1, weight=1)

        # Póster izquierdo
        lbl_poster = ctk.CTkLabel(card, text="", width=106, height=158)
        lbl_poster.grid(row=0, column=0, rowspan=4, padx=(14, 14), pady=14, sticky="n")
        self._attach_poster(lbl_poster, movie, size=(106, 158))

        # Encabezado de tarjeta: Ranking + Título + Badges
        top_row = ctk.CTkFrame(card, fg_color="transparent")
        top_row.grid(row=0, column=1, padx=(0, 14), pady=(12, 2), sticky="ew")
        top_row.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            top_row,
            text=f"#{rank}  {movie.get('titulo')} ({movie.get('anio')})",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        pct = rec.percentage
        badge_color = BADGE_HIGH if pct >= 72 else BADGE_MID
        badges_frame = ctk.CTkFrame(top_row, fg_color="transparent")
        badges_frame.grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            badges_frame,
            text=f" {pct}% Compatible ",
            fg_color=badge_color,
            text_color="#081018",
            corner_radius=6,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left", padx=(0, 8), ipadx=4, ipady=2)

        ctk.CTkLabel(
            badges_frame,
            text=f"★ {movie.get('puntuacion', 0):.1f}  ·  🌎 {movie.get('pais')}",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#fbbf24",
        ).pack(side="left")

        # Metadatos de géneros y actores
        genres_str = ", ".join(movie.get("generos", []))
        actors_str = ", ".join(movie.get("actores", [])[:4])
        ctk.CTkLabel(
            card,
            text=f"🎭 Géneros: {genres_str}    |    🎬 Reparto: {actors_str}",
            font=ctk.CTkFont(size=12),
            text_color="#93c5fd",
            anchor="w",
            justify="left",
            wraplength=700,
        ).grid(row=1, column=1, padx=(0, 14), pady=(2, 4), sticky="ew")

        # Sinopsis
        ctk.CTkLabel(
            card,
            text=movie.get("sinopsis", ""),
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1",
            anchor="w",
            justify="left",
            wraplength=710,
        ).grid(row=2, column=1, padx=(0, 14), pady=(0, 6), sticky="ew")

        # Pie con caja explicativa de IA + botones de acción
        bottom_row = ctk.CTkFrame(card, fg_color="transparent")
        bottom_row.grid(row=3, column=1, padx=(0, 14), pady=(2, 12), sticky="ew")
        bottom_row.grid_columnconfigure(0, weight=1)

        reason_box = ctk.CTkFrame(bottom_row, fg_color=BG_REASON, corner_radius=8)
        reason_box.grid(row=0, column=0, padx=(0, 12), sticky="ew")

        reasons_joined = "  •  ".join(rec.reasons[:4])
        metrics_line = (
            f"Similitud Coseno → Filtros: {rec.cosine_query:.2f}  |  "
            f"Historial Me gusta: {rec.cosine_likes:.2f}"
        )
        ctk.CTkLabel(
            reason_box,
            text=f"🧠 Por qué se recomienda: {reasons_joined}\n📐 {metrics_line}",
            font=ctk.CTkFont(size=11),
            text_color="#a5f3fc",
            anchor="w",
            justify="left",
            wraplength=510,
        ).pack(anchor="w", padx=10, pady=6)

        btns = ctk.CTkFrame(bottom_row, fg_color="transparent")
        btns.grid(row=0, column=1, sticky="e")

        ctk.CTkButton(
            btns,
            text="❤️ Te gustó" if liked else "🤍 Me gusta",
            fg_color=LIKE_ACTIVE if liked else "#283044",
            hover_color=LIKE_HOVER if liked else "#374151",
            width=112,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda m_id=mid: self._handle_toggle_like(m_id),
        ).pack(side="left", padx=(0, 6))

        disliked = self.catalog.is_disliked(mid)
        ctk.CTkButton(
            btns,
            text="👎" if not disliked else "👎 Rechazada",
            fg_color="#7f1d1d" if disliked else "#283044",
            hover_color="#991b1b" if disliked else "#374151",
            width=40 if not disliked else 104,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda m_id=mid: self._handle_toggle_dislike(m_id),
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            btns,
            text="🔍 Detalles",
            fg_color="#252b3d",
            hover_color="#334155",
            width=96,
            height=34,
            font=ctk.CTkFont(size=12),
            command=lambda m=movie: self._open_movie_details(m),
        ).pack(side="left")

        return card

    def _create_compact_movie_card(
        self, parent: ctk.CTkFrame, movie: Dict[str, Any]
    ) -> ctk.CTkFrame:
        mid = int(movie["id"])
        liked = self.catalog.is_liked(mid)

        card = ctk.CTkFrame(
            parent,
            fg_color=BG_CARD,
            corner_radius=10,
            border_width=1,
            border_color="#262c40",
        )
        card.grid_columnconfigure(1, weight=1)

        lbl_poster = ctk.CTkLabel(card, text="", width=60, height=90)
        lbl_poster.grid(row=0, column=0, rowspan=2, padx=(12, 12), pady=8)
        bucket = "favs" if parent is self.scroll_favs else "catalog"
        self._attach_poster(lbl_poster, movie, size=(60, 90), bucket=bucket)

        info_top = (
            f"{movie.get('titulo')} ({movie.get('anio')})   ·   "
            f"★ {movie.get('puntuacion', 0):.1f}   ·   🌎 {movie.get('pais')}"
        )
        ctk.CTkLabel(
            card,
            text=info_top,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=1, pady=(10, 2), sticky="ew")

        sub_info = (
            f"Géneros: {', '.join(movie.get('generos', []))}   |   "
            f"Actores: {', '.join(movie.get('actores', [])[:4])}"
        )
        ctk.CTkLabel(
            card,
            text=sub_info,
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
            anchor="w",
            wraplength=580,
        ).grid(row=1, column=1, pady=(0, 10), sticky="ew")

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.grid(row=0, column=2, rowspan=2, padx=12, pady=10, sticky="e")

        ctk.CTkButton(
            btns,
            text="❤️ Te gustó" if liked else "🤍 Me gusta",
            fg_color=LIKE_ACTIVE if liked else "#283044",
            hover_color=LIKE_HOVER if liked else "#374151",
            width=114,
            height=32,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda m_id=mid: self._handle_toggle_like(m_id),
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            btns,
            text="🔍 Ficha",
            fg_color="#252b3d",
            hover_color="#334155",
            width=84,
            height=32,
            command=lambda m=movie: self._open_movie_details(m),
        ).pack(side="left")

        return card

    # ------------------------------------------------------------------
    # Ventanas Emergentes: Ficha Técnica y Configuración TMDB
    # ------------------------------------------------------------------
    def _open_movie_details(self, movie: Dict[str, Any]) -> None:
        win = ctk.CTkToplevel(self)
        win.title(f"Ficha Técnica · {movie.get('titulo')}")
        win.geometry("680x500")
        win.configure(fg_color=BG_MAIN)
        win.transient(self)
        win.grab_set()

        body = ctk.CTkFrame(win, fg_color=BG_CARD, corner_radius=12)
        body.pack(fill="both", expand=True, padx=16, pady=16)
        body.grid_columnconfigure(1, weight=1)

        lbl_poster = ctk.CTkLabel(body, text="", width=165, height=248)
        lbl_poster.grid(row=0, column=0, rowspan=5, padx=18, pady=18, sticky="n")
        self._image_refs["modal"].clear()
        self._attach_poster(lbl_poster, movie, size=(165, 248), bucket="modal")

        ctk.CTkLabel(
            body,
            text=f"{movie.get('titulo')} ({movie.get('anio')})",
            font=ctk.CTkFont(size=19, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
            wraplength=430,
            justify="left",
        ).grid(row=0, column=1, padx=(0, 18), pady=(18, 4), sticky="ew")

        meta_text = (
            f"Título original: {movie.get('titulo_original', movie.get('titulo'))}\n"
            f"País de origen: {movie.get('pais')}  |  Duración: {movie.get('duracion_min', 120)} min  |  ★ {movie.get('puntuacion', 0):.1f}\n"
            f"Director: {movie.get('director', 'N/D')}\n"
            f"Géneros: {', '.join(movie.get('generos', []))}\n"
            f"Actores: {', '.join(movie.get('actores', []))}"
        )
        ctk.CTkLabel(
            body,
            text=meta_text,
            font=ctk.CTkFont(size=12),
            text_color="#93c5fd",
            anchor="w",
            justify="left",
            wraplength=430,
        ).grid(row=1, column=1, padx=(0, 18), pady=4, sticky="ew")

        ctk.CTkLabel(
            body,
            text=movie.get("sinopsis", ""),
            font=ctk.CTkFont(size=13),
            text_color=TEXT_PRIMARY,
            anchor="w",
            justify="left",
            wraplength=430,
        ).grid(row=2, column=1, padx=(0, 18), pady=8, sticky="ew")

        # Mostrar las 3 películas más similares según la matriz coseno ítem-a-ítem
        sim_text = self._get_similar_movies_text(int(movie["id"]))
        ctk.CTkLabel(
            body,
            text=sim_text,
            font=ctk.CTkFont(size=12),
            text_color="#a5f3fc",
            fg_color=BG_REASON,
            corner_radius=8,
            anchor="w",
            justify="left",
            wraplength=415,
        ).grid(row=3, column=1, padx=(0, 18), pady=8, ipadx=10, ipady=8, sticky="ew")

        mid = int(movie["id"])
        btn_row = ctk.CTkFrame(body, fg_color="transparent")
        btn_row.grid(row=4, column=1, padx=(0, 18), pady=(6, 16), sticky="w")

        def _toggle_in_modal() -> None:
            self._handle_toggle_like(mid)
            now_liked = self.catalog.is_liked(mid)
            btn_modal_like.configure(
                text="❤️ Marcada con Me gusta" if now_liked else "🤍 Marcar con Me gusta",
                fg_color=LIKE_ACTIVE if now_liked else ACCENT_PRIMARY,
            )

        liked = self.catalog.is_liked(mid)
        btn_modal_like = ctk.CTkButton(
            btn_row,
            text="❤️ Marcada con Me gusta" if liked else "🤍 Marcar con Me gusta",
            fg_color=LIKE_ACTIVE if liked else ACCENT_PRIMARY,
            hover_color=LIKE_HOVER if liked else ACCENT_HOVER,
            command=_toggle_in_modal,
        )
        btn_modal_like.pack(side="left", padx=(0, 10))

        ctk.CTkButton(
            btn_row,
            text="Cerrar",
            fg_color="#334155",
            hover_color="#475569",
            width=90,
            command=win.destroy,
        ).pack(side="left")

    def _get_similar_movies_text(self, movie_id: int) -> str:
        if (
            self.recommender.item_similarity_matrix is None
            or movie_id not in self.recommender._id_to_index
        ):
            return ""
        idx = self.recommender._id_to_index[movie_id]
        sims = self.recommender.item_similarity_matrix[idx]
        ranked = sorted(
            (
                (other_idx, float(score))
                for other_idx, score in enumerate(sims)
                if other_idx != idx
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        lines = ["🔗 Películas más cercanas en el espacio vectorial TF-IDF:"]
        for r_idx, sc in ranked:
            m = self.recommender.movies[r_idx]
            lines.append(f"  • {m.get('titulo')} ({m.get('pais')}) — coseno: {sc:.2f}")
        return "\n".join(lines)

    def _open_tmdb_dialog(self) -> None:
        dlg = ctk.CTkToplevel(self)
        dlg.title("Integración Opcional con API de TMDB")
        dlg.geometry("660x520")
        dlg.configure(fg_color=BG_MAIN)
        dlg.transient(self)
        dlg.grab_set()

        frame = ctk.CTkFrame(dlg, fg_color=BG_CARD, corner_radius=12)
        frame.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(
            frame,
            text="🌐 Conexión Opcional con The Movie Database (TMDB)",
            font=ctk.CTkFont(size=17, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(16, 4))

        ctk.CTkLabel(
            frame,
            text=(
                "El recomendador funciona al 100% sin internet usando el catálogo local.\n"
                "Si ingresas una API Key (v3) o Read Access Token (v4) de TMDB, descargará\n"
                "pósters oficiales automáticamente y podrás importar nuevas películas al catálogo."
            ),
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        key_var = ctk.StringVar(value=self.catalog.tmdb_api_key)
        entry_key = ctk.CTkEntry(
            frame,
            textvariable=key_var,
            placeholder_text="Pega aquí tu TMDB API Key o Bearer Token...",
            show="*",
            height=36,
        )
        entry_key.pack(fill="x", padx=18, pady=(0, 8))

        lbl_status = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#93c5fd",
        )
        lbl_status.pack(anchor="w", padx=18, pady=(0, 8))

        btn_bar = ctk.CTkFrame(frame, fg_color="transparent")
        btn_bar.pack(fill="x", padx=18, pady=(0, 14))

        def _save_and_verify() -> None:
            k = key_var.get().strip()
            if not k:
                self.catalog.set_tmdb_api_key("")
                self.tmdb.set_api_key("")
                self.btn_tmdb.configure(text=self._tmdb_button_text())
                lbl_status.configure(
                    text="Modo local activado (sin API Key de TMDB).",
                    text_color=TEXT_MUTED,
                )
                return

            ok, msg = self.tmdb.verify_api_key(k)
            if ok:
                self.catalog.set_tmdb_api_key(k)
                self.tmdb.set_api_key(k)
                self.btn_tmdb.configure(text=self._tmdb_button_text())
                lbl_status.configure(text=f"✅ {msg}", text_color=BADGE_HIGH)
                self.refresh_recommendations()
                self.refresh_catalog_view()
            else:
                lbl_status.configure(text=f"⚠️ {msg}", text_color="#f87171")

        ctk.CTkButton(
            btn_bar,
            text="Guardar y Verificar Clave",
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=_save_and_verify,
        ).pack(side="left", padx=(0, 10))

        # Sección para buscar e importar películas reales desde TMDB al catálogo local
        ctk.CTkLabel(
            frame,
            text="➕ Importar nuevas películas desde TMDB al catálogo local:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(8, 4))

        search_row = ctk.CTkFrame(frame, fg_color="transparent")
        search_row.pack(fill="x", padx=18, pady=(0, 8))
        import_query_var = ctk.StringVar(value="")
        entry_tmdb_query = ctk.CTkEntry(
            search_row,
            textvariable=import_query_var,
            placeholder_text="Título de película en TMDB (ej. Gladiator, Blade Runner 2049)...",
            height=34,
        )
        entry_tmdb_query.pack(side="left", fill="x", expand=True, padx=(0, 8))

        results_scroll = ctk.CTkScrollableFrame(
            frame, fg_color=BG_MAIN, height=165, corner_radius=8
        )
        results_scroll.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        def _render_tmdb_found(found: List[Dict[str, Any]]) -> None:
            if not dlg.winfo_exists():
                return
            lbl_status.configure(
                text=f"Se encontraron {len(found)} resultado(s) en TMDB.",
                text_color=BADGE_HIGH,
            )
            for mdata in found:
                row = ctk.CTkFrame(results_scroll, fg_color=BG_CARD, corner_radius=8)
                row.pack(fill="x", padx=4, pady=4)
                ctk.CTkLabel(
                    row,
                    text=f"{mdata['titulo']} ({mdata['anio']}) · {mdata['pais']} · {', '.join(mdata['generos'][:2])}",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    anchor="w",
                ).pack(side="left", padx=10, pady=8)

                def _import_one(md: Dict[str, Any] = mdata) -> None:
                    added = self.catalog.add_or_update_movie(md)
                    self.recommender.fit(self.catalog.movies)
                    self._reload_filter_options()
                    self._update_model_stats_label()
                    self.refresh_recommendations()
                    self.refresh_catalog_view()
                    lbl_status.configure(
                        text=f"✅ «{added['titulo']}» agregada al catálogo y vectorizada en TF-IDF.",
                        text_color=BADGE_HIGH,
                    )

                ctk.CTkButton(
                    row,
                    text="Agregar al catálogo",
                    width=135,
                    height=28,
                    fg_color=ACCENT_PRIMARY,
                    command=_import_one,
                ).pack(side="right", padx=10, pady=6)

        def _search_tmdb() -> None:
            for w in results_scroll.winfo_children():
                w.destroy()
            if not self.tmdb.is_configured:
                lbl_status.configure(
                    text="⚠️ Primero guarda y verifica una API Key válida de TMDB.",
                    text_color="#fbbf24",
                )
                return
            q = import_query_var.get().strip()
            if not q:
                return
            btn_tmdb_search.configure(state="disabled", text="Buscando...")
            lbl_status.configure(text="Buscando en TMDB...", text_color="#93c5fd")

            def _worker() -> None:
                try:
                    found = self.tmdb.search_movies_on_tmdb(q, max_results=5)
                    self.after(0, lambda: _render_tmdb_found(found))
                except Exception as exc:
                    err_msg = f"Error al consultar TMDB: {exc}"
                    self.after(0, lambda: lbl_status.configure(text=err_msg, text_color="#f87171") if dlg.winfo_exists() else None)
                finally:
                    self.after(0, lambda: btn_tmdb_search.configure(state="normal", text="Buscar en TMDB") if dlg.winfo_exists() else None)

            threading.Thread(target=_worker, daemon=True).start()

        entry_tmdb_query.bind("<Return>", lambda _: _search_tmdb())
        btn_tmdb_search = ctk.CTkButton(
            search_row,
            text="Buscar en TMDB",
            width=130,
            height=34,
            fg_color="#334155",
            hover_color="#475569",
            command=_search_tmdb,
        )
        btn_tmdb_search.pack(side="right")

    def _reload_filter_options(self) -> None:
        """Actualiza las listas desplegables tras importar películas nuevas desde TMDB."""
        genres = self.catalog.get_all_genres()
        self.cmb_genre.configure(values=genres + ["Todos"])
        self.cmb_cat_genre.configure(values=["Todos"] + genres)
        self.cmb_actor.configure(values=["Cualquiera"] + self.catalog.get_all_actors())
        self.cmb_country.configure(values=["Cualquiera"] + self.catalog.get_all_countries())
