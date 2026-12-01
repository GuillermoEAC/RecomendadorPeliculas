"""
Punto de entrada principal del Sistema Recomendador de Películas con Machine Learning.
Ejecuta la ventana gráfica nativa de escritorio (CustomTkinter).
"""

from src.ui.app import MovieRecommenderApp


def main() -> None:
    app = MovieRecommenderApp()
    app.mainloop()


if __name__ == "__main__":
    main()
