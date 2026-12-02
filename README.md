# CineIA - Sistema Recomendador de Peliculas con Machine Learning

Aplicacion de escritorio en Python (CustomTkinter) con motor basado en contenido (TF-IDF + Similitud del Coseno + Rocchio).

## Ejecucion rapida
- Linux/macOS: ./ejecutar.sh
- Windows: ejecutar.bat

## Pruebas y evaluacion ML
- Tests unitarios (10 pruebas): .venv/bin/python -m unittest discover -s tests -v
- Evaluacion offline (K=5): .venv/bin/python scripts/evaluate_ml.py (Precision@5: 0.273 | NDCG@5: 0.288 | Vocabulario: 4,738 terminos)
