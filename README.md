# 🎬 CineIA · Sistema Recomendador de Películas con Machine Learning

Proyecto de **Inteligencia Artificial** desarrollado en **Python** con interfaz gráfica nativa de escritorio (**CustomTkinter**) que recomienda películas personalizadas según el **género seleccionado**, las preferencias de **actor**, **país de origen** y el aprendizaje dinámico a partir de **películas marcadas previamente con «Me gusta»**.

---

## 🧠 Arquitectura de Inteligencia Artificial (Filtrado Basado en Contenido)

El motor implementado en `src/recommender.py` utiliza **Filtrado Basado en Contenido (*Content-Based Filtering*)** apoyado en `scikit-learn`:

1. **Ingeniería de Características (*Metadata Soup* ponderado)**:
   Cada película del catálogo se transforma en un documento estructurado que combina tokens de entidad normalizados y texto limpio sin *stopwords* en español:
   - **Géneros**: `genero_ciencia_ficcion`, `genero_suspenso` (peso reforzado).
   - **Actores**: `actor_leonardo_dicaprio` + nombres individuales para coincidencias exactas o parciales.
   - **País de origen**: `pais_mexico`, `pais_corea_del_sur`, `pais_estados_unidos`, etc.
   - **Director**, **palabras clave temáticas** y **sinopsis**.

2. **Vectorización TF-IDF (`TfidfVectorizer`)**:
   Se construye una matriz dispersa L2-normalizada con unigramas y bigramas (`ngram_range=(1, 2)`, `sublinear_tf=True`), asignando mayor peso discriminativo a rasgos específicos (como un actor, director o temática particular) frente a términos muy comunes.

3. **Perfil Dinámico del Usuario y Similitud del Coseno (`cosine_similarity`)**:
   - **Vector de Consulta ($\vec{q}$)**: codifica el género elegido, el actor preferido y el país de origen seleccionado en el panel lateral.
   - **Vector Centroide de Historial ($\vec{u}_{\text{likes}}$, estilo algoritmo de Rocchio)**: calcula el promedio de los vectores TF-IDF de todas las películas que el usuario ha marcado con ❤️ **Me gusta**:
     $$\vec{u}_{\text{likes}} = \frac{1}{|L|} \sum_{j \in L} \vec{v}_j$$
   - **Puntuación de Compatibilidad**: combina de forma adaptativa $\cos(\vec{v}_i, \vec{q})$ y $\cos(\vec{v}_i, \vec{u}_{\text{likes}})$, generando además una **explicación transparente** de por qué se recomienda cada película y a cuál de sus películas favoritas se parece más.

---

## 📂 Estructura del Proyecto

```text
RecomendadorPeliculas/
├── main.py                      # Punto de entrada de la ventana gráfica
├── ejecutar.bat                 # Lanzador directo con doble clic para Windows
├── requirements.txt             # Dependencias de Python
├── data/
│   ├── peliculas.json           # Catálogo local curado (64 películas internacionales)
│   ├── preferencias_usuario.json# Historial persistente de "Me gusta" y ajustes
│   └── cache_posters/           # Caché local automática de pósters descargados
├── src/
│   ├── catalog.py               # Gestión de catálogo, búsquedas y persistencia
│   ├── recommender.py           # Motor ML: TF-IDF + Similitud del Coseno
│   ├── tmdb_service.py          # Cliente opcional API TMDB + pósters con Pillow
│   └── ui/
│       └── app.py               # Interfaz gráfica moderna en CustomTkinter
└── tests/
    └── test_recommender.py      # Pruebas unitarias del motor de recomendación
```

---

## 🚀 Cómo Ejecutar el Proyecto

### Opción 1: Doble clic (Windows)
Haz doble clic sobre el archivo **`ejecutar.bat`** dentro de la carpeta `RecomendadorPeliculas`.

### Opción 2: Desde terminal (PowerShell)
```powershell
cd RecomendadorPeliculas
.\ejecutar.bat
```
O invocando directamente tu intérprete de Python 3.14:
```powershell
cd RecomendadorPeliculas
& "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" main.py
```

### Instalación de dependencias (si se ejecuta en otra computadora)
```powershell
pip install -r requirements.txt
```

---

## 🌐 Integración Opcional con API de TMDB

El sistema **funciona al 100% sin internet ni claves externas** usando `data/peliculas.json` y generando pósters estilizados dinámicamente con `Pillow`.

Si deseas conectar **The Movie Database (TMDB)**:
1. Haz clic en el botón superior **`🌐 Conectar API TMDB`** dentro de la aplicación.
2. Pega tu **API Key (v3)** o **Read Access Token (v4)** gratuita de [themoviedb.org](https://www.themoviedb.org/settings/api) y pulsa **Guardar y Verificar Clave**.
3. La aplicación descargará automáticamente los pósters oficiales en alta calidad (guardándolos en caché local) y habilitará el buscador para **importar cualquier película nueva desde TMDB** directamente al catálogo y reentrenar la matriz TF-IDF al instante.
