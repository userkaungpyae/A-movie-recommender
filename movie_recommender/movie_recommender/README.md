# Content-Based Movie Recommendation System

A movie recommendation engine that suggests similar movies based on **genres, director, cast, keywords, and plot overview**, using **TF-IDF vectorization** and **cosine similarity** — a classic content-based filtering technique used in real-world recommender systems.

## How It Works

1. Each movie's metadata (genres, director, cast, keywords, overview) is combined into a single text "feature soup".
2. **TF-IDF (Term Frequency–Inverse Document Frequency)** converts this text into numerical vectors, weighting distinctive terms more heavily than common ones.
3. **Cosine similarity** is computed between every pair of movies, producing a similarity score between 0 and 1.
4. Given a movie title, the system returns the N most similar movies by score.
5. Fuzzy title matching (via `difflib`) tolerates minor typos or partial titles.

## Tech Stack

- **pandas** — data loading and manipulation
- **scikit-learn** — TF-IDF vectorization and cosine similarity
- **pytest** — automated testing

## Project Structure

```
movie_recommender/
├── data/
│   └── movies.csv          # Sample dataset (20 movies with metadata)
├── recommender.py            # Core MovieRecommender class
├── app.py                      # Interactive CLI
├── test_recommender.py        # pytest test suite
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the interactive CLI
python app.py
```

Example session:
```
Enter a movie title: Inception

Top 5 movies similar to 'Inception':
  1. Interstellar  (genres: Adventure Drama Sci-Fi, score: 0.184)
  2. The Dark Knight  (genres: Action Crime Drama, score: 0.091)
  ...
```

You can also use it directly as a library:

```python
from recommender import MovieRecommender

recommender = MovieRecommender()
results = recommender.recommend("The Matrix", top_n=5)
print(results)
```

## Running Tests

```bash
pytest -v
```

## Using Your Own Dataset

Replace `data/movies.csv` with any dataset that has these columns: `movie_id, title, genres, director, cast, keywords, overview`. For a larger, real-world dataset, consider the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) on Kaggle.

## Possible Extensions

- Add **collaborative filtering** (based on user ratings) and blend it with content-based scores for a hybrid recommender
- Wrap it in a **Flask/FastAPI** web app with a search bar UI
- Add **word embeddings** (e.g. sentence-transformers) instead of TF-IDF for richer semantic matching
- Deploy as a **Streamlit** app for an easy shareable demo link on your CV

## What This Project Demonstrates

- Practical NLP: text vectorization (TF-IDF) and similarity metrics
- Data manipulation with pandas
- Applied machine learning / recommender systems fundamentals
- Clean, testable code structure with automated tests
