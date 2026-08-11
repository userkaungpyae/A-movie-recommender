"""
Content-Based Movie Recommendation Engine
------------------------------------------
Recommends movies similar to a given title by analyzing textual
metadata (genres, director, cast, keywords, overview) using
TF-IDF vectorization and cosine similarity.

This is a classic content-based filtering approach, commonly used
as a building block in real-world recommender systems (e.g. "More
like this" features on streaming platforms).
"""
from difflib import get_close_matches
from pathlib import Path
from typing import List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "movies.csv"


class MovieRecommender:
    """Content-based recommender using combined metadata + TF-IDF."""

    def __init__(self, data_path: Path = DEFAULT_DATA_PATH):
        self.data_path = data_path
        self.df: pd.DataFrame = pd.read_csv(data_path)
        self._prepare_features()

    def _prepare_features(self) -> None:
        """Combine relevant text columns into a single 'soup' per movie
        and fit a TF-IDF vectorizer over the corpus."""
        text_columns = ["genres", "director", "cast", "keywords", "overview"]
        for col in text_columns:
            self.df[col] = self.df[col].fillna("")

        self.df["combined_features"] = (
            self.df["genres"] + " "
            + self.df["director"] + " "
            + self.df["cast"] + " "
            + self.df["keywords"] + " "
            + self.df["overview"]
        )

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["combined_features"])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

        self._title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.df["title"])
        }

    def _resolve_title(self, title: str) -> Optional[int]:
        """Find the closest matching movie index for a (possibly imprecise) title."""
        key = title.lower().strip()
        if key in self._title_to_index:
            return self._title_to_index[key]

        matches = get_close_matches(key, self._title_to_index.keys(), n=1, cutoff=0.6)
        if matches:
            return self._title_to_index[matches[0]]
        return None

    def recommend(self, title: str, top_n: int = 5) -> pd.DataFrame:
        """Return the top_n movies most similar to the given title.

        Raises ValueError if the title cannot be resolved to a known movie.
        """
        idx = self._resolve_title(title)
        if idx is None:
            raise ValueError(f"Movie '{title}' not found in the dataset.")

        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        similarity_scores.sort(key=lambda x: x[1], reverse=True)

        # Skip index 0 result since it will always be the movie itself
        top_matches = [s for s in similarity_scores if s[0] != idx][:top_n]

        result_rows = []
        for movie_idx, score in top_matches:
            row = self.df.iloc[movie_idx]
            result_rows.append(
                {
                    "title": row["title"],
                    "genres": row["genres"],
                    "similarity_score": round(float(score), 4),
                }
            )
        return pd.DataFrame(result_rows)

    def list_titles(self) -> List[str]:
        return sorted(self.df["title"].tolist())


if __name__ == "__main__":
    recommender = MovieRecommender()
    demo_title = "Inception"
    print(f"Movies similar to '{demo_title}':\n")
    print(recommender.recommend(demo_title, top_n=5).to_string(index=False))
