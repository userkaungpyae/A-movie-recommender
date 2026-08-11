"""
Test suite for the MovieRecommender class.
Run with: pytest -v
"""
import pytest

from recommender import MovieRecommender


@pytest.fixture(scope="module")
def recommender():
    return MovieRecommender()


def test_data_loads(recommender):
    assert len(recommender.df) > 0
    assert "title" in recommender.df.columns


def test_recommend_returns_expected_count(recommender):
    results = recommender.recommend("Inception", top_n=5)
    assert len(results) == 5


def test_recommend_excludes_query_movie(recommender):
    results = recommender.recommend("Inception", top_n=5)
    assert "Inception" not in results["title"].values


def test_recommend_similar_superhero_movies(recommender):
    # Iron Man should surface other superhero/Marvel movies highly
    results = recommender.recommend("Iron Man", top_n=5)
    titles = set(results["title"].values)
    superhero_movies = {"The Avengers", "Doctor Strange", "The Dark Knight"}
    assert len(titles & superhero_movies) > 0


def test_recommend_handles_fuzzy_title(recommender):
    # Slightly misspelled/incomplete title should still resolve
    results = recommender.recommend("inceptio", top_n=3)
    assert len(results) == 3


def test_recommend_unknown_title_raises(recommender):
    with pytest.raises(ValueError):
        recommender.recommend("Some Movie That Does Not Exist At All", top_n=5)


def test_similarity_scores_are_sorted_descending(recommender):
    results = recommender.recommend("The Dark Knight", top_n=5)
    scores = results["similarity_score"].tolist()
    assert scores == sorted(scores, reverse=True)


def test_list_titles_returns_all_movies(recommender):
    titles = recommender.list_titles()
    assert len(titles) == len(recommender.df)
    assert "Inception" in titles
