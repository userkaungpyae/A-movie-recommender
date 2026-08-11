"""
Interactive CLI for the Movie Recommendation System.

Run with:
    python app.py
"""
from recommender import MovieRecommender


def main():
    recommender = MovieRecommender()

    print("=" * 55)
    print(" CONTENT-BASED MOVIE RECOMMENDER")
    print("=" * 55)
    print(f"Loaded {len(recommender.df)} movies.\n")
    print("Type a movie title to get recommendations.")
    print("Type 'list' to see all available movies.")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("Enter a movie title: ").strip()

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        if user_input.lower() == "list":
            for title in recommender.list_titles():
                print(f"  - {title}")
            print()
            continue

        if not user_input:
            continue

        try:
            results = recommender.recommend(user_input, top_n=5)
        except ValueError as exc:
            print(f"  {exc} Try 'list' to see available titles.\n")
            continue

        print(f"\nTop {len(results)} movies similar to '{user_input}':")
        for i, row in results.iterrows():
            print(f"  {i + 1}. {row['title']}  (genres: {row['genres']}, score: {row['similarity_score']})")
        print()


if __name__ == "__main__":
    main()
